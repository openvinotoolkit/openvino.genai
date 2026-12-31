# Copyright (C) 2018-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path
from zipfile import ZipFile
import re
import tempfile
import time

import requests
from github.WorkflowRun import WorkflowRun
from workflow_rerun.constants import GITHUB_TOKEN, LOGGER

LOG_DOWNLOAD_MAX_ATTEMPTS = 3
LOG_DOWNLOAD_RETRY_BACKOFF_SECONDS = 5
LOG_DOWNLOAD_TIMEOUT_SECONDS = 60
LOG_DOWNLOAD_CHUNK_SIZE_BYTES = 1024 * 1024

# "ci/gha_overall_status_<os>" jobs fail only because a job they need failed,
# so their logs never contain the root cause.
STATUS_JOB_NAME_PREFIX = "ci/gha_overall_status"


class LogsNotAvailableError(RuntimeError):
    """The logs archive of a run is permanently unavailable (expired or deleted, HTTP 404)."""


def is_status_job(job_name: str) -> bool:
    return job_name.startswith(STATUS_JOB_NAME_PREFIX)


def _download_logs_archive(run: WorkflowRun, log_archive_path: Path, session: requests.Session) -> None:
    """
    Downloads the logs archive for a run, retrying on transient request failures
    (e.g. connection resets while the response body is being read)
    """
    for attempt in range(1, LOG_DOWNLOAD_MAX_ATTEMPTS + 1):
        try:
            # PyGitHub does not expose the "/repos/{owner}/{repo}/actions/runs/{run_id}/logs" endpoint so we have to use requests
            LOGGER.info(f"DOWNLOADING LOGS FOR RUN ID {run.id} (ATTEMPT {attempt}/{LOG_DOWNLOAD_MAX_ATTEMPTS})")
            LOGGER.debug(f"Downloading logs from {run.logs_url}")
            with session.get(
                url=run.logs_url,
                headers={"Authorization": f"Bearer {GITHUB_TOKEN}"},
                stream=True,
                timeout=LOG_DOWNLOAD_TIMEOUT_SECONDS,
            ) as response:
                response.raise_for_status()
                with open(file=log_archive_path, mode="wb") as log_archive:
                    for chunk in response.iter_content(chunk_size=LOG_DOWNLOAD_CHUNK_SIZE_BYTES):
                        if chunk:
                            log_archive.write(chunk)
            return
        except requests.exceptions.RequestException as error:
            LOGGER.warning(
                f"FAILED TO DOWNLOAD LOGS FOR RUN ID {run.id} ON ATTEMPT {attempt}/{LOG_DOWNLOAD_MAX_ATTEMPTS}: {error}"
            )
            if attempt == LOG_DOWNLOAD_MAX_ATTEMPTS:
                # a 404 is permanent (the run was deleted or its logs expired) - retrying it is
                # futile and crashing on it takes down the whole rerunner pass, so report it
                # as a per-run condition the caller can skip on
                status_code = error.response.status_code if error.response is not None else None
                if status_code == 404:
                    raise LogsNotAvailableError(
                        f"LOGS FOR RUN ID {run.id} ARE NOT AVAILABLE (404) - the run may have been deleted or its logs expired"
                    ) from error
                raise
            time.sleep(LOG_DOWNLOAD_RETRY_BACKOFF_SECONDS)


def collect_logs_for_run(run: WorkflowRun, logs_dir: Path, session: requests.Session) -> Path:
    """
    Downloads logs of a given Workflow Run,
    saves them to a specified path, and returns that path.

    We don't need successful job logs, so we remove them.
    We could've just downloaded logs for failed jobs only,
    but when you download all logs from a workflow run,
    GitHub includes "system.txt" files for each job, which can also
    contain errors on which we might want to trigger rerun.

    Example log archive structure:
    .
    ├── 10_Pytorch Layer Tests _ PyTorch Layer Tests.txt
    ├── 11_CPU functional tests _ CPU functional tests.txt
    ├── 12_C++ unit tests _ C++ unit tests.txt
    ├── 13_OpenVINO tokenizers extension _ OpenVINO tokenizers extension.txt
    ├── C++ unit tests _ C++ unit tests
    │   └── system.txt
    ├── CPU functional tests _ CPU functional tests
    │   └── system.txt
    ├── OpenVINO tokenizers extension _ OpenVINO tokenizers extension
    │   └── system.txt
    ├── Pytorch Layer Tests _ PyTorch Layer Tests
        └── system.txt

    Sometimes though, directories contain log files for each individual step,
    IN ADDITION to the full log in root of the directory:
    .
    ├── 1_Build.txt
    └── Build
        ├── 13_Upload build logs.txt
        ├── 1_Set up job.txt
        ├── 24_Post Clone vcpkg.txt
        ├── 25_Post Clone OpenVINO.txt
        ├── 26_Stop containers.txt
        ├── 27_Complete job.txt
        ├── 2_Initialize containers.txt
        ├── 3_Clone OpenVINO.txt
        ├── 4_Get VCPKG version and put it into GitHub ENV.txt
        ├── 5_Init submodules for non vcpkg dependencies.txt
        ├── 6_Clone vcpkg.txt
        ├── 7_System info.txt
        ├── 8_Build vcpkg.txt
        ├── 9_CMake - configure.txt
        └── system.txt

    In that case, we need only 'system.txt' file from each directory

    The logs of each failed job are saved to their own directory, `logs_dir/<job name>/`.
    The directory is created even if no logs are found for the job,
    so that LogAnalyzer can require a known error in every failed job.
    Status jobs ("ci/gha_overall_status_<os>") are skipped.
    """
    # Get failed jobs
    failed_jobs = [job for job in run.jobs() if job.conclusion == "failure" and not is_status_job(job.name)]
    LOGGER.info(f"FAILED JOBS: {[job.name for job in failed_jobs]}")

    with tempfile.NamedTemporaryFile(suffix=".zip") as temp_file:
        log_archive_path = Path(temp_file.name)

        _download_logs_archive(run=run, log_archive_path=log_archive_path, session=session)

        # Unpack it
        with tempfile.TemporaryDirectory() as temp_dir:
            logs_temp_dir = Path(temp_dir)

            with ZipFile(file=log_archive_path, mode="r") as zip_file:
                zip_file.extractall(logs_temp_dir)

            # Traverse the unpacked logs to find the ones of failed jobs
            for job in failed_jobs:
                job_filename = job.name.replace("/", "_")
                LOGGER.debug(f"Looking for failed job logs with filename: {job_filename}")

                job_logs_dir = logs_dir / job_filename
                job_logs_dir.mkdir(exist_ok=True)
                # The full job log is "<index>_<job name>.txt"; an exact match keeps job "LLM"
                # from taking the log of job "Samples LLM"
                job_log_name_pattern = re.compile(rf"\d+_{re.escape(job_filename)}\.txt")

                for p in logs_temp_dir.iterdir():
                    # Move failed jobs' logs to the final destination
                    if p.is_dir() and p.name == job_filename:
                        LOGGER.debug(f"Keeping system.txt from directory {p} for failed job {job.name}")
                        (p / "system.txt").rename(job_logs_dir / "system.txt")
                    elif p.is_file() and job_log_name_pattern.fullmatch(p.name):
                        LOGGER.debug(f"Keeping file {p} for failed job {job.name}")
                        p.rename(job_logs_dir / p.name)

    LOGGER.info(f"COLLECTED LOGS FOR {run.id} IN {logs_dir}")
    return logs_dir
