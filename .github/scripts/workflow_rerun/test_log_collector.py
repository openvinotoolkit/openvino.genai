import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, r"C:\ovcmp\wt_rerunner\.github\scripts")

import requests  # noqa: E402
from workflow_rerun.log_collector import (  # noqa: E402
    LogsNotAvailableError,
    _download_logs_archive,
)


def http_error(status):
    resp = requests.Response()
    resp.status_code = status
    return requests.exceptions.HTTPError(f"{status} error", response=resp)


class FakeStream:
    """Context manager whose raise_for_status raises the given error."""

    def __init__(self, error):
        self._error = error

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def raise_for_status(self):
        if self._error is not None:
            raise self._error

    def iter_content(self, chunk_size=None):
        yield b"log data"


def make_session(status_sequence):
    session = mock.MagicMock()
    session.get.side_effect = [FakeStream(err) for err in status_sequence]
    return session


class TestDownloadLogsArchive(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.NamedTemporaryFile(suffix=".zip", delete=False)
        self.path = Path(self.temp.name)
        self.run = mock.MagicMock()
        self.run.id = 12345

    def tearDown(self):
        self.temp.close()
        self.path.unlink(missing_ok=True)

    @mock.patch("workflow_rerun.log_collector.time.sleep", return_value=None)
    def test_404_raises_logs_not_available(self, _sleep):
        session = make_session([http_error(404)] * 3)
        with self.assertRaises(LogsNotAvailableError):
            _download_logs_archive(run=self.run, log_archive_path=self.path, session=session)
        self.assertEqual(session.get.call_count, 3)  # all attempts spent

    @mock.patch("workflow_rerun.log_collector.time.sleep", return_value=None)
    def test_transient_500_still_raises_original_error(self, _sleep):
        session = make_session([http_error(500)] * 3)
        with self.assertRaises(requests.exceptions.HTTPError):
            _download_logs_archive(run=self.run, log_archive_path=self.path, session=session)

    def test_success_writes_archive(self):
        session = make_session([None])
        _download_logs_archive(run=self.run, log_archive_path=self.path, session=session)
        self.assertEqual(self.path.read_bytes(), b"log data")

    @mock.patch("workflow_rerun.log_collector.time.sleep", return_value=None)
    def test_404_then_success_on_retry(self, _sleep):
        # a 404 on an early attempt must not short-circuit: logs can appear shortly after completion
        session = make_session([http_error(404), http_error(404), None])
        _download_logs_archive(run=self.run, log_archive_path=self.path, session=session)
        self.assertEqual(session.get.call_count, 3)
        self.assertEqual(self.path.read_bytes(), b"log data")


if __name__ == "__main__":
    unittest.main(verbosity=2)
