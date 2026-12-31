# Copyright (C) 2025-2026 Intel Corporation
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#      http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
import atexit
import bisect
import queue
import threading
import multiprocessing
from multiprocessing import Process as mProcess
from psutil import Process as psutilProcess
import time
import os
from enum import Enum
from functools import lru_cache
from functools import partial
from pathlib import Path
from typing import Callable, Optional
from collections import OrderedDict

import math
import psutil
import matplotlib
import matplotlib.pyplot as plt
import logging as log
import traceback
import json
import sys
import ctypes
import ctypes.util


# CUSTOM FIX TO AVOID ISSUE: RuntimeError: main thread is not in main loop.
matplotlib.use("Agg")


# ── portable malloc_trim ──────────────────────────────────────────────────────
def _load_libc():
    """Load the C standard library portably (Linux / macOS). Returns None on Windows."""
    if sys.platform == "win32":
        return None
    # fast path: already mapped into the process
    lib = ctypes.CDLL(None)
    if not hasattr(lib, "malloc_trim"):
        name = ctypes.util.find_library("c")
        lib = ctypes.CDLL(name) if name else None
    return lib


_libc = _load_libc()


def drop_caches():
    os.sync()
    if sys.platform != "linux":
        return False

    try:
        cache_path = "/proc/sys/vm/drop_caches"
        with open(cache_path, "w", encoding="utf-8") as f:
            f.write("3")
        return True
    except (FileNotFoundError, PermissionError, OSError):
        return False


def malloc_trim() -> bool:
    """
    Release free heap memory back to the OS in the current (main) process.
    - Linux / glibc : malloc_trim(0) — returns free heap pages to the OS
    - Windows       : HeapCompact()  — coalesces / decommits all process heaps
    Returns True if memory was trimmed, False otherwise.
    Safe to call at any time — only touches already-freed memory.
    """
    if sys.platform == "win32":
        try:
            kernel32 = ctypes.windll.kernel32
            import ctypes.wintypes as _wt

            kernel32.GetProcessHeaps.argtypes = [_wt.DWORD, ctypes.c_void_p]
            kernel32.GetProcessHeaps.restype = _wt.DWORD
            kernel32.HeapCompact.argtypes = [ctypes.c_void_p, _wt.DWORD]
            kernel32.HeapCompact.restype = ctypes.c_size_t  # SIZE_T - avoids int overflow
            count = kernel32.GetProcessHeaps(0, None)
            HeapsArray = ctypes.c_void_p * count
            heaps = HeapsArray()
            kernel32.GetProcessHeaps(count, heaps)
            trimmed = False
            for heap in heaps:
                if kernel32.HeapCompact(heap, 0):
                    trimmed = True
            return trimmed
        except OSError:
            return False
    else:
        drop_caches()

    if _libc is None or not hasattr(_libc, "malloc_trim"):
        return False
    _libc.malloc_trim.restype = ctypes.c_int
    _libc.malloc_trim.argtypes = [ctypes.c_size_t]
    return bool(_libc.malloc_trim(0))


@lru_cache
def system_memory_warning():
    # Log once
    log.warning(
        "Please note that MemoryType.SYSTEM in general is affected by other processes that change RAM availability."
    )


# ─────────────────────────────────────────────────────────────────────────────


class MonitorLevel(Enum):
    DISABLED = 0
    WARMUP = 1
    FULL = 2


class MonitorType(Enum):
    THREAD = 1
    PROCESS = 2


class MonitorMode(Enum):
    NO_MONITORING = (MonitorLevel.DISABLED, None)
    THREAD_WARMUP = (MonitorLevel.WARMUP, MonitorType.THREAD)
    THREAD_FULL = (MonitorLevel.FULL, MonitorType.THREAD)
    PROCESS_WARMUP = (MonitorLevel.WARMUP, MonitorType.PROCESS)
    PROCESS_FULL = (MonitorLevel.FULL, MonitorType.PROCESS)

    def __init__(self, monitor_level, monitor_type):
        self.monitor_level = monitor_level
        self.monitor_type = monitor_type

    @classmethod
    def from_code(cls, code: int):
        """Create MonitorMode from integer code 0-4"""
        modes = [
            cls.NO_MONITORING,
            cls.THREAD_WARMUP,
            cls.THREAD_FULL,
            cls.PROCESS_WARMUP,
            cls.PROCESS_FULL,
        ]
        if not 0 <= code <= 4:
            raise ValueError(f"Invalid memory monitor mode: {code}. Must be 0-4")
        return modes[code]

    @property
    def is_process(self) -> bool:
        return self.monitor_type == MonitorType.PROCESS

    @property
    def is_thread(self) -> bool:
        return self.monitor_type == MonitorType.THREAD

    @property
    def is_full(self) -> bool:
        return self.monitor_level == MonitorLevel.FULL

    @property
    def is_warmup(self) -> bool:
        return self.monitor_level == MonitorLevel.WARMUP

    @property
    def is_enabled(self) -> bool:
        return self.monitor_level != MonitorLevel.DISABLED


class MemoryMonitorHandler:
    def __init__(self, args):
        self.mode = MonitorMode.from_code(args.memory_consumption)
        self.mth = MemThreadHandler(args) if self.mode.is_thread else None
        self.mmh = None
        if self.mode.is_process:
            self.mmh = MemoryMarkerHandler(args)
        self.cooldown = args.memory_consumption_cooldown
        self.last_iter_number = None

        self.log_data = self._noop_log_data
        if self.mth:
            self.log_data = self.mth.log_data
        self.update_marker = self._noop_update_marker
        if self.mmh:
            self.update_marker = self.mmh.update_marker
        self.stop_and_collect_data = self._noop_stop_and_collect_data
        if self.mth:
            self.stop_and_collect_data = self.mth.stop_and_collect_data
        self.get_initial_mem_data = self._noop_get_mem_data
        if self.mth:
            self.get_initial_mem_data = self.mth.get_initial_mem_data
        self.get_compilation_mem_data = self._noop_get_mem_data
        if self.mth:
            self.get_compilation_mem_data = self.mth.get_compilation_mem_data

    def start(self, iter_num=None):
        if self.mth:
            if self.mode.is_full or iter_num is None:
                return self.mth.start()
            elif self.mode.is_warmup and iter_num == 0:
                return self.mth.start()
        if self.mmh is not None:
            if self.last_iter_number is not None and iter_num is not None:
                if self.mode.is_warmup and self.last_iter_number != iter_num:
                    return self.mmh.stop()

    @staticmethod
    def _noop_update_marker(marker):
        """No-op marker update when process monitoring is disabled"""
        pass

    @staticmethod
    def _noop_stop_and_collect_data(stage):
        """No-op stop when process monitoring is disabled"""
        pass

    @staticmethod
    def _noop_get_mem_data(print_unit=None):
        """No-op get data  when process monitoring is disabled"""
        return {}

    @staticmethod
    def _noop_log_data(compilation=False):
        """No-op stop when process monitoring is disabled"""
        pass

    def stop(self):
        if self.mmh:
            return self.mmh.stop()
        if self.mth:
            return self.mth.stop()

    def activate_cooldown(self, label):
        if self.cooldown is None:
            return
        if self.mmh:
            self.mmh.update_marker("cooldown")
            log.info(f"MemoryMonitor: {label}: {self.cooldown}")
        trimmed = malloc_trim()
        log.info(f"MemoryMonitor: malloc_trim: {trimmed}")
        time.sleep(self.cooldown)

    def iter_stop_and_collect_data(self, iter_num, dict_format=True):
        if self.mode.is_enabled:
            self.activate_cooldown("iter cooldown")
        self.last_iter_number = iter_num
        if self.mode.is_process or not self.mode.is_enabled:
            return {} if dict_format else [""] * 4
        if self.mode.is_warmup and iter_num > 0:
            return {} if dict_format else [""] * 4

        dir_name = "warm-up"
        if iter_num > 0:
            dir_name = f"P{iter_num}"
        self.stop_and_collect_data(dir_name)
        return self.mth.get_data(dict_format)

######################################################
# Memory Monitoring (in separate thread)


class MemoryType(Enum):
    SYSTEM = "system"
    RSS = "rss"


class MemStatus:
    def __init__(self, rss=None, sys=None):
        self.rss = rss
        self.sys = sys


class MemoryUnit(Enum):
    B = "B"  # byte
    KiB = "KiB"  # Kibibyte
    MiB = "MiB"  # Mibibyte
    GiB = "GiB"  # Gibibyte
    KB = "KB"  # Kilobyte
    MB = "MB"  # Megabyte
    GB = "GB"  # Gigabyte


class MemoryMonitor:
    def __init__(
        self,
        interval: Optional[float] = 0.1,
        memory_type: Optional[MemoryType] = MemoryType.RSS,
        memory_unit: Optional[MemoryUnit] = MemoryUnit.MiB,
        include_child_processes: Optional[bool] = None,
    ):
        """
        Memory monitoring utility to measure python process memory footprint. After start() is called, it
        creates a thread which runs in parallel and takes memory measurements every *interval* seconds using the
        specified *memory_type* approach. When stop() is called, the memory measuring thread is stopped. The results
        can be obtained by calling get_data(). Memory logs can be saved by calling save_memory_logs(). There are two
        log files: one with data values in a .txt format and another one in a form of a 2D time-memory plot.

        Memory monitor itself allocates some memory itself, especially during figure saving. It is advised to use it
        for measuring large memory processes.

        :param interval: How frequently to take memory measurements (in seconds).
        :param memory_type: Type of memory to log. Accepts four possible values:
            - MemoryType.RSS: Resident Set Size is the portion of memory occupied by a process that is held in RAM.
              Values are obtained through psutil library. If some data is read using mmap, RSS will report this data
              as allocated, however this is not necessarily the case.
            - MemoryType.SYSTEM: This metric is defined as the difference between total system virtual memory
              and system available memory. Be aware, that this way it is affected by other processes that can change
              RAM availability. It is advised to call get_data(memory_from_zero=True) for this type of memory logging,
              if one is interested in memory footprint for a certain process. This subtracts the starting memory from
              all values.

            RSS and SYSTEM behave differently when mmap is used, e.g. during OV model loading. RSS will report data
            which was read with mmap enabled as allocated, however this is not necessarily the case. SYSTEM does not
            report memory loaded with mmap. So it can be used to analyze "pure" memory usage without contribution of
            mmap pages which are actually free, but are reported as allocated by RSS.
        :param memory_unit: Unit to report memory in.
        :param include_child_processes: For MemoryType.RSS only: whether to include memory of child processes. If not
            provided, child processes are counted.
        """
        self.interval = interval
        self.timestamp = int(time.time())
        self.memory_type = memory_type
        if memory_type == MemoryType.SYSTEM:
            system_memory_warning()
        elif memory_type == MemoryType.RSS:
            if include_child_processes is None:
                include_child_processes = True
        else:
            raise ValueError("Unknown memory type to log")
        self.memory_unit = memory_unit
        self.include_child_processes = include_child_processes

        self._monitoring_thread_should_stop = False
        self._monitoring_in_progress = False

        self._memory_monitor_thread = None
        self._memory_values_queue = None
        self._stop_logging_atexit_fn = None

    def start(self, at_exit_fn: Optional[Callable] = None) -> "MemoryMonitor":
        """
        Start memory monitoring.

        :param at_exit_fn: A callable to execute at program exit. Useful for providing logs saving routine, e.g.
            ```
                at_exit_fn = lambda: memory_monitor.save_memory_logs(*memory_monitor.get_data(), save_dir)
                memory_monitor.start(at_exit_fn=at_exit_fn)
            ```
        """
        if self._monitoring_in_progress:
            log.warning(
                "Monitoring was already in progress. MemoryMonitor will be restarted"
                f" and previous data will be lost for {self.memory_type}."
            )
            self.stop()

        self._memory_values_queue = queue.Queue()
        self._monitoring_thread_should_stop = False

        self._memory_monitor_thread = threading.Thread(target=self._monitor_memory)
        self._memory_monitor_thread.daemon = True
        self._memory_monitor_thread.start()
        if at_exit_fn:
            self._stop_logging_atexit_fn = at_exit_fn
            atexit.register(self._stop_logging_atexit_fn)

        self._monitoring_in_progress = True

        return self

    def stop(self):
        """
        Stop memory monitoring.
        """
        if not self._monitoring_in_progress:
            return
        self._monitoring_thread_should_stop = True
        self._monitoring_in_progress = False
        self._memory_monitor_thread.join()
        if self._stop_logging_atexit_fn is not None:
            atexit.unregister(self._stop_logging_atexit_fn)
            self._stop_logging_atexit_fn = None

    def get_data(self, memory_from_zero: Optional[bool] = False) -> tuple[list, list]:
        """
        :param memory_from_zero: Whether to normalize memory measurements by subtracting the first value. This way
            the measurements will start with 0. Hence, is not very reliable and may actually result in negative values.
        :returns: A tuple of list where the first element corresponds to measurements timestamps and the second one --
        to memory values.
        """
        memory_usage_data = list(self._memory_values_queue.queue)
        if len(memory_usage_data) == 0:
            return [], []
        time_values, memory_values = tuple(zip(*memory_usage_data))
        time_values = _subtract_first_element(list(time_values))
        if memory_from_zero:
            memory_values = _subtract_first_element(list(memory_values))

        # Convert to target memory unit
        memory_values = list(map(partial(cast_bytes_to, memory_unit=self.memory_unit), memory_values))

        return time_values, memory_values

    def save_memory_logs(
        self,
        time_values: list[float],
        memory_values: list[float],
        save_dir: Path,
        plot_title: Optional[str] = "",
        filename_suffix: Optional[str] = "",
    ):
        """
        Save memory logs as a text file and a 2D plot.

        :param time_values: Timestamps of the memory measurements.
        :param memory_values: Memory measurements.
        :param save_dir: Directory to save logs into.
        :param plot_title: A title for a plot.
        :param filename_suffix: A string suffix to give to the saved files.
        """
        if not save_dir.exists():
            save_dir.mkdir(parents=True)

        filename_label = f"{self.memory_type.value}_memory_usage{filename_suffix}"
        # Save measurements to text file
        counter = 0
        while True:
            log_filepath = save_dir / f"{filename_label}_{counter}.txt"
            if os.path.exists(log_filepath):
                counter += 1
            else:
                break

        with open(log_filepath, "w") as log_file:
            if len(time_values) == 0:
                log_file.write("No measurements recorded.\nPlease make sure logging duration or interval were enough.")
                return
            for timestamp, memory_usage in zip(time_values, memory_values):
                log_file.write(f"{timestamp} {memory_usage:.3f}\n")

            log_file.writelines(
                [
                    f"Timestamp: {self.timestamp}\n",
                    f"Total time: {time_values[-1] - time_values[0]}\n",
                    f"Max memory: {max(memory_values):.3f} ({self.memory_unit.value})",
                ]
            )

        # Save measurements plot
        self.save_memory_plot(log_filepath, plot_title)

    def save_memory_plot(self, log_filepath: Path, plot_title: Optional[str] = "", filename_suffix: Optional[str] = ""):
        """
        Parse pre-saved txt file logs and plot a new figure based on this data. May be useful for re-plotting with
        different title.

        :param log_filepath: A path to a .txt log file.
        :param plot_title: A title to give to a plot.
        :param filename_suffix: A string suffix to give to the saved figure.
        """
        with open(log_filepath, "r") as f:
            lines = f.readlines()
            time_values, memory_values = [], []
            for line in lines[:-3]:
                time_value, memory_value = tuple(map(float, line.split(" ")))
                time_values.append(time_value)
                memory_values.append(memory_value)

        fig = plt.figure(figsize=(10, 6))
        plt.plot(time_values, memory_values)
        plt.xlabel("Time (seconds)")
        plt.ylabel(f"Memory Usage ({self.memory_type.value}, {self.memory_unit.value})")
        plt.title(f"{plot_title} Max_{self.memory_type.value}: {max(memory_values):.2f} {self.memory_unit.value}")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(str(log_filepath).replace(".txt", f"{filename_suffix}.png"))
        plt.close(fig)

    def __enter__(self) -> "MemoryMonitor":
        return self.start()

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()

    @staticmethod
    def get_system_memory():
        return psutil.virtual_memory().total - psutil.virtual_memory().available

    @staticmethod
    def get_rss_memory(include_child_processes=True):
        this_process = psutilProcess()
        bytes_used = this_process.memory_info().rss
        if include_child_processes:
            return sum((proc.memory_info().rss for proc in this_process.children(recursive=True)), start=bytes_used)
        return bytes_used

    def _monitor_memory(self):
        self.timestamp = int(time.time())
        while not self._monitoring_thread_should_stop:
            _last_measurement_time = time.perf_counter()
            if self.memory_type == MemoryType.RSS:
                bytes_used = MemoryMonitor.get_rss_memory(self.include_child_processes)
            elif self.memory_type == MemoryType.SYSTEM:
                bytes_used = MemoryMonitor.get_system_memory()
            else:
                raise Exception("Unknown memory type to log")
            if self._monitoring_thread_should_stop:
                break
            self._memory_values_queue.put((time.perf_counter(), bytes_used))
            time.sleep(max(0.0, self.interval - (time.perf_counter() - _last_measurement_time)))


class MemThreadHandler:
    MEMORY_NOT_COLLECTED = ""
    DEF_MEM_UNIT = MemoryUnit.MiB

    def __init__(self, args):
        self.interval = args.memory_consumption_interval
        self.memory_unit = MemoryUnit.MiB
        self.proc_id = os.getpid()

        self.save_dir = None
        if args.memory_consumption_dir:
            self.set_dir(args.memory_consumption_dir)
        self.initial_mem_status = self.log_curent_memory_data(prefix="Start")
        self.compilation_mem_info = {
            "max_mem": MemStatus(self.MEMORY_NOT_COLLECTED, self.MEMORY_NOT_COLLECTED),
            "increase_mem": MemStatus(self.MEMORY_NOT_COLLECTED, self.MEMORY_NOT_COLLECTED),
        }

        self.memory_data = {"full_mem": {}, "from_zero": {}}
        self.memory_types = [MemoryType.RSS, MemoryType.SYSTEM]
        self.memory_monitors = {}
        self.create_monitors()

    def create_monitors(self):
        for memory_type in self.memory_types:
            self.memory_monitors[memory_type] = MemoryMonitor(
                interval=self.interval, memory_type=memory_type, memory_unit=self.memory_unit
            )

    def set_dir(self, dir):
        if not Path(dir).exists():
            log.warning(f"Path to dir for memory consumption data is not exists {dir}, run without it.")
        else:
            self.save_dir = Path(dir)

    def start(self, delay=None):
        self.memory_data = {"full_mem": {}, "from_zero": {}}
        for mm in self.memory_monitors.values():
            mm.start()

        # compilation could be very fast, apply delay
        if delay is not None:
            time.sleep(delay)
        else:
            time.sleep(self.interval * 3)

    def stop_and_collect_data(self, dir_name="mem_monitor_log"):
        dir_name = f"{dir_name}_{self.proc_id}"
        self.stop()

        for mt, mm in self.memory_monitors.items():
            if not mm._memory_values_queue or len(mm._memory_values_queue.queue) == 0:
                continue

            for from_zero in [False, True]:
                time_values, memory_values = mm.get_data(memory_from_zero=from_zero)

                mm_measure_type = "from_zero" if from_zero else "full_mem"
                self.memory_data[mm_measure_type][mt] = max(memory_values)

                if self.save_dir:
                    mm.save_memory_logs(
                        time_values,
                        memory_values,
                        save_dir=self.save_dir / dir_name,
                        filename_suffix="_mem_increase" if from_zero else "",
                    )

    def stop(self):
        # Stop addition of new values as soon as possible
        for mm in self.memory_monitors.values():
            mm._monitoring_thread_should_stop = True

        for mm in self.memory_monitors.values():
            mm.stop()

    def log_curent_memory_data(self, prefix: str = ""):
        mem_status = MemStatus(
            cast_bytes_to(MemoryMonitor.get_rss_memory(), self.memory_unit),
            cast_bytes_to(MemoryMonitor.get_system_memory(), self.memory_unit),
        )
        log.info(
            f"{prefix} RSS memory {mem_status.rss:.2f}{self.memory_unit.value}, "
            f"{prefix} System memory {mem_status.sys:.2f}{self.memory_unit.value}"
        )
        return mem_status

    def log_data(self, compilation: bool = False):
        max_rss_mem, rss_increase, max_sys_mem, sys_increase = self.get_data()
        comment = ""
        if compilation:
            comment = "on compilation phase"
            self.compilation_mem_info["max_mem"].sys = max_sys_mem
            self.compilation_mem_info["max_mem"].rss = max_rss_mem
            self.compilation_mem_info["increase_mem"].sys = sys_increase
            self.compilation_mem_info["increase_mem"].rss = rss_increase

        msg = (
            f"Max RSS memory {comment}: {max_rss_mem:.2f}{self.memory_unit.value}, "
            f"RSS memory increase {comment}: {rss_increase:.2f}{self.memory_unit.value}, "
            f"Max System memory {comment}: {max_sys_mem:.2f}{self.memory_unit.value}, "
            f"System memory increase {comment}: {sys_increase:.2f}{self.memory_unit.value}"
        )
        log.info(msg)

    def get_data(self, dict_format=False):
        if dict_format:
            bytes_total = cast_bytes_to(psutil.virtual_memory().total, memory_unit=self.memory_unit)
            max_sys_mem_full = float(self.memory_data["full_mem"].get(MemoryType.SYSTEM, -1))
            max_rss_mem_full = float(self.memory_data["full_mem"].get(MemoryType.RSS, -1))
            return {
                "max_sys_mem": max_sys_mem_full,
                "max_sys_mem_share": 100.0 * max_sys_mem_full / bytes_total,
                "max_sys_mem_increase": self.memory_data["from_zero"].get(MemoryType.SYSTEM, -1),
                "max_rss_mem": max_rss_mem_full,
                "max_rss_mem_share": 100.0 * max_rss_mem_full / bytes_total,
                "max_rss_mem_increase": self.memory_data["from_zero"].get(MemoryType.RSS, -1),
            }
        return (
            self.memory_data["full_mem"].get(MemoryType.RSS, -1),
            self.memory_data["from_zero"].get(MemoryType.RSS, -1),
            self.memory_data["full_mem"].get(MemoryType.SYSTEM, -1),
            self.memory_data["from_zero"].get(MemoryType.SYSTEM, -1),
        )

    def get_initial_mem_data(self, print_unit: MemoryUnit | None = None):
        suffix = f"({print_unit.value})" if print_unit else ""
        sys = self.initial_mem_status.sys
        rss = self.initial_mem_status.rss
        if print_unit and print_unit != self.memory_unit:
            sys = convert_mem_unit(sys, self.memory_unit, print_unit)
            rss = convert_mem_unit(rss, self.memory_unit, print_unit)
        return {
            f"initial_sys_mem{suffix}": round(sys, 5),
            f"initial_rss_mem{suffix}": round(rss, 5),
        }

    def get_compilation_mem_data(self, print_unit: MemoryUnit | None = None):
        bytes_total = cast_bytes_to(psutil.virtual_memory().total, memory_unit=self.memory_unit)

        suffix = f"({print_unit.value})" if print_unit else ""
        sys_max = self.compilation_mem_info["max_mem"].sys
        rss_max = self.compilation_mem_info["max_mem"].rss
        sys_increase = self.compilation_mem_info["increase_mem"].sys
        rss_increase = self.compilation_mem_info["increase_mem"].rss
        sys_share = 100.0 * float(self.compilation_mem_info["max_mem"].sys) / bytes_total
        rss_share = 100.0 * float(self.compilation_mem_info["max_mem"].rss) / bytes_total

        if print_unit and print_unit != self.memory_unit:
            sys_max = convert_mem_unit(sys_max, self.memory_unit, print_unit)
            rss_max = convert_mem_unit(rss_max, self.memory_unit, print_unit)
            sys_increase = convert_mem_unit(sys_increase, self.memory_unit, print_unit)
            rss_increase = convert_mem_unit(rss_increase, self.memory_unit, print_unit)

        return {
            f"compile_max_rss_mem{suffix}": round(rss_max, 5),
            f"compile_max_sys_mem{suffix}": round(sys_max, 5),
            f"compile_max_increase_rss_mem{suffix}": round(rss_increase, 5),
            f"compile_max_increase_sys_mem{suffix}": round(sys_increase, 5),
            "compile_max_share_rss_mem": round(rss_share, 3),
            "compile_max_share_sys_mem": round(sys_share, 3),
        }


def cast_bytes_to(bytes, memory_unit, round_to_int=False):
    memory_unit_divisors = {
        MemoryUnit.B: 1,
        MemoryUnit.KiB: 2**10,
        MemoryUnit.MiB: 2**20,
        MemoryUnit.GiB: 2**30,
        MemoryUnit.KB: 10**3,
        MemoryUnit.MB: 10**6,
        MemoryUnit.GB: 10**9,
    }
    result = bytes / memory_unit_divisors[memory_unit]
    return int(result) if round_to_int else result


def convert_mem_unit(amount, current_memory_unit, new_memory_unit, round_to_int=False):
    memory_unit_divisors = {
        MemoryUnit.B: 1,
        MemoryUnit.KiB: 2**10,
        MemoryUnit.MiB: 2**20,
        MemoryUnit.GiB: 2**30,
        MemoryUnit.KB: 10**3,
        MemoryUnit.MB: 10**6,
        MemoryUnit.GB: 10**9,
    }
    bytes = amount * memory_unit_divisors[current_memory_unit]
    result = bytes / memory_unit_divisors[new_memory_unit]
    return int(result) if round_to_int else result


def _subtract_first_element(data):
    for i in range(1, len(data)):
        data[i] = data[i] - data[0]
    data[0] = 0
    return data

######################################################
# Memory Marker Monitoring (in separate process)


class SamplerTiming:
    def __init__(self):
        self.total_number = 0
        self.perf_dcounter_mass = 0
        self.last_perf_counter = None
        self.mass_by_markers = {}

    def timing(self, perf_counter, marker):
        if marker not in self.mass_by_markers:
            self.mass_by_markers[marker] = 0.0

        if self.last_perf_counter is None:
            self.last_perf_counter = perf_counter
            self.total_number = 0
            return

        self.total_number += 1
        pc = perf_counter - self.last_perf_counter
        self.last_perf_counter = perf_counter
        self.mass_by_markers[marker] += pc
        self.perf_dcounter_mass += pc

    def get_real_interval(self):
        if self.total_number > 1:
            ti = self.perf_dcounter_mass / self.total_number
            return round(ti, 3)
        return 0.0

    def get_real_interval_for_marker(self, marker, count):
        if count > 1 and marker in self.mass_by_markers:
            ti = self.mass_by_markers[marker] / count
            return round(ti, 3)
        return 0.0


class MemorySampler(dict, SamplerTiming):
    chunk_size = None
    metrics = {}

    def __init__(self):
        dict.__init__(self)
        SamplerTiming.__init__(self)
        self.header = self.make_header()

    def make_header(self):
        tmplist = []
        for k, v in self.metrics.items():
            tmplist.append(f"{k}({v['unit']})")
        return " ".join(tmplist)

    def init_marker(self, marker):
        self[marker] = {"cnt": 0}
        vals_min = {(k, "min"): math.inf for k in self.metrics}
        vals_mass2 = {(k, "mass2"): 0.0 for k in self.metrics}
        vals_mass = {(k, "mass"): 0.0 for k in self.metrics}
        vals_max = {(k, "max"): 0.0 for k in self.metrics}
        self[marker].update(vals_mass2)
        self[marker].update(vals_mass)
        self[marker].update(vals_max)
        self[marker].update(vals_min)

    def calc_metric_stats(self, marker, metric):
        cnt = self[marker]["cnt"]
        mx = self[marker][metric, "max"]
        mn = self[marker][metric, "min"]
        ave = self[marker][metric, "mass"] / cnt
        ems2 = self[marker][metric, "mass2"] / cnt
        if self.metrics[metric]["cv"] and ave > 0:
            # E[x^2] - E[x]^2 loses all precision for large, nearly constant values (macOS VMS is ~1 TiB)
            # and can come out slightly negative, so clamp it at 0 before taking the square root
            variance = max(ems2 - ave**2, 0.0)
            cv = 100.0 * math.sqrt(variance) / ave
        elif self.metrics[metric]["cv"] and ave == 0:
            cv = 0.0
        else:
            cv = None
        return mx, mn, ave, cv

    def repr_metric(self, marker, metric):
        mx, mn, ave, cv = self.calc_metric_stats(marker, metric)
        out = f"\t{metric} maximum: {self.format_to_print(metric, mx)}"
        out += f"\n\t{metric} minimum: {self.format_to_print(metric, mn)}"
        out += f"\n\t{metric} average: {self.format_to_print(metric, ave)}"
        if self.metrics[metric]["cv"] and ave > 0:
            out += f"\n\t{metric} cv: {cv:.1f}%"
        elif self.metrics[metric]["cv"] and ave == 0:
            out += f"\n\t{metric} cv: 0%"
        elif self.metrics[metric]["cv"]:
            out += f"\n\t{metric} cv: --"
        return f"{out}\n"

    def __str__(self):
        outstr = "MemorySampler summarize:\n"
        ti = self.get_real_interval()
        outstr += f"Real interval: {ti} s\n"
        for marker in self:
            if marker in ("start", "stop"):
                continue
            count = self[marker]["cnt"]
            outstr += f"Marker: {marker}\n"
            outstr += f"\tsamples: {count}\n"
            mti = self.get_real_interval_for_marker(marker, count)
            outstr += f"\treal interval: {mti}\n"
            if count == 0:
                continue
            for metric in self.metrics:
                outstr += self.repr_metric(marker, metric)
        return outstr

    def report_summary(self, chunks, extra):
        out = {
            **extra,
            "chunks_number": chunks,
            "chunk_size": self.chunk_size,
            "real_interval": self.get_real_interval(),
            "metrics": dict(self.metrics),
            "markers": {},
        }
        for marker in self:
            out["markers"][marker] = {}
            cnt = self[marker]["cnt"]
            out["markers"][marker]["samples"] = cnt
            mti = self.get_real_interval_for_marker(marker, cnt)
            out["markers"][marker]["real_interval"] = mti
            out["markers"][marker]["stats"] = {}
            for metric in self.metrics:
                mx, mn, ave, cv = self.calc_metric_stats(marker, metric)
                out["markers"][marker]["stats"][metric] = {}
                out["markers"][marker]["stats"][metric]["ave"] = self.format_to_export((metric, ave))
                out["markers"][marker]["stats"][metric]["max"] = self.format_to_export((metric, mx))
                out["markers"][marker]["stats"][metric]["min"] = self.format_to_export((metric, mn))
                if cv is None:
                    continue
                out["markers"][marker]["stats"][metric]["cv"] = cv
        return out

    def format_to_export(self, metric_value):
        metric, value = metric_value
        digits = self.metrics.get(metric).get("digits")
        denom = self.metrics.get(metric).get("denom")
        formated_value = round(value / denom, digits)
        return formated_value

    def format_to_print(self, metric, value):
        digits = self.metrics.get(metric).get("digits")
        denom = self.metrics.get(metric).get("denom")
        unit = self.metrics.get(metric).get("unit")
        return f"{value / denom:.{digits}f} {unit}"

    def add_to_summary(self, marker, metric, val):
        self[marker][metric, "max"] = max(self[marker][metric, "max"], val)
        self[marker][metric, "min"] = min(self[marker][metric, "min"], val)
        self[marker][metric, "mass2"] += val**2
        self[marker][metric, "mass"] += val

    def aggregate_and_format(self, marker, values):
        if marker not in self:
            self.init_marker(marker)
        self[marker]["cnt"] += 1
        for metric, value in zip(self.metrics.keys(), values):
            self.add_to_summary(marker, metric, value)
        mapargs = zip(self.metrics.keys(), values)
        return tuple(map(self.format_to_export, mapargs))


class MemorySamplerBase(MemorySampler):
    chunk_size = 8192
    metrics = OrderedDict(
        [
            ("rss", {"denom": 1048576, "unit": "MiB", "digits": 3, "cv": True}),
            ("vms", {"denom": 1048576, "unit": "MiB", "digits": 3, "cv": True}),
            ("priv", {"denom": 1048576, "unit": "MiB", "digits": 3, "cv": True}),
            ("sys", {"denom": 1048576, "unit": "MiB", "digits": 3, "cv": True}),
            ("nsys", {"denom": 1, "unit": "%", "digits": 3, "cv": False}),
        ]
    )

    def __init__(self, process_id):
        MemorySampler.__init__(self)
        self.process_id = process_id

    def _collect_ram_values(self):
        """
        Sum per-process RAM counters for the monitored process and all its
        descendants and return the raw values in the order of
        ``MemorySamplerBase.metrics``: ``[rss, vms, priv, sys, nsys]`` (bytes,
        except ``nsys`` which is a percentage).

        Uses ``memory_info()`` rather than ``memory_full_info()``: the latter
        is only needed for USS, whose computation requires an expensive and
        permission-sensitive working-set walk that can raise on Windows.
        ``rss`` and ``vms`` are available from ``memory_info()`` on every
        platform; ``private`` (Windows/macOS) is guarded with ``hasattr`` so
        Linux, which has no ``private`` field, still works.

        Factored out of :meth:`collect` so subclasses (e.g.
        :class:`MemorySamplerWinGPU`) can reuse the exact same RAM collection
        and append their own metrics.
        """
        parent_process = psutilProcess(self.process_id)
        mem_info = parent_process.memory_info()
        rss_mem, vms_mem, priv_mem = mem_info.rss, mem_info.vms, 0
        if hasattr(mem_info, "private"):
            priv_mem = mem_info.private
        for child_proc in parent_process.children(recursive=True):
            child_mem_info = child_proc.memory_info()
            rss_mem += child_mem_info.rss
            vms_mem += child_mem_info.vms
            if hasattr(child_mem_info, "private"):
                priv_mem += child_mem_info.private
        sys_mem = psutil.virtual_memory().total - psutil.virtual_memory().available
        nsys_mem = 100 * float(sys_mem) / psutil.virtual_memory().total
        return [rss_mem, vms_mem, priv_mem, sys_mem, nsys_mem]

    def read_raw(self):
        """
        Take a single raw memory snapshot without touching the running
        statistics. Values are returned in ``self.metrics`` order so a caller
        can defer aggregation (:meth:`aggregate_and_format`) until the sample's
        marker is finalized. See :meth:`collect` for the eager variant.
        """
        return self._collect_ram_values()

    def collect(self, marker):
        return self.aggregate_and_format(marker, self.read_raw())


class MemorySamplerFull(MemorySamplerBase):
    """
    Linux extended memory sampler.

    Extends :class:`MemorySamplerBase` with the richer per-process counters that
    ``psutil.memory_full_info()`` exposes on Linux — ``uss``, ``pss`` and
    ``swap`` — in addition to the base ``rss`` / ``vms`` / ``priv`` / ``sys`` /
    ``nsys`` metrics.

    Unlike :class:`MemorySamplerBase` (which uses the cheap ``memory_info()``),
    ``memory_full_info()`` reads ``/proc/<pid>/smaps`` to compute USS/PSS, so
    it reflects the "real" footprint more accurately but is slower and needs
    read access to the target process's smaps.

    Added metrics
    -------------
    uss
        **Unique Set Size** — memory unique to the process, i.e. what would be
        freed if the process terminated right now.
    pss
        **Proportional Set Size** — RSS where each shared page is divided by
        the number of processes sharing it; sums across processes without
        double-counting shared memory.
    swap
        Amount of the process's memory that has been swapped out to disk.

    Linux only: macOS ``memory_full_info()`` lacks ``pss`` / ``swap``, so on
    non-Linux platforms the marker monitor falls back to
    :class:`MemorySamplerBase` with a warning.
    """

    chunk_size = 8192
    metrics = OrderedDict(
        [
            ("rss", {"denom": 1048576, "unit": "MiB", "digits": 3, "cv": True}),
            ("vms", {"denom": 1048576, "unit": "MiB", "digits": 3, "cv": True}),
            ("priv", {"denom": 1048576, "unit": "MiB", "digits": 3, "cv": True}),
            ("sys", {"denom": 1048576, "unit": "MiB", "digits": 3, "cv": True}),
            ("nsys", {"denom": 1, "unit": "%", "digits": 3, "cv": False}),
            ("uss", {"denom": 1048576, "unit": "MiB", "digits": 3, "cv": True}),
            ("pss", {"denom": 1048576, "unit": "MiB", "digits": 3, "cv": True}),
            ("swap", {"denom": 1048576, "unit": "MiB", "digits": 3, "cv": True}),
        ]
    )

    @staticmethod
    def _full_info_values(proc):
        """
        Return ``(rss, vms, priv, uss, pss, swap)`` in bytes for a single
        process from ``memory_full_info()``. Fields absent on the current
        platform (e.g. ``private`` on Linux) default to 0 via ``getattr``.
        """
        mem_info = proc.memory_full_info()
        return (
            mem_info.rss,
            mem_info.vms,
            getattr(mem_info, "private", 0),
            getattr(mem_info, "uss", 0),
            getattr(mem_info, "pss", 0),
            getattr(mem_info, "swap", 0),
        )

    def read_raw(self):
        """
        Raw snapshot (no aggregation) in ``self.metrics`` order:
        ``rss, vms, priv, sys, nsys, uss, pss, swap``. See
        :meth:`MemorySamplerBase.read_raw`.
        """
        parent_process = psutilProcess(self.process_id)
        rss_mem, vms_mem, priv_mem, uss_mem, pss_mem, swap_mem = self._full_info_values(parent_process)
        for child_proc in parent_process.children(recursive=True):
            c_rss, c_vms, c_priv, c_uss, c_pss, c_swap = self._full_info_values(child_proc)
            rss_mem += c_rss
            vms_mem += c_vms
            priv_mem += c_priv
            uss_mem += c_uss
            pss_mem += c_pss
            swap_mem += c_swap
        sys_mem = psutil.virtual_memory().total - psutil.virtual_memory().available
        nsys_mem = 100 * float(sys_mem) / psutil.virtual_memory().total
        # Order must match self.metrics: rss, vms, priv, sys, nsys, uss, pss, swap.
        return [rss_mem, vms_mem, priv_mem, sys_mem, nsys_mem, uss_mem, pss_mem, swap_mem]

    def collect(self, marker):
        return self.aggregate_and_format(marker, self.read_raw())


class _RusageInfoV0(ctypes.Structure):
    """``struct rusage_info_v0`` of macOS ``<sys/resource.h>`` (flavor
    ``RUSAGE_INFO_V0``): the fields up to ``ri_proc_exit_abstime``, all
    ``uint64_t`` after the 16-byte UUID."""

    _fields_ = [("ri_uuid", ctypes.c_uint8 * 16)] + [
        (name, ctypes.c_uint64)
        for name in (
            "ri_user_time",
            "ri_system_time",
            "ri_pkg_idle_wkups",
            "ri_interrupt_wkups",
            "ri_pageins",
            "ri_wired_size",
            "ri_resident_size",
            "ri_phys_footprint",
            "ri_proc_start_abstime",
            "ri_proc_exit_abstime",
        )
    ]


class MemorySamplerMac(MemorySamplerBase):
    """
    macOS memory sampler ("MAC").

    Extends :class:`MemorySamplerBase` -- the same ``rss`` / ``vms`` / ``priv``
    / ``sys`` / ``nsys`` metrics -- with ``foot``, the process's **physical
    footprint**: the memory figure macOS itself uses for a process (Activity
    Monitor's "Memory" column, the one memory-pressure decisions are based
    on). Unlike RSS it counts compressed pages and the memory the GPU driver
    (IOKit / Metal) allocated for the process -- on Apple Silicon's unified
    memory that is where GPU allocations show -- and unlike VMS (the virtual
    address space, ~1 TiB for a Python + PyTorch / OpenVINO process) it is not
    inflated by reserved but unused mappings. ``memory_info()`` has no USS /
    private counters on macOS, so ``foot`` is the per-process "real usage"
    there.

    ``foot`` comes from ``proc_pid_rusage(pid, RUSAGE_INFO_V0)`` ->
    ``ri_phys_footprint`` of ``libproc`` (via ``ctypes``, no extra package),
    summed over the monitored process and all its descendants like the other
    per-process metrics. A process whose usage can not be read (it exited,
    no permission) counts 0. macOS only.
    """

    RUSAGE_INFO_V0 = 0
    chunk_size = 8192
    metrics = OrderedDict(
        list(MemorySamplerBase.metrics.items()) + [("foot", {"denom": 1048576, "unit": "MiB", "digits": 3, "cv": True})]
    )
    _libproc = None

    @classmethod
    def load_libproc(cls):
        """The ``libproc`` library (``proc_pid_rusage``), loaded once."""
        if cls._libproc is None:
            path = ctypes.util.find_library("proc") or "/usr/lib/libproc.dylib"
            lib = ctypes.CDLL(path, use_errno=True)
            lib.proc_pid_rusage.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.POINTER(_RusageInfoV0)]
            lib.proc_pid_rusage.restype = ctypes.c_int
            cls._libproc = lib
        return cls._libproc

    def __init__(self, process_id):
        MemorySamplerBase.__init__(self, process_id)
        self.load_libproc()

    @classmethod
    def phys_footprint(cls, pid):
        """Physical footprint of *pid* in bytes; 0 when it can not be read."""
        info = _RusageInfoV0()
        if cls.load_libproc().proc_pid_rusage(int(pid), cls.RUSAGE_INFO_V0, ctypes.byref(info)) != 0:
            return 0
        return int(info.ri_phys_footprint)

    def read_raw(self):
        """
        Raw snapshot (no aggregation) in ``self.metrics`` order:
        ``rss, vms, priv, sys, nsys, foot``. See :meth:`MemorySamplerBase.read_raw`.
        """
        values = self._collect_ram_values()
        parent_process = psutilProcess(self.process_id)
        foot_mem = self.phys_footprint(parent_process.pid)
        for child_proc in parent_process.children(recursive=True):
            foot_mem += self.phys_footprint(child_proc.pid)
        return values + [foot_mem]

    def collect(self, marker):
        return self.aggregate_and_format(marker, self.read_raw())


class MemorySamplerWinGPU(MemorySamplerBase):
    """
    Windows GPU-aware memory sampler.

    Extends :class:`MemorySamplerBase` — every RAM / system counter (``rss``,
    ``vms``, ``priv``, ``sys``, ``nsys``) is collected unchanged from psutil by
    the parent — and appends per-adapter GPU memory metrics obtained through
    WMI.  No native / ctypes Win32 memory API is used.

    Added metrics (per detected adapter, in enumeration order)
    ----------------------------------------------------------
    gpu_<index>_ded
        Dedicated GPU memory in use (``DedicatedUsage``): on-board VRAM.
        Nonzero on discrete GPUs; ~0 on integrated GPUs, which have no
        dedicated VRAM.
    gpu_<index>_shr
        Shared GPU memory in use (``SharedUsage``): system RAM used as GPU
        memory.  This is where integrated-GPU usage shows up (and where a
        discrete GPU spills once its VRAM is full).

    Sourced from
    ``Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory``
    (bytes, Windows 10 1709+).  Values are system-wide per adapter.  Present
    only when the optional ``wmi`` package is installed and at least one
    adapter is detected.  Vendor-agnostic (NVIDIA / AMD / Intel).

    Notes
    -----
    * The WMI connection (``wmi.WMI()``) is established once in ``__init__``
      and cached in ``self._wmi_conn``, avoiding COM re-initialisation on
      every :meth:`collect` call.
    * A single GPUAdapterMemory query can take 100–500 ms, so the reading is
      cached and refreshed at most once per ``self._gpu_poll_min_interval``
      seconds; GPU memory moves slowly, so a slightly stale value is
      acceptable and keeps the GPU poll from dominating a short
      process-sampling interval.
    """

    # WMI performance-counter class exposing per-adapter GPU memory.  Unlike
    # Win32_VideoController.DedicatedUsage (dedicated VRAM only), it also
    # reports the shared pool, so integrated GPUs report real usage.
    _GPU_ADAPTER_CLS = "Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory"

    @staticmethod
    def import_wmi():
        """
        Import and return the ``wmi`` module, or raise ``RuntimeError`` when
        win-gpu cannot be honored -- a non-Windows platform, or the optional
        ``wmi`` package not installed. Raising here (rather than returning
        ``None``) means callers don't each have to re-check the result: an
        explicit ``--memory_sampler win-gpu`` request fails loudly instead of
        silently degrading to a RAM-only sampler.

        GPU memory is read from the WMI performance-counter class
        ``Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory``
        (Windows 10 1709+), which exposes per-adapter dedicated AND shared GPU
        memory currently in use.  Shared coverage is what makes integrated GPUs
        report non-zero usage.  psutil has no GPU-memory API, so WMI is used
        here; there is deliberately NO ctypes / native-Win32 memory code —
        every RAM / system counter comes from :class:`MemorySamplerBase`
        (psutil).
        """
        if sys.platform != "win32":
            raise RuntimeError(
                f"--memory_sampler win-gpu is only available on Windows (current platform: {sys.platform!r})."
            )
        try:
            import wmi  # type: ignore[import]
        except ImportError:
            raise RuntimeError(
                "--memory_sampler win-gpu requires the 'wmi' package for per-GPU memory "
                "metrics (gpu_<index>_ded/shr), but it is not installed. "
                "Install it with:  pip install wmi"
            )
        log.debug("MemorySamplerWinGPU: wmi module loaded — GPU memory metrics (gpu_<index>) enabled.")
        return wmi

    def __init__(self, process_id):
        self.process_id = process_id

        # Build an *instance-level* metrics OrderedDict: start from the
        # inherited RAM metrics, then append gpu_<index> entries (whose count
        # is only known at runtime).  Must NOT mutate the class-level dict
        # shared by all instances.
        self.metrics = OrderedDict(MemorySamplerBase.metrics)

        # ── WMI GPU discovery ────────────────────────────────────────────
        self._wmi_conn = None
        self._gpu_instances = []  # ordered adapter instance names (LUID keys)
        # Throttle WMI GPU polling. A single GPUAdapterMemory query can take
        # 100–500 ms, so re-querying on every collect() would dominate a short
        # sampling interval and pollute the measurement. Cache the last reading
        # and refresh at most once per _gpu_poll_min_interval seconds.
        self._gpu_poll_min_interval = 1.0
        self._gpu_cache = ()  # last flat (ded_0, shr_0, …) tuple
        self._gpu_last_ts = None  # perf_counter() of last WMI query
        # MemorySamplerWinGPU is only instantiated when the user explicitly asks
        # for it (e.g. --memory_sampler win-gpu); import_wmi() raises with a
        # clear message when the request can't be honored (wrong platform or the
        # 'wmi' package missing) rather than silently degrading to RAM-only.
        wmi_module = self.import_wmi()
        self._wmi_conn = wmi_module.WMI()
        self._discover_gpu_adapters()

        for i in range(len(self._gpu_instances)):
            for pool in ("ded", "shr"):
                self.metrics[f"gpu_{i}_{pool}"] = {
                    "denom": 1_048_576,  # bytes → MiB
                    "unit": "MiB",
                    "digits": 3,
                    "cv": True,
                }

        # Initialise the sampler base *after* self.metrics is fully populated
        # so make_header() already sees all entries, including gpu_<index>
        # ones. (Bypasses MemorySamplerBase.__init__, which would only re-set
        # process_id and call the base — already handled here.)
        MemorySampler.__init__(self)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _discover_gpu_adapters(self):
        """
        Enumerate GPU adapters via the GPU performance-counter class and fix
        the per-adapter metric order for the lifetime of the sampler.

        Adapter instance names (e.g. ``luid_0x00000000_0x0002c3ec_phys_0``)
        are stable for the current boot session, so the index → adapter
        mapping stays constant across every :meth:`collect` call.  Friendly
        names from ``Win32_VideoController`` are logged as a legend only:
        they cannot be mapped 1:1 to counter LUIDs via WMI, so metric keys
        stay index-based.  Virtual/idle adapters (e.g. Microsoft Basic
        Render Driver) are included and simply read 0/0 — they are never
        dropped, so a genuine but momentarily-idle GPU is never missed.
        """
        rows = getattr(self._wmi_conn, self._GPU_ADAPTER_CLS)()
        self._gpu_instances = [r.Name for r in rows]

        if not self._gpu_instances:
            log.info("MemorySamplerWinGPU: no GPU adapters found — gpu metrics skipped.")
            return

        try:
            names = [getattr(v, "Name", None) or "GPU" for v in self._wmi_conn.Win32_VideoController()]
        except Exception:
            names = []

        last = len(self._gpu_instances) - 1
        log.info(
            f"MemorySamplerWinGPU: {len(self._gpu_instances)} GPU adapter(s) "
            f"— metrics gpu_0_ded/shr … gpu_{last}_ded/shr "
            "(ded=dedicated VRAM/discrete, shr=shared system RAM/integrated). "
            f"Adapters(LUID)={self._gpu_instances} VideoControllers={names}"
        )

    def _collect_gpu_mem(self):
        """
        Query dedicated + shared GPU memory currently in use for every
        detected adapter via the WMI
        ``Win32_PerfFormattedData_GPUPerformanceCounters_GPUAdapterMemory``
        class.  ``DedicatedUsage`` is on-board VRAM (nonzero on discrete
        GPUs) and ``SharedUsage`` is system RAM used as GPU memory (nonzero
        on integrated GPUs).  Values are bytes, system-wide per adapter.
        The cached ``self._wmi_conn`` is reused on every call to avoid COM
        re-initialisation overhead.  The query *result* is additionally cached
        for ``self._gpu_poll_min_interval`` seconds: a call made sooner than
        that returns the previous reading, so a short process-sampling
        interval never triggers an expensive WMI query on every sample.

        Two values are returned **per GPU index** — ``(ded, shr)`` — flattened
        in the same order as the ``gpu_<index>_ded`` / ``gpu_<index>_shr``
        metrics registered in ``self.metrics``.  This guarantees the tuple
        length always matches what :meth:`MemorySampler.aggregate_and_format`
        expects.

        :returns: A flat tuple of ``int`` values in **bytes**,
                  ``(ded_0, shr_0, ded_1, shr_1, …)``.  Empty tuple when WMI
                  is unavailable or no adapters were found.  A tuple of zeros
                  (length ``2 * len(self._gpu_instances)``) when the WMI query
                  fails at runtime, so sampling continues without crashing.
        """
        if self._wmi_conn is None or not self._gpu_instances:
            return ()

        # Serve the cached reading when the previous WMI query is still fresh,
        # decoupling the expensive GPU poll from the (usually much shorter)
        # process-sampling interval.
        now = time.perf_counter()
        if self._gpu_last_ts is not None and (now - self._gpu_last_ts) < self._gpu_poll_min_interval:
            return self._gpu_cache

        try:
            rows = {r.Name: r for r in getattr(self._wmi_conn, self._GPU_ADAPTER_CLS)()}
        except Exception as exc:
            log.debug(f"MemorySamplerWinGPU: WMI GPU memory query failed ({exc}) — returning zeros.")
            self._gpu_cache = (0,) * (2 * len(self._gpu_instances))
            self._gpu_last_ts = now
            return self._gpu_cache

        out = []
        for name in self._gpu_instances:
            r = rows.get(name)
            out.append(int(getattr(r, "DedicatedUsage", 0) or 0) if r is not None else 0)
            out.append(int(getattr(r, "SharedUsage", 0) or 0) if r is not None else 0)
        self._gpu_cache = tuple(out)
        self._gpu_last_ts = now
        return self._gpu_cache

    # ------------------------------------------------------------------
    # MemorySampler protocol
    # ------------------------------------------------------------------

    def read_raw(self):
        """
        Raw snapshot (no aggregation): RAM counters via the inherited
        :meth:`MemorySamplerBase._collect_ram_values` (psutil, parent + all
        descendants) plus per-adapter GPU memory via :meth:`_collect_gpu_mem`.
        Values are in ``self.metrics`` order. See
        :meth:`MemorySamplerBase.read_raw`.
        """
        vals = self._collect_ram_values()
        vals.extend(self._collect_gpu_mem())  # flat (ded_0, shr_0, ded_1, shr_1, …)
        # aggregate_and_format() zips vals with self.metrics and silently
        # truncates on a length mismatch, which would corrupt the running stats
        # (e.g. leave a metric's min at +inf). Flag it loudly. Kept non-fatal so
        # a transient GPU-adapter-count hiccup never kills the background
        # memory-monitor process.
        if len(vals) != len(self.metrics):
            log.error(
                "MemorySamplerWinGPU: metric/value count mismatch "
                f"({len(vals)} values vs {len(self.metrics)} metrics) "
                "— GPU adapter set may have changed; sample stats may be unreliable."
            )
        return vals

    def collect(self, marker):
        """Eager variant: snapshot via :meth:`read_raw` and aggregate at once."""
        return self.aggregate_and_format(marker, self.read_raw())


class MemoryMarkerMonitor(list):
    def __init__(self, marker_queue, process_id, sampling_interval, path_prefix, sampler_type="base"):
        # Select the sampler based on *sampler_type* (the value of --memory_sampler):
        #   "base"    → MemorySamplerBase:   cross-platform, psutil.memory_info().
        #                                    Reports RSS, VMS, Private and system RAM.
        #   "win-gpu" → MemorySamplerWinGPU: MemorySamplerBase (same RAM metrics) PLUS
        #                                    per-GPU dedicated/shared memory
        #                                    (gpu_<index>_ded / gpu_<index>_shr) via
        #                                    the WMI GPUAdapterMemory perf counters.
        #                                    Windows + 'wmi' only; a request on any
        #                                    other platform / without wmi is rejected
        #                                    up front by MemoryMarkerHandler.
        #   "full"    → MemorySamplerFull:   MemorySamplerBase (same RAM metrics) PLUS
        #                                    uss/pss/swap from psutil.memory_full_info().
        #                                    Linux only; on macOS falls back to
        #                                    MemorySamplerMac, elsewhere to
        #                                    MemorySamplerBase, with a warning.
        #   "mac"     → MemorySamplerMac:    MemorySamplerBase (same RAM metrics) PLUS
        #                                    foot (physical footprint, libproc).
        #                                    macOS only; falls back to MemorySamplerBase
        #                                    elsewhere with a warning.
        if sampler_type == "win-gpu" and sys.platform == "win32":
            log.info("Memory worker: MemorySamplerWinGPU (psutil RAM + WMI GPU) init...")
            self.sampler = MemorySamplerWinGPU(process_id)
        elif sampler_type == "full" and sys.platform == "linux":
            log.info("Memory worker: MemorySamplerFull (psutil memory_full_info: +uss/pss/swap) init...")
            self.sampler = MemorySamplerFull(process_id)
        elif sampler_type in ("mac", "full") and sys.platform == "darwin":
            if sampler_type == "full":
                log.warning(
                    "Memory worker: --memory_sampler full requested but MemorySamplerFull is "
                    "only available on Linux — using MemorySamplerMac (+foot) on macOS."
                )
            log.info("Memory worker: MemorySamplerMac (psutil RAM + libproc phys_footprint) init...")
            self.sampler = MemorySamplerMac(process_id)
        else:
            if sampler_type == "win-gpu":
                log.warning(
                    "Memory worker: --memory_sampler win-gpu requested but MemorySamplerWinGPU is "
                    "only available on Windows — falling back to MemorySamplerBase."
                )
            elif sampler_type == "full":
                log.warning(
                    "Memory worker: --memory_sampler full requested but MemorySamplerFull is "
                    "only available on Linux — falling back to MemorySamplerBase."
                )
            elif sampler_type == "mac":
                log.warning(
                    "Memory worker: --memory_sampler mac requested but MemorySamplerMac is "
                    "only available on macOS — falling back to MemorySamplerBase."
                )
            log.info("Memory worker: MemorySamplerBase (psutil cross-platform) init...")
            self.sampler = MemorySamplerBase(process_id)
        self.sampling_interval = float(sampling_interval)
        self.process_id = int(process_id)
        self.last_ts = time.perf_counter()
        self.start_perf = time.perf_counter()
        self.start_time_ns = time.time_ns()
        self.marker_queue = marker_queue
        self.should_stop = False

        # Marker history and watermark for timestamp-based marker assignment.
        #
        # Samples carry a wall-clock ``ts`` (see collect_samples). Markers now
        # arrive stamped with the caller's wall-clock time, so instead of
        # tagging a sample with "whatever marker was read last" we look up the
        # marker whose interval covers the sample's ``ts`` (marker_for()).
        #
        # Markers are sent in non-decreasing timestamp order, so once the
        # latest received marker has timestamp ``watermark_ts`` no future marker
        # can change the label of a sample with ``ts < watermark_ts``. Such
        # samples are "finalized" and safe to flush to disk / aggregate; samples
        # at or after the watermark stay buffered until the next marker advances
        # it (or until "stop" finalizes everything). This makes file rewriting
        # unnecessary and lets stats be aggregated at flush time, when a
        # sample's marker is already final.
        self.marker_history = [(self.start_time_ns, "start")]
        self._marker_ts = [self.start_time_ns]  # parallel key list for bisect
        self.watermark_ts = self.start_time_ns
        self.flush_all = False  # set on "stop": finalize (flush) every sample

        self.path_prefix = Path(path_prefix)
        self.path_prefix.mkdir(parents=True, exist_ok=True)
        self.file_counter = 0

        try:
            self.collect_samples()
        except Exception as e:
            print(f"Warning: Initial sample collection failed: {e}")

    def marker_for(self, ts):
        """Return the marker whose interval covers sample timestamp ``ts`` —
        the last history entry with ``entry_ts <= ts`` (clamped to the first
        entry for samples that predate every recorded marker)."""
        idx = bisect.bisect_right(self._marker_ts, ts) - 1
        if idx < 0:
            idx = 0
        return self.marker_history[idx][1]

    def _record_marker(self, marker, ts):
        """Append a received marker to the history, enforcing a non-decreasing
        timestamp order, and advance the watermark."""
        ts = max(int(ts), self.watermark_ts)  # guard against clock going backwards
        self.marker_history.append((ts, marker))
        self._marker_ts.append(ts)
        self.watermark_ts = ts

    def deduce_filename(self, report_json=False):
        def fnfunc(path_prefix, process_id, file_counter):
            return path_prefix / f"{process_id}_{file_counter}.txt"

        if report_json:
            return Path(self.path_prefix / f"{self.process_id}_summary.json")
        while fnfunc(self.path_prefix, self.process_id, self.file_counter).exists():
            self.file_counter += 1
        return fnfunc(self.path_prefix, self.process_id, self.file_counter)

    def check_for_markers(self):
        """Drain every pending marker (not just the latest) into the marker
        history. Each queue item is a ``(marker, timestamp_ns)`` tuple; a bare
        string is accepted defensively and stamped with "now". "stop" is a
        control signal — it finalizes all samples and is not recorded as a
        sample label."""
        stop_received = False
        try:
            while True:
                try:
                    item = self.marker_queue.get_nowait()
                except queue.Empty:
                    break

                if isinstance(item, tuple):
                    marker, ts = item
                else:  # legacy / defensive: bare marker string, stamp with now
                    marker, ts = item, self._now_ns()

                if marker == "stop":
                    stop_received = True
                    break
                self._record_marker(marker, ts)

            if stop_received:
                self.should_stop = True
                self.flush_all = True  # finalize every buffered sample
                return True
        except Exception as e:
            print(f"Error checking markers: {e}")
        return False

    def _now_ns(self):
        """Current wall-clock ns in the same domain as sample timestamps
        (anchored at start_time_ns, advanced by the monotonic perf_counter)."""
        elapsed_ns = int((time.perf_counter() - self.start_perf) * 1_000_000_000)
        return self.start_time_ns + elapsed_ns

    def loop(self, metadata):
        count_error = 0
        while not self.should_stop:
            if self.check_for_markers():
                print("Memory worker: Received stop signal")
                try:
                    self.collect_samples()
                except Exception as e:
                    print(f"Final sample failed: {e}")
                break

            if len(self) >= self.sampler.chunk_size:
                self.write_chunk()
            try:
                self.collect_samples()
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                print("Memory worker: Target process no longer accessible")
                break
            except Exception as e:
                print(f"Error collecting samples: {e}")
                count_error += 1

            self.sampling_sleep()
            if count_error > 32:
                print("Memory worker: too many errors: stop!")
                break
        # Ensure everything left in the buffer is finalized and flushed, then
        # write the report. flush_all guarantees the final write_chunk drains
        # the whole buffer even if "stop" was not the trigger (e.g. error exit).
        self.flush_all = True
        self.write_final_results(metadata)
        print(self.sampler)

    def sampling_sleep(self):
        elapsed = time.perf_counter() - self.last_ts
        sleep_time = self.sampling_interval - elapsed
        if sleep_time > 0:
            time.sleep(max(sleep_time, 0.001))

    def write_final_results(self, metadata):
        self.write_chunk()
        try:
            self.write_report(metadata)
        except Exception as e:
            print(f"Error during cleanup: {e}")

    def write_report(self, extra):
        fname = self.deduce_filename(report_json=True)
        with open(fname, "w", encoding="utf-8") as fd:
            saved_chunks = self.file_counter + 1
            data = self.sampler.report_summary(saved_chunks, extra)
            json.dump(data, fd, indent=2)
        log.info(f"MemoryMonitor: save summary: {fname}")

    def _pop_finalized(self):
        """Pop and return the front (oldest) buffered samples whose marker is
        finalized — i.e. ``ts < watermark_ts`` (or all of them once "stop" has
        set flush_all). The buffer is time-ordered, so the finalized samples are
        a contiguous prefix. Each entry is ``(ts, *raw_vals)``."""
        cutoff = math.inf if self.flush_all else self.watermark_ts
        count = bisect.bisect_left(self, cutoff, key=lambda sample: sample[0])
        finalized = self[:count]
        del self[:count]
        return finalized

    def write_chunk(self):
        try:
            finalized = self._pop_finalized()
            if not finalized:
                return
            counter = len(finalized)
            fname = self.deduce_filename()
            with open(fname, "w", encoding="utf-8") as fd:
                fd.write(f"#ts marker {self.sampler.header}\n")
                lines = []
                for ts, *raw_vals in finalized:
                    # Marker is resolved now, from the (complete-for-this-ts)
                    # history, and stats are aggregated here rather than at
                    # collection time — the label can no longer change.
                    marker = self.marker_for(ts)
                    formatted = self.sampler.aggregate_and_format(marker, raw_vals)
                    self.sampler.timing(ts / 1_000_000_000, marker)
                    lines.append(" ".join(map(str, (ts, marker, *formatted))))
                fd.write("\n".join(lines))
                fd.write(f"\n#number of samples: {counter}\n")
        except Exception as e:
            print(f"Error writing chunk: {e}")

    def collect_samples(self):
        """Take a raw memory snapshot and buffer it as ``(ts, *raw_vals)``.

        The marker is deliberately NOT assigned here: a late-arriving marker may
        still change the label of a just-collected sample. The final marker is
        resolved from the history at flush time (write_chunk), once the sample's
        ``ts`` is below the watermark. Statistics are aggregated there too."""
        try:
            raw_vals = self.sampler.read_raw()
            self.last_ts = time.perf_counter()

            elapsed_seconds = self.last_ts - self.start_perf
            elapsed_ns = int(elapsed_seconds * 1_000_000_000)
            ts = self.start_time_ns + elapsed_ns
            self.append((ts, *raw_vals))
        except Exception as err:
            raise Exception(err)


class MemoryMarkerHandler:
    def __init__(self, args):
        mode = args.memory_consumption
        cooldown = args.memory_consumption_cooldown
        interval = args.memory_consumption_interval
        report_path = args.memory_consumption_dir
        if not report_path:
            # Process mode writes all of its data (samples, summary) to disk,
            # so it cannot run without a directory: fall back to a default one.
            report_path = str(Path.cwd() / "memory_consumption")
            log.info(f"MemoryMonitor: --memory_consumption_dir not set, saving data to {report_path}")
        sampler_type = getattr(args, "memory_sampler", "base")

        # Check win-gpu support (platform and the 'wmi' package) in the main
        # process, before the worker is spawned, so the user gets the clear
        # error from import_wmi(). wait_for_background_process() would also
        # catch the worker failing to initialize, but only after spawning it
        # and with a less specific message.
        if sampler_type == "win-gpu":
            MemorySamplerWinGPU.import_wmi()

        parent_pid = os.getpid()
        self.marker_queue = multiprocessing.Queue(maxsize=1000)
        self.s_event = multiprocessing.Event()

        time.sleep(max(cooldown or 0, 1))  # needed for some machines
        pargs = self.marker_queue, parent_pid, interval, report_path, mode, cooldown, self.s_event, sampler_type
        self.background_process = mProcess(target=self.background_worker, args=pargs, daemon=True)
        self.background_process.start()
        self.update_marker("start")

        if not self.wait_for_background_process():
            print("Failed to start memory monitoring process")
            sys.exit(-1)
        self.set_high_priority()
        if cooldown is not None:
            self.update_marker("cooldown")
            log.info(f"MemoryMonitor: initial cooldown: {cooldown}")
            time.sleep(cooldown)

    def wait_for_background_process(self, timeout=300.0):
        start_time = time.perf_counter()
        check_interval = 0.01  # Check every 10ms

        while time.perf_counter() - start_time < timeout:
            if not self.background_process.is_alive():
                print("Background process failed to start or died")
                return False

            if self.s_event.wait(timeout=check_interval):
                print(f"Background process ready (PID: {self.background_process.pid})")
                return True
            try:
                proc = psutil.Process(self.background_process.pid)
                if proc.status() == psutil.STATUS_ZOMBIE:
                    print("Background process became zombie")
                    return False
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                print("Background process not accessible")
                return False
        print(f"Timeout waiting for background process (waited {timeout}s)")
        return False

    def set_high_priority(self):
        if not self.background_process or not self.background_process.is_alive():
            return

        priority = psutil.HIGH_PRIORITY_CLASS if sys.platform == "win32" else -10
        for attempt in range(3):
            try:
                psutil_proc = psutil.Process(self.background_process.pid)
                psutil_proc.nice(priority)
                return
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess) as e:
                print(f"Could not set process priority (attempt {attempt + 1}): {e}")
            except PermissionError:
                print(f"No permission to set process priority (attempt {attempt + 1})")
            except Exception as e:
                print(f"Unexpected error setting priority (attempt {attempt + 1}): {e}")
            if attempt < 2:
                time.sleep(0.1)

    @staticmethod
    def background_worker(conn, pid, interval, path, mode, cooldown, s_event, sampler_type="base"):
        mmm = MemoryMarkerMonitor(conn, pid, interval, path, sampler_type)

        metadata = {
            "mode": mode,
            "cooldown": cooldown,
            "interval": interval,
            "process": pid,
            "path": path,
        }

        try:
            s_event.set()
        except (OSError, ValueError) as exc:
            print("Could not set event: %s", exc)

        try:
            mmm.loop(metadata)
            conn.close()
            log.info("Memory monitor background worker stopped")
        except Exception as e:
            print(f"Error in background worker: {e}")
            traceback.print_exc()
            s_event.set()

    def update_marker(self, marker):
        if self.background_process is None:
            # Stopped on purpose by stop(), e.g. after warm-up in mode 3:
            # later markers are expected and dropped silently.
            return False
        if not self.background_process.is_alive():
            print(f"Warning: Cannot send marker '{marker}' - process not alive")
            return False

        try:
            if not isinstance(marker, str) or len(marker) > 100:
                print(f"Warning: Invalid marker '{marker}'")
                return False

            # Stamp the marker with the caller's wall-clock time so the sampler
            # can attribute it to the samples that were actually taken during
            # this phase, instead of to whichever sample happens to be next when
            # the background loop drains the queue. time.time_ns() shares the
            # system clock with the sampler's timestamps, so the two are
            # directly comparable across processes.
            # Non-blocking put with timeout
            log.info(f"MemoryMonitor: try to send new marker: {marker}")
            self.marker_queue.put((marker, time.time_ns()), timeout=0.1)
            return True

        except queue.Full:
            print(f"Warning: Marker queue full, dropping marker: {marker}")
            return False
        except Exception as e:
            print(f"Unexpected error sending marker '{marker}': {e}")
            return False

    def stop(self):
        if not self.background_process:
            return
        time.sleep(2)
        try:
            if self.background_process.is_alive():
                self.update_marker("stop")
                # wait for statistic estimation
                self.background_process.join(timeout=60.0)

            if self.background_process.is_alive():
                print("Force terminating background process...")
                self.background_process.terminate()
                self.background_process.join(timeout=3.0)

            if self.background_process.is_alive():
                print("Killing background process...")
                self.background_process.kill()
                self.background_process.join(timeout=1.0)

        except Exception as e:
            print(f"Error during stop: {e}")
        finally:
            try:
                while not self.marker_queue.empty():
                    try:
                        self.marker_queue.get_nowait()
                    except queue.Empty:
                        break
            except Exception:
                pass
        self.background_process = None

    def __del__(self):
        try:
            self.stop()
        except Exception:
            pass
