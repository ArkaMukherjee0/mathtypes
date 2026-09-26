"""Parent side of the killable verification worker (see verify_worker.py).

One warm child process per calling thread, spawned lazily. A step that
overruns its budget gets the process killed and a fresh one spawned; the
caller gets ("ERROR", "...timed out...") exactly as the old thread-based
path returned, so nothing downstream changes shape.

Why a thread per worker rather than a shared pool: the five session workers
in server.py verify concurrently. Today that concurrency is fake -- sympy is
CPU-bound Python, so the GIL serialises it. Moving verification out of
process makes it real parallelism, and a lock around one shared child would
throw that away and reintroduce head-of-line blocking between sessions.
Workers are spawned on first use, so idle sessions cost nothing.
"""

from __future__ import annotations

import atexit
import json
import os
import queue
import struct
import subprocess
import sys
import threading
from pathlib import Path

from . import config

_HEADER = struct.Struct(">I")
_PACKAGE_PARENT = str(Path(__file__).resolve().parent.parent)

_all_workers: list["VerifyWorker"] = []
_all_workers_lock = threading.Lock()


def _apply_win32_limits(handle_holder: list, pid: int, limit_mb: int) -> None:
    """Best-effort hard memory ceiling via a Windows Job Object.

    The wall-clock kill already bounds a runaway, but a heuristic-GCD
    coefficient blowup can allocate multiple GB inside that window and push
    the machine into swap, which hurts every other session. The job also
    carries KILL_ON_JOB_CLOSE, so a worker can never outlive the server that
    spawned it -- including on a hard parent crash, where no atexit runs.
    """
    import ctypes
    from ctypes import wintypes

    JobObjectExtendedLimitInformation = 9
    JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x00000100
    JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE = 0x00002000
    PROCESS_SET_QUOTA, PROCESS_TERMINATE = 0x0100, 0x0001

    class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64),
                    ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD),
                    ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t),
                    ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.POINTER(ctypes.c_ulong)),
                    ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD)]

    class IO_COUNTERS(ctypes.Structure):
        _fields_ = [(n, ctypes.c_uint64) for n in
                    ("ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
                     "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

    class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
                    ("IoInfo", IO_COUNTERS),
                    ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t)]

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    job = k32.CreateJobObjectW(None, None)
    if not job:
        return

    info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
    info.BasicLimitInformation.LimitFlags = (
        JOB_OBJECT_LIMIT_PROCESS_MEMORY | JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE)
    info.ProcessMemoryLimit = limit_mb * 1024 * 1024
    if not k32.SetInformationJobObject(job, JobObjectExtendedLimitInformation,
                                       ctypes.byref(info), ctypes.sizeof(info)):
        k32.CloseHandle(job)
        return

    proc_handle = k32.OpenProcess(PROCESS_SET_QUOTA | PROCESS_TERMINATE, False, pid)
    if not proc_handle:
        k32.CloseHandle(job)
        return
    try:
        if k32.AssignProcessToJobObject(job, proc_handle):
            # Held open for the worker's lifetime: closing this handle is
            # what triggers KILL_ON_JOB_CLOSE, so dropping it here would
            # kill the worker immediately.
            handle_holder.append(job)
        else:
            k32.CloseHandle(job)
    finally:
        k32.CloseHandle(proc_handle)


def _posix_limit(limit_mb: int):
    def _set():
        import resource
        limit = limit_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    return _set


class VerifyWorker:
    def __init__(self, memory_limit_mb: int | None = None):
        self._proc: subprocess.Popen | None = None
        self._queue: queue.Queue | None = None
        self._job_handles: list = []
        self._registry: dict | None = None
        self._registry_loaded = False
        self._memory_limit_mb = memory_limit_mb or config.VERIFY_WORKER_MEMORY_LIMIT_MB
        self._lock = threading.Lock()
        with _all_workers_lock:
            _all_workers.append(self)

    # ---- lifecycle ----

    def _spawn(self) -> None:
        creationflags = 0
        preexec = None
        if os.name == "nt":
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        elif self._memory_limit_mb:
            preexec = _posix_limit(self._memory_limit_mb)

        self._proc = subprocess.Popen(
            [sys.executable, "-m", "pipeline.verify_worker"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            cwd=_PACKAGE_PARENT, creationflags=creationflags, preexec_fn=preexec,
        )
        if os.name == "nt" and self._memory_limit_mb:
            try:
                _apply_win32_limits(self._job_handles, self._proc.pid, self._memory_limit_mb)
            except Exception:
                pass  # ceiling is a bonus; the wall-clock kill is the guarantee

        # Each spawn gets its own queue so that frames from a killed
        # worker's reader thread can never be mistaken for the new one's.
        q: queue.Queue = queue.Queue()
        self._queue = q
        threading.Thread(target=self._read_loop, args=(self._proc, q),
                         daemon=True, name="verify-worker-reader").start()
        self._registry_loaded = False

    @staticmethod
    def _read_loop(proc: subprocess.Popen, q: queue.Queue) -> None:
        stream = proc.stdout
        try:
            while True:
                header = stream.read(_HEADER.size)
                if not header or len(header) < _HEADER.size:
                    break
                (length,) = _HEADER.unpack(header)
                body = stream.read(length)
                if body is None or len(body) < length:
                    break
                q.put(json.loads(body.decode("utf-8")))
        except Exception:
            pass
        finally:
            q.put(None)  # EOF sentinel

    def _kill(self) -> None:
        if self._proc is not None:
            try:
                self._proc.kill()
                self._proc.wait(timeout=5)
            except Exception:
                pass
        self._proc = None
        self._queue = None
        for h in self._job_handles:
            try:
                import ctypes
                ctypes.WinDLL("kernel32").CloseHandle(h)
            except Exception:
                pass
        self._job_handles = []
        self._registry_loaded = False

    def close(self) -> None:
        with self._lock:
            self._kill()

    # ---- protocol ----

    def _send(self, obj: dict) -> None:
        payload = json.dumps(obj, default=str).encode("utf-8")
        self._proc.stdin.write(_HEADER.pack(len(payload)))
        self._proc.stdin.write(payload)
        self._proc.stdin.flush()

    def _await(self, timeout_s: float) -> dict | None:
        """Returns the next frame, or None on timeout/EOF (worker is dead or
        wedged, and the caller is responsible for killing it)."""
        try:
            return self._queue.get(timeout=timeout_s)
        except queue.Empty:
            return None

    def set_registry(self, registry: dict) -> None:
        """Registry is sent once per annotation, not once per step -- it is a
        few hundred KB and every step of an annotation shares it. Stored here
        so it can be re-sent transparently after a timeout kill."""
        with self._lock:
            if self._registry is not registry:
                self._registry = registry
                self._registry_loaded = False

    def _ensure_ready(self, timeout_s: float) -> bool:
        if self._proc is None or self._proc.poll() is not None:
            self._kill()
            self._spawn()
        if self._registry_loaded or self._registry is None:
            return True
        self._send({"cmd": "load", "registry": self._registry})
        # Building the dispatch table means importing sympy in a cold child;
        # that import dominates and is well past a per-step budget.
        reply = self._await(max(timeout_s, config.VERIFY_WORKER_STARTUP_TIMEOUT_S))
        if not reply or not reply.get("ok"):
            self._kill()
            return False
        self._registry_loaded = True
        return True

    def verify_step(self, step: dict, timeout_s: float) -> tuple:
        with self._lock:
            try:
                if not self._ensure_ready(timeout_s):
                    return "ERROR", "Verification worker failed to start or load the registry"
                self._send({"cmd": "step", "step": step})
                reply = self._await(timeout_s)
            except Exception as e:
                self._kill()
                return "ERROR", f"Verification worker failed: {type(e).__name__}: {e}"

            if reply is None:
                # Timed out or the pipe died. Either way this process is not
                # trustworthy any more -- kill it rather than leaving it to
                # burn a core, which is the entire point of this module.
                self._kill()
                return "ERROR", (
                    f"Verification timed out after {timeout_s}s and the worker process was "
                    f"killed (likely an unbounded sympy call — see config.VERIFY_STEP_TIMEOUT_S)")
            return reply.get("status", "ERROR"), reply.get("detail")


_thread_local = threading.local()


def get_worker() -> VerifyWorker:
    worker = getattr(_thread_local, "worker", None)
    if worker is None:
        worker = VerifyWorker()
        _thread_local.worker = worker
    return worker


@atexit.register
def _shutdown_all() -> None:
    with _all_workers_lock:
        workers = list(_all_workers)
    for w in workers:
        try:
            w.close()
        except Exception:
            pass
