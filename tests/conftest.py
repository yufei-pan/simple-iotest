import json
import multiprocessing
import os
import subprocess
import sys
import time
import warnings
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import iotest as iotest_module  # noqa: E402
try:
    import Tee_Logger  # noqa: E402
except ImportError:
    Tee_Logger = iotest_module.Tee_Logger  # noqa: E402


def pytest_configure(config):
    config.addinivalue_line("markers", "patches_workers: patches module state that the worker processes must see, so they "
                            "have to be forked (macOS) and cannot run on Windows")


@pytest.fixture(autouse=True)
def start_method_for_patched_workers(request):
    # iotest starts workers with the platform's default start method: fork on Linux before Python 3.14,
    # forkserver on Linux from 3.14, spawn on macOS and Windows. Workers that are not forked import the module
    # afresh, so a test that patches module state for them (a worker function, random, os.writev, ...) only
    # works with fork: it is switched to fork for those tests, and Windows, which has no fork, skips them.
    # Every other test, including the plain write/read ones, runs with the default method, which is what the
    # real command uses.
    if request.node.get_closest_marker("patches_workers") is None:
        yield
    elif sys.platform == "win32":
        pytest.skip("Windows has no fork, so patches do not reach the spawned workers")
    else:
        previous = multiprocessing.get_start_method(allow_none=True)
        multiprocessing.set_start_method("fork", force=True)
        try:
            with warnings.catch_warnings():
                # macOS test processes hold threads; these short-lived workers only run iotest code
                warnings.filterwarnings("ignore", message=r"This process \(pid=\d+\) is multi-threaded",
                                        category=DeprecationWarning)
                yield
        finally:
            multiprocessing.set_start_method(previous, force=True)


@pytest.fixture
def iotest_mod():
    return iotest_module


@pytest.fixture
def work_dir(tmp_path):
    d = tmp_path / "work"
    d.mkdir()
    return d


@pytest.fixture
def run_files(iotest_mod):
    # the paths of the temp files a run's plain workers use
    def _paths(directories, process_count, file_count):
        return [Path(iotest_mod.worker_file_path(directory, counter_name, index, file_count))
                for directory, counter_name in iotest_mod.worker_dirs(directories, process_count)
                for index in range(file_count)]

    return _paths


@pytest.fixture
def spy_processes(iotest_mod, monkeypatch):
    # calls spy(target, args) for every process a run makes. The class itself stays in place: workers that are not
    # forked are handed over by its name
    def _spy(spy):
        real = iotest_mod.Process.__init__

        def init(self, target, args):
            spy(target, args)
            real(self, target=target, args=args)

        monkeypatch.setattr(iotest_mod.Process, "__init__", init)

    return _spy


@pytest.fixture
def memory_left(iotest_mod, monkeypatch):
    # what a run finds of memory and swap, whatever the machine or its container has. The pause of the warning is skipped:
    # returned are the main process's sleeps. Forked workers sleep as ever: one that did not would spin at its start barrier
    def _left(memory, swap=0, limited=False, kills_writers=False):
        monkeypatch.setattr(iotest_mod, "available_memory", lambda mountinfo_lines: (int(memory), int(swap), limited))
        monkeypatch.setattr(iotest_mod, "limit_kills_writers", lambda: kills_writers, raising=False)
        monkeypatch.setattr(iotest_mod.time, "sleep", lambda s: sleeps.append(s) if os.getpid() == own_pid else real_sleep(s))
        return sleeps

    sleeps, own_pid, real_sleep = [], os.getpid(), time.sleep
    # what is there for the workers: without what a run takes once
    monkeypatch.setattr(iotest_mod, "shared_memory", lambda: 0, raising=False)
    # as on a disk, also where tmp_path is on a tmpfs, whose files count as memory
    monkeypatch.setattr(iotest_mod, "read_mountinfo", lambda: [])
    return _left


@pytest.fixture
def bare_workers(iotest_mod, monkeypatch):
    # a worker takes nothing beside its test data and its results: for tests that count small buffers
    monkeypatch.setattr(iotest_mod, "worker_memory", lambda: 0)


@pytest.fixture
def make_tl(tmp_path):
    def _make(**kwargs):
        kwargs.setdefault("systemLogFileDir", str(tmp_path / "logs"))
        kwargs.setdefault("programName", "iotest_test")
        kwargs.setdefault("noLog", True)
        kwargs.setdefault("suppressPrintout", True)
        return Tee_Logger.teeLogger(**kwargs)

    return _make


@pytest.fixture
def tiny():
    return {
        "file_size": 1024,
        "file_count": 1,
        "process_count": 1,
        "zeros": True,
        "quiet": True,
        "benchmarkTime": 1,
    }


class _RecTeeLogger:
    """Minimal tee-logger double that records every rendering call.

    `main()` and the tuning functions only need teeprint/teeerror/teelog/info
    plus the `currentDateTime` / `logFileName` attributes; nothing here connects
    to real files, terminals, or logs.
    """

    def __init__(self):
        self.printed = []
        self.logged = []
        self.currentDateTime = "rec_tl_run"
        self.logFileName = "rec_tl.log"

    def teeprint(self, msg, *a, **k):
        self.printed.append(str(msg))

    def teeerror(self, msg, *a, **k):
        self.printed.append(str(msg))

    def teelog(self, msg, *a, **k):
        self.logged.append(str(msg))

    def info(self, msg, *a, **k):
        self.logged.append(str(msg))

    @property
    def messages(self):
        return self.printed + self.logged


@pytest.fixture
def rec_tl():
    return _RecTeeLogger()


@pytest.fixture
def run_main(iotest_mod, make_tl, work_dir, tiny):
    def _run(modes, **overrides):
        params = {
            "file_size": tiny["file_size"],
            "file_count": tiny["file_count"],
            "process_count": tiny["process_count"],
            "directory": str(work_dir),
            "modes": modes,
            "quiet": tiny["quiet"],
            "zeros": tiny["zeros"],
            "tl": make_tl(),
            "no_report": True,
            "benchmarkTime": tiny["benchmarkTime"],
        }
        params.update(overrides)
        if "directory" in overrides and not isinstance(params["directory"], (str, list)):
            params["directory"] = str(params["directory"])
        return iotest_mod.main(**params)

    return _run


# Runs in its own process: iotest forks workers, and forking while a server
# thread is alive in the test process triggers fork-with-threads warnings.
_WEBHOOK_SERVER = r'''
import http.server, json, sys
status, log_path = int(sys.argv[1]), sys.argv[2]
class Handler(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        headers = {k.lower(): v for k, v in self.headers.items()}
        with open(log_path, "a") as f:
            f.write(json.dumps({"headers": headers, "json": json.loads(body)}) + "\n")
        self.send_response(status)
        self.end_headers()
    def log_message(self, *args):
        pass
server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
print(server.server_port, flush=True)
server.serve_forever()
'''


@pytest.fixture
def webhook(tmp_path):
    """Start a local endpoint that records each POST; returns (url, received)."""
    procs = []

    def _start(status=204):
        log_path = tmp_path / f"webhook_{len(procs)}.jsonl"
        proc = subprocess.Popen(
            [sys.executable, "-c", _WEBHOOK_SERVER, str(status), str(log_path)],
            stdout=subprocess.PIPE, universal_newlines=True)
        procs.append(proc)
        port = int(proc.stdout.readline())

        def received():
            if not log_path.exists():
                return []
            return [json.loads(line) for line in log_path.read_text().splitlines()]

        return f"http://127.0.0.1:{port}/hook", received

    yield _start
    for proc in procs:
        proc.kill()
        proc.wait()
