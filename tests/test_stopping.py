import fnmatch
import multiprocessing
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time

import pytest

from test_cli import MODULE

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")


def process_table():
    # {pid: parent pid} of the processes that run
    if sys.platform == "linux":
        table = {}
        for name in os.listdir("/proc"):
            if name.isdigit():
                try:
                    with open(f"/proc/{name}/stat") as f:
                        state, parent = f.read().rpartition(")")[2].split()[:2]
                except OSError:
                    continue
                if state != "Z":
                    table[int(name)] = int(parent)
        return table
    rows = subprocess.run(["ps", "-axo", "pid=,ppid=,stat="], stdout=subprocess.PIPE, universal_newlines=True, check=True).stdout
    return {int(pid): int(parent) for pid, parent, state in (row.split()[:3] for row in rows.splitlines()) if state[0] != "Z"}


def descendants(pid):
    table = process_table()
    found = {pid}
    while True:
        more = {child for child, parent in table.items() if parent in found} - found
        if not more:
            return found - {pid}
        found |= more


def wait_for(condition, seconds):
    end = time.time() + seconds
    while time.time() < end:
        if condition():
            return True
        time.sleep(0.05)
    return False


def every_signal_does_what_it_does():
    # in the child: what starts the tests may ignore some (nohup, a shell's background job), and a child inherits that
    for name in ("SIGINT", "SIGTERM", "SIGHUP"):
        signal.signal(getattr(signal, name), signal.SIG_DFL)


@pytest.fixture
def started_run():
    """Starts iotest with 2 workers, or program, which calls it, in a process group and with a temporary folder of its own;
    what a failed test leaves of it is ended. Returns its Popen and a set for the pids of its processes."""
    started = []

    def _start(*args, program=None):
        # not below tmp_path: Python's socket in it has to have a short name
        temporary = tempfile.mkdtemp(prefix="iotest", dir="/tmp")
        command = [str(MODULE)] if program is None else ["-c", program]
        proc = subprocess.Popen([sys.executable, *command, "-nl", "-nr", "-z", "-bt", "1", "-pc", "2", *args],
                                cwd=str(MODULE.parent), env=dict(os.environ, TMPDIR=temporary, PYTHONUNBUFFERED="1"),
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, start_new_session=True,
                                preexec_fn=every_signal_does_what_it_does)
        proc.temporary = temporary
        started.append((proc, set()))
        return started[-1]

    yield _start
    for proc, pids in started:
        if proc.poll() is None:
            pids |= descendants(proc.pid)
            proc.kill()
            proc.wait()
        # its own processes, by their pids
        for pid in pids & set(process_table()):
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
        proc.stdout.close()
        proc.stderr.close()
        shutil.rmtree(proc.temporary)


# beside the workers, by how they are started: Python's resource tracker, then its fork server
OTHER_PROCESSES = {"fork": 0, "spawn": 1, "forkserver": 2}


def both_say(proc, text):
    # reads the run's output until both workers have printed it. Two that print at once can come out on one line
    seen = 0
    for line in proc.stdout:
        seen += line.count(text)
        if seen == 2:
            return True
    return False


@pytest.fixture
def waiting_run(started_run):
    """Starts a run whose workers all wait for --start_at, an hour ahead."""
    def _start(work, modes, *args, program=None):
        proc, pids = started_run("-v", "-fs", "1k", "-fc", "2", "-d", str(work), "--start_at", str(time.time() + 3600), *args, *modes,
                                 program=program)
        # a worker prints this when it comes to its wait: one that is still importing prints a traceback of its own on Ctrl+C
        assert both_say(proc, "primed, waiting for")
        pids.update(descendants(proc.pid))
        # the workers and what Python itself starts, nothing of iotest's
        assert len(pids) == 2 + OTHER_PROCESSES[multiprocessing.get_start_method()]
        return proc, pids

    return _start


def all_gone(pids, seconds=20):
    return wait_for(lambda: not pids & set(process_table()), seconds)


def send(proc, signame, group=False):
    # to the main process alone, as kill does, or to every process, as a terminal's Ctrl+C or a job scheduler
    (os.killpg if group else os.kill)(proc.pid, getattr(signal, signame))


def assert_stopped(proc, pids, signame):
    out, err = proc.communicate(timeout=60)
    if signame == "SIGINT":
        # Python's own way to end, and its one traceback: the workers print none
        assert proc.returncode != 0
        assert err.count("Traceback") == 1 and err.rstrip().endswith("KeyboardInterrupt"), err
    else:
        assert proc.returncode == 128 + getattr(signal, signame), out + err
        assert "Traceback" not in err and "ignored" not in err, err
    assert all_gone(pids)
    # Python's own: the folder of its fork server's socket
    assert os.listdir(proc.temporary) == []
    return out


@posix_only
@pytest.mark.parametrize("signame", ["SIGTERM", "SIGHUP"])
def test_a_stopped_simultaneous_run_leaves_no_process_and_no_tree(waiting_run, tmp_path, signame):
    work = tmp_path / "w"
    proc, pids = waiting_run(work, ["simultaneous"])
    assert [p.name.startswith(".iotest_simul_") for p in work.iterdir()] == [True]
    send(proc, signame)
    assert_stopped(proc, pids, signame)
    assert list(work.iterdir()) == []


@posix_only
@pytest.mark.parametrize("signame,group,cleanup", [("SIGTERM", False, True), ("SIGTERM", False, False), ("SIGINT", False, True),
                                                   ("SIGINT", False, False), ("SIGINT", True, True), ("SIGHUP", True, True)])
def test_a_stopped_run_cleans_up_or_says_what_it_left(waiting_run, tmp_path, signame, group, cleanup):
    work = tmp_path / "w"
    first = subprocess.run([sys.executable, str(MODULE), "-fs", "1k", "-fc", "2", "-pc", "2", "-d", str(work), "-nl", "-nr", "-z",
                            "-bt", "1", "write"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
    assert first.returncode == 0, first.stdout
    proc, pids = waiting_run(work, ["read"], *(["-cl"] if cleanup else []))
    send(proc, signame, group)
    out = assert_stopped(proc, pids, signame)
    if cleanup:
        assert list(work.iterdir()) == []
        assert "--cleanup" not in out
    else:
        assert f"Left 4 test files (4.00 KiB) in {work}; use -cl/--cleanup to remove them." in out
        assert len(list(work.rglob("temp_*.bin"))) == 4


@posix_only
@pytest.mark.parametrize("signames", [("SIGHUP", "SIGTERM"), ("SIGTERM", "SIGTERM")])
def test_a_second_stop_signal_neither_cuts_the_clean_up_nor_prints_an_error(signames):
    # both wait when Python looks at the first, as when a login session ends
    code = "\n".join([
        "import signal, sys, threading, time, iotest",
        "iotest.handle_stop_signals(iotest.stop_run)",
        "signals = [getattr(signal, name) for name in sys.argv[1:]]",
        "signal.pthread_sigmask(signal.SIG_BLOCK, signals)",
        # to this thread alone: numpy brings threads of its own, which would take a signal of the process
        "for number in signals: signal.pthread_kill(threading.get_ident(), number)",
        "try:",
        "    signal.pthread_sigmask(signal.SIG_UNBLOCK, signals)",
        "    time.sleep(5)",
        "finally:",
        "    signal.pthread_kill(threading.get_ident(), signals[1])",
        "    for _ in range(100000): pass",
        "    print('cleaned up')"])
    done = subprocess.run([sys.executable, "-c", code, *signames], cwd=str(MODULE.parent), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          universal_newlines=True, check=False, preexec_fn=every_signal_does_what_it_does)
    assert (done.returncode, done.stdout, done.stderr) == (128 + getattr(signal, signames[0]), "cleaned up\n", "")


def is_made(work, pattern):
    # index makes and removes its folders all the time: os.walk() does not mind one that goes while it looks
    return any(fnmatch.fnmatch(name, pattern) for _, folders, files in os.walk(str(work)) for name in folders + files)


@posix_only
@pytest.mark.parametrize("mode,made,signame,group", [
    ("write", "temp_*.bin", "SIGTERM", False),
    ("write", "temp_*.bin", "SIGINT", True),
    ("comprehensive", "temp_*.bin*", "SIGTERM", True),
    ("index", "temp_*.index", "SIGTERM", False),
    ("meta", "meta_*", "SIGINT", False),
    # its layout pass
    ("simultaneous", "read_*.bin", "SIGHUP", True),
])
def test_a_run_stopped_at_work_leaves_nothing(started_run, tmp_path, mode, made, signame, group):
    # with -cl, a few files into a pass of 100,000
    work = tmp_path / "w"
    proc, pids = started_run("-fs", "1k", "-fc", "100000", "-d", str(work), "-cl", mode)
    assert wait_for(lambda: is_made(work, made), 60)
    pids.update(descendants(proc.pid))
    send(proc, signame, group)
    assert_stopped(proc, pids, signame)
    assert list(work.iterdir()) == []


@posix_only
@pytest.mark.parametrize("mode", ["write", "simultaneous"])
def test_a_stopped_tuning_run_leaves_nothing(started_run, tmp_path, mode):
    # after its first attempt, just as the next run (another attempt, or the final one for the JSON) starts its first
    # process: the line comes out right before that
    work = tmp_path / "w"
    proc, pids = started_run("-fs", "1k", "-fc", "2", "-d", str(work), "-cl", "-j", str(tmp_path / "o.json"), "-wtpt", "1k", mode)
    assert any("tpt attempt 1:" in line for line in proc.stdout)
    send(proc, "SIGTERM")
    # its output ends when the last of its processes does. Python may print the exception, where it dropped it in the callback
    # of an object that goes away (one of 300 stops in such a run, 2026-12-25); the run ends all the same
    out, err = proc.communicate(timeout=60)
    assert proc.returncode == 143, out + err
    assert list(work.iterdir()) == os.listdir(proc.temporary) == []


# iotest, which gets SIGTERM as it starts its {number}th process: in a hook that Python runs after a fork, where it drops an
# exception, or right after the fork, when nothing in iotest knows the new process yet
STOPPED_AT_A_FORK = """
import multiprocessing, os, signal, iotest

forks = 0

def stop():
    global forks
    forks += 1
    if forks == {number}:
        os.kill(os.getpid(), signal.SIGTERM)

def fork(real=os.fork):
    pid = real()
    if pid:
        stop()
    return pid

if {in_hook}:
    os.register_at_fork(after_in_parent=stop)
else:
    os.fork = fork
multiprocessing.set_start_method("fork")
iotest.climain()
"""


@posix_only
@pytest.mark.parametrize("in_hook", [False, pytest.param(True, marks=pytest.mark.skipif(sys.version_info < (3, 7), reason="no such hooks"))])
# the one process of the generation benchmark, the first of the layout pass and the first of the timed one
@pytest.mark.parametrize("number", [1, 2, 3])
def test_a_stop_that_comes_while_a_process_is_started_ends_the_run(started_run, tmp_path, number, in_hook):
    work = tmp_path / "w"
    proc, pids = started_run("-fs", "1k", "-fc", "2", "-d", str(work), "--start_at", str(time.time() + 3600), "simultaneous",
                             program=STOPPED_AT_A_FORK.format(number=number, in_hook=in_hook))
    # its output ends when the last of its processes does
    assert_stopped(proc, pids, "SIGTERM")
    assert list(work.iterdir()) == []


# iotest, which gets SIGTERM while Python drops what is raised: in the callback of an object that goes away once the only pass is done
STOPPED_IN_A_CALLBACK = """
import os, signal, weakref, iotest

class Object:
    pass

def goes_away(*args, real=iotest.pass_time):
    thing = Object()
    weakref.finalize(thing, os.kill, os.getpid(), signal.SIGTERM)
    del thing
    return real(*args)

iotest.pass_time = goes_away
iotest.climain()
"""


@posix_only
def test_a_stop_that_python_drops_is_not_forgotten(started_run, tmp_path):
    work = tmp_path / "w"
    proc, _ = started_run("-fs", "1k", "-fc", "2", "-d", str(work), "-cl", "write", program=STOPPED_IN_A_CALLBACK)
    out, err = proc.communicate(timeout=60)
    assert "SystemExit: 143" in err
    assert proc.returncode == 143, out + err
    assert list(work.iterdir()) == os.listdir(proc.temporary) == []


# what a stop signal must not depend on: a worker that takes no notice of SIGTERM, as one that Python has just forked (it drops
# the signals that came until then) ...
DEAF_WORKERS = """
import multiprocessing, signal, time, iotest

def deaf(*args):
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    print("deaf", flush=True)
    time.sleep(3600)

iotest.benchmarkGenSpeed = deaf
multiprocessing.set_start_method("fork")
iotest.climain()
"""

# ... and the main process's wait, which a signal does not wake when another thread takes it (nor Ctrl+C on Windows)
A_THREAD_TAKES_THE_SIGNAL = """
import signal, threading, time, iotest

threading.Thread(target=time.sleep, args=(3600,), daemon=True).start()
signal.pthread_sigmask(signal.SIG_BLOCK, [signal.SIGHUP])
iotest.climain()
"""


@posix_only
def test_a_worker_that_takes_no_notice_of_signals_ends_too(started_run, tmp_path):
    proc, pids = started_run("-fs", "1k", "-fc", "2", "-d", str(tmp_path / "w"), "write", program=DEAF_WORKERS)
    assert both_say(proc, "deaf")
    pids.update(descendants(proc.pid))
    send(proc, "SIGTERM")
    assert_stopped(proc, pids, "SIGTERM")


@posix_only
def test_a_stop_signal_that_another_thread_takes_ends_the_run(waiting_run, tmp_path):
    work = tmp_path / "w"
    proc, pids = waiting_run(work, ["simultaneous"], program=A_THREAD_TAKES_THE_SIGNAL)
    send(proc, "SIGHUP")
    assert_stopped(proc, pids, "SIGHUP")
    assert list(work.iterdir()) == []


@posix_only
def test_a_second_stop_signal_does_not_cut_the_clean_up_short(waiting_run, tmp_path):
    # timeout(1) signals the process and then its group
    work = tmp_path / "w"
    proc, pids = waiting_run(work, ["simultaneous"])
    send(proc, "SIGTERM")
    send(proc, "SIGTERM", group=True)
    assert_stopped(proc, pids, "SIGTERM")
    assert list(work.iterdir()) == []


@posix_only
def test_an_ignored_hangup_stays_ignored(tmp_path):
    # nohup iotest ... &, and then the terminal is closed: every process of its group gets the signal
    work = tmp_path / "w"
    proc = subprocess.Popen(
        [sys.executable, str(MODULE), "-fs", "1k", "-fc", "2", "-pc", "2", "-d", str(work), "-nl", "-nr", "-z", "-bt", "1",
         "--start_at", str(time.time() + 10), "write"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, start_new_session=True,
        preexec_fn=lambda: signal.signal(signal.SIGHUP, signal.SIG_IGN))
    # the signal reaches it while it waits, not after it is done
    waits = any("for --start_at (" in line for line in proc.stdout)
    send(proc, "SIGHUP", group=True)
    out, err = proc.communicate(timeout=60)
    assert waits
    assert proc.returncode == 0, out + err
    assert len(list(work.rglob("temp_*.bin"))) == 4


@posix_only
@pytest.mark.skipif(sys.version_info < (3, 8), reason="multiprocessing.parent_process() came with Python 3.8")
def test_no_process_outlives_a_killed_run_and_the_next_one_names_what_it_left(waiting_run, tmp_path):
    work = tmp_path / "w"
    proc, pids = waiting_run(work, ["simultaneous"])
    proc.kill()
    assert all_gone(pids)
    (tree,) = work.iterdir()
    after = subprocess.run([sys.executable, str(MODULE), "-fs", "1k", "-fc", "1", "-pc", "1", "-d", str(work), "-nl", "-nr", "-z",
                            "-bt", "1", "-cl", "write"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True, check=False)
    assert after.returncode == 0, after.stdout
    assert f"Found the files of another simultaneous run: {tree}. Delete them, unless that run is still going." in after.stdout
    # named, not deleted: that run could be going on another host
    assert list(work.iterdir()) == [tree]


@posix_only
def test_a_killed_run_leaves_no_process_after_its_pass(started_run, tmp_path):
    # Python 3.6 and 3.7 too, where a worker cannot tell that its parent is gone. 3.73.0's manager process stayed for good there
    proc, pids = started_run("-v", "-fs", "1k", "-fc", "2", "-d", str(tmp_path / "w"), "--start_at", str(time.time() + 6), "write")
    assert both_say(proc, "primed, waiting for")
    pids.update(descendants(proc.pid))
    proc.kill()
    assert all_gone(pids, 60)
    # and none has a word to say as it ends, with nobody left to read its result
    assert proc.stderr.read() == ""


# the second of two workers waits with 5 MiB, of which its pipe holds 64 KiB, until it is its turn, which never comes
A_RESULT_THAT_WAITS = """
import multiprocessing, time, iotest

def worker(file_count, file_size, directory, mode, counter, *args):
    print("done", flush=True)
    if counter == "0000":
        time.sleep(3600)
    return bytes(5 * 2**20)

iotest.worker = worker
multiprocessing.set_start_method("fork")
iotest.climain()
"""


@posix_only
@pytest.mark.parametrize("signame", ["SIGTERM", "SIGINT", pytest.param("SIGKILL", marks=pytest.mark.skipif(
    sys.version_info < (3, 8), reason="multiprocessing.parent_process() came with Python 3.8"))])
def test_a_run_that_ends_while_a_result_waits_leaves_no_process(started_run, tmp_path, signame):
    proc, pids = started_run("-fs", "1k", "-fc", "2", "-d", str(tmp_path / "w"), "write", program=A_RESULT_THAT_WAITS)
    assert both_say(proc, "done")
    # the second is at its hand-over by then
    time.sleep(0.5)
    pids.update(descendants(proc.pid))
    send(proc, signame)
    if signame == "SIGKILL":
        assert all_gone(pids)
    else:
        assert_stopped(proc, pids, signame)


# a machine that has no thread left (ulimit -u, a container's limit on processes)
NO_THREAD_LEFT = """
import multiprocessing, threading, iotest

def refused(self):
    raise RuntimeError("can't start new thread")

threading.Thread.start = refused
multiprocessing.set_start_method("fork")
iotest.climain()
"""


@posix_only
def test_a_run_needs_no_thread(started_run, tmp_path):
    # 3.73.0's manager process answered each worker in a thread of its own: without one the run hung
    work = tmp_path / "w"
    proc, pids = started_run("-fs", "1k", "-fc", "2", "-d", str(work), "write", "simultaneous", program=NO_THREAD_LEFT)
    # as soon as they are there, so that none is left when this fails
    assert wait_for(lambda: descendants(proc.pid), 60)
    pids.update(descendants(proc.pid))
    out, err = proc.communicate(timeout=60)
    assert proc.returncode == 0, out + err
    assert len(list(work.rglob("temp_*.bin"))) == 4


def test_cleanup_happens_when_a_run_fails(run_main, iotest_mod, work_dir, monkeypatch):
    def broken_report(*a, **k):
        raise RuntimeError("report failed")

    monkeypatch.setattr(iotest_mod, "calc_iops", broken_report)
    with pytest.raises(RuntimeError):
        run_main(["write", "meta"], process_count=2, file_count=2, cleanup=True)
    assert list(work_dir.iterdir()) == []


def test_a_refused_run_deletes_nothing(run_main, iotest_mod, work_dir, monkeypatch):
    # the files an earlier run left; this one never got to write
    run_main(["write"], file_count=2)
    monkeypatch.setattr(iotest_mod, "check_free_space", lambda *a, **k: False)
    with pytest.raises(SystemExit):
        run_main(["write"], file_count=2, cleanup=True)
    assert len(list(work_dir.rglob("temp_*.bin"))) == 2


def test_cleanup_and_hint_cover_what_a_stopped_pass_was_at(iotest_mod, work_dir):
    # comprehensive renames each file, index makes a folder beside it
    worker_dir = work_dir / "0000"
    worker_dir.mkdir()
    for name in ("temp_1.bin", "temp_2.bin.moved", "temp_10.bin", "temp_3.bin", "temp_1.bin.txt"):
        (worker_dir / name).write_bytes(b"x" * 100)
    (worker_dir / "temp_2.bin.index").mkdir()
    # -fc 2: neither temp_3 nor temp_10 is this run's
    assert "Left 2 test files (200.00 B)" in iotest_mod.leftover_hint([str(work_dir)], 1, 2)
    iotest_mod.cleanup_worker_files([str(work_dir)], 1, 2)
    assert sorted(p.name for p in worker_dir.iterdir()) == ["temp_1.bin.txt", "temp_10.bin", "temp_3.bin"]


@pytest.mark.patches_workers
def test_when_the_wait_for_the_workers_ends_early_they_are_ended_first(run_main, iotest_mod, work_dir, monkeypatch, tmp_path):
    # Ctrl+C in the main process, a few files into a pass of 100,000: no worker writes on beside the clean-up
    real = iotest_mod.start_and_join

    def interrupted(processes):
        for p in processes:
            p.start()
        started.extend(processes)
        assert wait_for(lambda: len(list(work_dir.rglob("temp_*.bin"))) >= 2, 60)
        raise KeyboardInterrupt

    started = []
    monkeypatch.setattr(iotest_mod, "start_and_join",
        lambda processes: interrupted(processes) if processes[0]._target is iotest_mod.worker else real(processes))
    with pytest.raises(KeyboardInterrupt):
        run_main(["write"], process_count=2, file_count=10**5, cleanup=True)
    assert len(started) == 2 and not any(p.is_alive() for p in started)
    assert list(work_dir.iterdir()) == []


@pytest.mark.parametrize("tuning", [False, True])
def test_a_run_stopped_at_the_memory_warning_deletes_nothing(iotest_mod, run_main, work_dir, rec_tl, monkeypatch, tuning):
    # "Exit now (press Ctrl+C)": it has written nothing yet, and the files are an earlier run's
    def ctrl_c(seconds):
        raise KeyboardInterrupt

    run_main(["write"], file_count=2)
    monkeypatch.setattr(iotest_mod, "read_meminfo", lambda: (1000, 10**9))
    monkeypatch.setattr(iotest_mod.time, "sleep", ctrl_c)
    options = iotest_mod.RunOptions(file_size=1024, file_count=2, process_count=1, directories=str(work_dir), modes=["read"],
        zeros=True, no_report=True, benchmark_time=1, cleanup=True)
    with pytest.raises(KeyboardInterrupt):
        if tuning:
            iotest_mod.tune_for_targets(options, rec_tl, None, 1)
        else:
            iotest_mod.run_iotest(options, tl=rec_tl)
    assert any("Exit now (press Ctrl+C)" in m for m in rec_tl.logged)
    assert len(list(work_dir.rglob("temp_*.bin"))) == 2


@pytest.mark.parametrize("stop", [KeyboardInterrupt(), SystemExit(143)])
@pytest.mark.parametrize("clean_up,mode,process_count", [("cleanup_worker_files", "write", 1), ("cleanup_simultaneous_tree", "simultaneous", 2)])
@pytest.mark.parametrize("tuning", [False, True])
def test_a_stop_while_files_are_deleted_comes_after_it(iotest_mod, work_dir, rec_tl, monkeypatch, clean_up, mode, process_count, tuning, stop):
    real, calls = getattr(iotest_mod, clean_up), []

    def stopped_once(*args):
        calls.append(args)
        if len(calls) == 1:
            raise stop
        real(*args)

    monkeypatch.setattr(iotest_mod, clean_up, stopped_once)
    options = iotest_mod.RunOptions(file_size=1024, file_count=2, process_count=process_count, directories=str(work_dir), modes=[mode],
        zeros=True, no_report=True, benchmark_time=1, cleanup=True)
    with pytest.raises(type(stop)):
        if tuning:
            iotest_mod.tune_for_targets(options, rec_tl, 1, None)
        else:
            iotest_mod.run_iotest(options, tl=rec_tl)
    assert len(calls) >= 2
    assert list(work_dir.iterdir()) == []


def test_a_clean_up_that_was_cut_short_says_what_is_left(iotest_mod, rec_tl, work_dir, monkeypatch):
    # a second Ctrl+C, while -cl deletes the files
    def cut_short(*args):
        raise KeyboardInterrupt

    monkeypatch.setattr(iotest_mod, "cleanup_worker_files", cut_short)
    monkeypatch.setattr(iotest_mod, "handle_stop_signals", lambda handler: None)
    monkeypatch.setattr(iotest_mod.Tee_Logger, "teeLogger", lambda **k: rec_tl)
    monkeypatch.setattr(sys, "argv", ["iotest", "-fs", "1k", "-fc", "2", "-pc", "1", "-bt", "1", "-nr", "-z", "-d", str(work_dir),
                                      "-cl", "write"])
    with pytest.raises(KeyboardInterrupt):
        iotest_mod.climain()
    assert any(m.startswith("Left 2 test files (2.00 KiB)") for m in rec_tl.printed)


def test_only_trees_named_as_iotest_names_them_are_said_to_be_a_runs(iotest_mod, work_dir):
    # what anybody else puts there does not get into the output
    ours = work_dir / ".iotest_simul_2026-12-25_03-24-00"
    for name in (ours.name, ".iotest_simul_", ".iotest_simul_notes", ".iotest_simul_2026-12-25 kept"):
        (work_dir / name).mkdir()
    assert iotest_mod.left_trees_hint([str(work_dir)]) == (
        f"Found the files of another simultaneous run: {ours}. Delete them, unless that run is still going.")


def test_a_tuned_runs_clean_up_covers_its_meta_passes(iotest_mod, work_dir, rec_tl, monkeypatch):
    # stopped in the first of them: the files that it had created are still there
    real = iotest_mod.run_processes

    def stopped(processes):
        creates = processes[0]._args[3:4] == ("meta_create",)
        real(processes)
        if creates:
            raise KeyboardInterrupt

    monkeypatch.setattr(iotest_mod, "run_processes", stopped)
    options = iotest_mod.RunOptions(file_size=1024, file_count=2, process_count=2, directories=str(work_dir), modes=["write", "meta"],
        zeros=True, no_report=True, benchmark_time=1, cleanup=True)
    with pytest.raises(KeyboardInterrupt):
        iotest_mod.tune_for_targets(options, rec_tl, 1, None)
    assert list(work_dir.iterdir()) == []
