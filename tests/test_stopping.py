import os
import signal
import subprocess
import sys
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


@pytest.fixture
def waiting_run(tmp_path):
    """Starts a run whose workers all wait for --start_at, an hour ahead; returns (its Popen, the pids of its processes)."""
    started = []

    def _start(work, modes, *args, workers=2, **popen):
        proc = subprocess.Popen(
            [sys.executable, str(MODULE), "-fs", "1k", "-fc", "2", "-pc", str(workers), "-d", str(work), "-nl", "-nr", "-z",
             "-bt", "1", "--start_at", str(time.time() + 3600), *args, *modes],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, **popen)
        started.append((proc, set()))
        # printed (and flushed) when the pass's processes start
        for line in proc.stdout:
            if "for --start_at (" in line:
                break
        # the manager and the workers are all there, and their number no longer changes
        assert wait_for(lambda: len(descendants(proc.pid)) >= workers + 1, 60)
        time.sleep(1)
        pids = descendants(proc.pid)
        started[-1][1].update(pids)
        return proc, pids

    yield _start
    for proc, pids in started:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        # what a failed test left: its own processes, by the pids taken above
        for pid in pids & set(process_table()):
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
        proc.stdout.close()
        proc.stderr.close()


def all_gone(pids, seconds=20):
    return wait_for(lambda: not pids & set(process_table()), seconds)


@posix_only
@pytest.mark.parametrize("signame", ["SIGTERM", "SIGHUP"])
def test_a_stopped_simultaneous_run_leaves_no_process_and_no_tree(waiting_run, tmp_path, signame):
    work = tmp_path / "w"
    proc, pids = waiting_run(work, ["simultaneous"])
    assert [p.name.startswith(".iotest_simul_") for p in work.iterdir()] == [True]
    proc.send_signal(getattr(signal, signame))
    out, err = proc.communicate(timeout=60)
    assert proc.returncode == 128 + getattr(signal, signame), out + err
    assert list(work.iterdir()) == []
    assert all_gone(pids)
    assert "Traceback" not in err


@posix_only
@pytest.mark.parametrize("signame,cleanup", [("SIGTERM", True), ("SIGTERM", False), ("SIGINT", True), ("SIGINT", False)])
def test_a_stopped_run_cleans_up_or_says_what_it_left(waiting_run, tmp_path, signame, cleanup):
    # the signal goes to the main process alone, as kill sends it
    work = tmp_path / "w"
    first = subprocess.run([sys.executable, str(MODULE), "-fs", "1k", "-fc", "2", "-pc", "2", "-d", str(work), "-nl", "-nr", "-z",
                            "-bt", "1", "write"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
    assert first.returncode == 0, first.stdout
    proc, pids = waiting_run(work, ["read"], *(["-cl"] if cleanup else []))
    proc.send_signal(getattr(signal, signame))
    out, err = proc.communicate(timeout=60)
    assert proc.returncode != 0
    assert all_gone(pids)
    if cleanup:
        assert list(work.iterdir()) == []
        assert "--cleanup" not in out
    else:
        assert f"Left 4 test files (4.00 KiB) in {work}; use -cl/--cleanup to remove them." in out
        assert len(list(work.rglob("temp_*.bin"))) == 4


@posix_only
def test_a_second_stop_signal_does_not_cut_the_clean_up_short(waiting_run, tmp_path):
    # timeout(1) signals the process and then its group
    work = tmp_path / "w"
    proc, pids = waiting_run(work, ["simultaneous"], start_new_session=True)
    proc.send_signal(signal.SIGTERM)
    os.killpg(proc.pid, signal.SIGTERM)
    out, err = proc.communicate(timeout=60)
    assert proc.returncode == 128 + signal.SIGTERM, out + err
    assert list(work.iterdir()) == []
    assert all_gone(pids)


@posix_only
def test_an_ignored_hangup_stays_ignored(tmp_path):
    # nohup iotest ... &
    work = tmp_path / "w"
    proc = subprocess.Popen(
        [sys.executable, str(MODULE), "-fs", "1k", "-fc", "2", "-pc", "2", "-d", str(work), "-nl", "-nr", "-z", "-bt", "1",
         "--start_at", str(time.time() + 6), "write"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True,
        preexec_fn=lambda: signal.signal(signal.SIGHUP, signal.SIG_IGN))
    for line in proc.stdout:
        if "for --start_at (" in line:
            break
    proc.send_signal(signal.SIGHUP)
    out, err = proc.communicate(timeout=60)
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
