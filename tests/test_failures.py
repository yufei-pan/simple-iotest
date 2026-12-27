import json
import math
import os
import signal
import sys
import time

import pytest


def block_with_dir(path):
    # a directory where iotest expects a regular file makes open() fail
    path.mkdir(parents=True)
    return path


def in_error(path):
    # an OSError names the path by its repr, which doubles the backslashes of a Windows path
    return repr(str(path))


@pytest.mark.parametrize("helper", ["create_file", "read_file"])
def test_data_helpers_return_error_text_on_failure(iotest_mod, tmp_path, helper):
    blocker = block_with_dir(tmp_path / "f.bin")
    if helper == "create_file":
        result = iotest_mod.create_file(str(blocker), b"\x00" * 64, 64, quiet=True)
    else:
        result = iotest_mod.read_file(str(blocker), 64, quiet=True)
        assert result == (None, f"{blocker} is missing or not 64 bytes")
        return
    op = iotest_mod.op_time(result)
    assert isinstance(op, str)
    assert in_error(blocker) in op


def test_metadata_helpers_return_error_text_on_failure(iotest_mod, tmp_path):
    missing = tmp_path / "missing.bin"
    for result in (
        iotest_mod.move_file(str(missing), str(tmp_path / "dst.bin"), quiet=True),
        iotest_mod.stat_file(str(missing), quiet=True),
    ):
        op = iotest_mod.op_time(result)
        assert isinstance(op, str)
        assert in_error(missing) in op
    # a regular file where index_file wants to create its directory
    (tmp_path / "x.bin.index").write_bytes(b"")
    op = iotest_mod.op_time(iotest_mod.index_file(str(tmp_path / "x.bin"), quiet=True))
    assert isinstance(op, str)
    assert "x.bin.index" in op


def test_failed_write_is_counted_not_timed(run_main, work_dir, rec_tl):
    blocker = block_with_dir(work_dir / "0000" / "temp_2.bin")
    result = run_main(["write"], file_count=2, tl=rec_tl)
    times = result["outResults"]["write"]
    assert len(times) == 1
    # a failure used to be recorded as seconds-since-boot
    assert times[0] < 60
    errors = result["failedOps"]["write"]
    assert len(errors) == 1
    assert in_error(blocker) in errors[0]
    # only the one successful 1 KiB write counts toward the reported size
    size_line = next(line for line in "\n".join(rec_tl.printed).splitlines() if line.startswith("Total write size"))
    assert size_line.endswith("1.00 KiB")


def test_all_ops_failed_reports_first_error_without_crashing(run_main, work_dir, rec_tl):
    blocker = block_with_dir(work_dir / "0000" / "temp_1.bin")
    result = run_main(["write"], tl=rec_tl)
    assert result["outResults"]["write"] == []
    assert len(result["failedOps"]["write"]) == 1
    assert in_error(blocker) in "\n".join(rec_tl.printed)


def test_comprehensive_failures_stay_on_their_own_op(run_main, work_dir):
    block_with_dir(work_dir / "0000" / "temp_1.bin")
    result = run_main(["comprehensive"])
    failed = {key: len(errors) for key, errors in result["failedOps"].items()}
    # the write fails on the blocker directory; rename and stat work on a directory,
    # then reading the renamed directory fails
    assert failed == {"write": 1, "move": 0, "stat": 0, "read": 1}
    assert all(math.isfinite(t) for t in result["totalTime"].values())


def test_a_failed_stat_fails_its_op_and_the_comprehensive_worker_goes_on(iotest_mod, work_dir, monkeypatch):
    # stat_file() keeps its three-part result when the stat fails, which the worker reads the size from
    real_stat = os.stat

    def stat(path, *args, **kwargs):
        # only stat_file's own call fails; read_file's size check still finds the file
        if sys._getframe(1).f_code.co_name == "stat_file":
            raise PermissionError(13, "Permission denied", str(path))
        return real_stat(path, *args, **kwargs)

    monkeypatch.setattr(iotest_mod.os, "stat", stat)
    results = [iotest_mod.worker(2, 1024, str(work_dir), "comprehensive", "0", True, True, 0)[0]]
    # each file's write, move, stat and read, in turn
    samples = list(iotest_mod.result_samples(results))
    assert len(samples) == 8
    assert all(isinstance(s, str) and "Permission denied" in s for s in samples[2::4])
    assert not any(isinstance(s, str) for position, s in enumerate(samples) if position % 4 != 2)


def test_simultaneous_write_failure_is_counted(run_main, work_dir):
    block_with_dir(work_dir / ".iotest_simul_t" / "worker_0000" / "write_1.bin")
    result = run_main(["simultaneous"], process_count=2, simultaneous_run_id="t")
    assert result["outResults"]["write"] == []
    assert len(result["failedOps"]["write"]) == 1
    assert result["failedOps"]["read"] == []
    assert len(result["outResults"]["read"]) == 1


def test_failed_ops_keys_follow_repeated_mode_renames(run_main, work_dir):
    block_with_dir(work_dir / "0000" / "temp_1.bin")
    result = run_main(["write", "write"])
    assert set(result["failedOps"]) == {"write_1", "write_2"}
    assert set(result["failedOps"]) == set(result["outResults"])


@pytest.mark.parametrize(
    "blocked,file_count,expected",
    [
        ("temp_2.bin", 2, "1 of 2 ops failed"),
        ("temp_1.bin", 1, "all 1 ops failed"),
    ],
)
def test_short_report_mentions_failures(run_main, work_dir, webhook, blocked, file_count, expected):
    url, received = webhook()
    block_with_dir(work_dir / "0000" / blocked)
    run_main(["write"], file_count=file_count, message_end_point_address=url)
    (request,) = received()
    assert expected in request["json"]["content"]


def test_tuning_attempt_with_failures_exits(iotest_mod, work_dir, rec_tl, tiny):
    block_with_dir(work_dir / "0000" / "temp_1.bin")
    options = iotest_mod.RunOptions(
        file_size=tiny["file_size"], file_count=1, process_count=1, directories=str(work_dir),
        modes=["write"], quiet=True, zeros=True, stealth=False, threshold_to_report_anomaly=0,
        benchmark_time=tiny["benchmarkTime"])
    with pytest.raises(SystemExit) as ei:
        iotest_mod._run_tuning_main(options, rec_tl, 1)
    assert ei.value.code == 1


def test_final_tuning_run_with_failures_exits(iotest_mod, work_dir, rec_tl, tiny):
    block_with_dir(work_dir / "0000" / "temp_1.bin")
    # no_report=False is what makes the final run happen at all
    options = iotest_mod.RunOptions(
        file_size=tiny["file_size"], file_count=1, process_count=1, directories=str(work_dir),
        modes=["write"], quiet=True, zeros=True, stealth=False, message_end_point_address=None,
        no_report=False, threshold_to_report_anomaly=0, benchmark_time=tiny["benchmarkTime"])
    with pytest.raises(SystemExit) as ei:
        iotest_mod._finalize_tuning_run(options, rec_tl, 1)
    assert ei.value.code == 1


def test_worker_that_dies_counts_its_ops_as_failed(run_main, work_dir, webhook):
    # a regular file where the worker wants its directory: os.makedirs raises and the
    # process dies before its loop, handing back no results at all
    (work_dir / "0000").write_text("")
    url, received = webhook()
    result = run_main(["write"], file_count=3, message_end_point_address=url)
    assert result["outResults"]["write"] == []
    assert len(result["failedOps"]["write"]) == 3
    assert result["totalTime"] == {}
    (request,) = received()
    assert "all 3 ops failed" in request["json"]["content"]


@pytest.mark.parametrize("modes,key", [(["write"], "write"), (["comprehensive"], "write"),
    # Windows opens no folder for a worker that only reads: each of its reads fails, and it comes back
    pytest.param(["simultaneous"], "read", marks=pytest.mark.skipif(sys.platform == "win32", reason="the worker does not die"))])
def test_the_call_figures_are_those_of_the_workers_that_came_back(run_main, work_dir, tmp_path, modes, key):
    # one of the two that write (or read) dies: 3.73.0 divided the other's time by both, for twice its speed
    simultaneous = modes == ["simultaneous"]
    path = tmp_path / "out.json"
    if simultaneous:
        # worker 0001 finds its layout, and then a file where its folder was
        first = run_main(modes, process_count=4, file_count=3, simultaneous_run_id="t", simultaneous_skip_cleanup=True)
        assert first["failedOps"]["read"] == []
        tree = work_dir / ".iotest_simul_t"
        (tree / "worker_0001").rename(tree / "away")
        (tree / "worker_0001").write_text("")
    else:
        (work_dir / "0001").write_text("")
    result = run_main(modes, process_count=4 if simultaneous else 2, file_count=3, json_path=str(path), simultaneous_run_id="t",
        simultaneous_skip_layout=True)
    times = result["outResults"][key]
    assert len(times) == 3 and len(result["failedOps"][key]) == 3
    entry = json.loads(path.read_text())["results"][key]
    assert entry["iops_call"] == pytest.approx(3 / sum(times))
    assert entry["bytes_per_s_call"] == pytest.approx(3 * 1024 / sum(times))
    # how many ran, as before
    assert entry["process_count"] == 2


def test_dead_comprehensive_worker_fails_every_step(run_main, work_dir):
    (work_dir / "0000").write_text("")
    result = run_main(["comprehensive"], file_count=2)
    assert {key: len(errors) for key, errors in result["failedOps"].items()} == {
        "write": 2, "move": 2, "stat": 2, "read": 2}


def test_what_many_workers_return_at_the_same_moment_all_comes_back(iotest_mod):
    # under every start method. 3.72.0's workers all went to one process, which on macOS refused those beyond its queue
    processes = [iotest_mod.Process(target=bytes, args=(count,)) for count in range(40)]
    iotest_mod.run_processes(processes)
    assert [p.result for p in processes] == [bytes(count) for count in range(40)]
    assert iotest_mod.dead_worker_errors(processes, 1) == []


def test_a_result_larger_than_a_pipe_holds_comes_back(iotest_mod):
    # a pipe holds 64 KiB: the later workers wait with the rest until it is their turn
    sizes = [0, 5 * 2 ** 20, 2 ** 20, 5 * 2 ** 20]
    processes = [iotest_mod.Process(target=bytes, args=(size,)) for size in sizes]
    iotest_mod.run_processes(processes)
    assert [len(p.result) for p in processes] == sizes


@pytest.mark.patches_workers
def test_a_worker_killed_while_it_hands_over_costs_only_its_own_results(iotest_mod, tmp_path):
    # the OOM killer's SIGKILL, for example. The first worker, which the main process waits for, kills the second, which has
    # not got rid of its 5 MiB
    pid_file = tmp_path / "pid"

    def big_result():
        pid_file.write_text(str(os.getpid()))
        return bytes(5 * 2 ** 20)

    def killer():
        while not (pid_file.exists() and pid_file.read_text()):
            time.sleep(0.01)
        time.sleep(0.5)
        os.kill(int(pid_file.read_text()), signal.SIGKILL)
        return "done"

    processes = [iotest_mod.Process(target=killer, args=()), iotest_mod.Process(target=big_result, args=()),
                 iotest_mod.Process(target=bytes, args=(5 * 2 ** 20,))]
    iotest_mod.run_processes(processes)
    assert [p.result for p in processes] == ["done", None, bytes(5 * 2 ** 20)]
    assert iotest_mod.dead_worker_errors(processes, 2) == [
        f"worker process exited with code {-signal.SIGKILL} before reporting results"] * 2


@pytest.mark.parametrize("mode", ["read", "random"])
def test_a_file_that_cannot_be_laid_out_is_reported_and_its_pass_skipped(run_main, iotest_mod, work_dir, rec_tl, mode):
    # the write's error says why the file is not there; a read of the rest would be another benchmark
    blocker = block_with_dir(work_dir / "0000" / "temp_2.bin")
    result = run_main([mode, "index"], process_count=2, file_count=2, tl=rec_tl)
    assert set(result["outResults"]) == {"layout", "index"}
    (error,) = result["failedOps"]["layout"]
    assert in_error(blocker) in error
    assert iotest_mod.total_failed_ops(result) == 1
    assert "Failed layout ops:      \t1 of 4, first error: " + error in "\n".join(rec_tl.printed)


@pytest.mark.parametrize("present", [None, 63, "dir"])
def test_a_missing_or_wrong_size_file_fails_the_read(iotest_mod, tmp_path, present):
    target = tmp_path / "f.bin"
    if present == "dir":
        target.mkdir()
    elif present is not None:
        target.write_bytes(b"\x01" * present)
    op = iotest_mod.op_time(iotest_mod.read_file(str(target), 64, quiet=True))
    assert op == f"{target} is missing or not 64 bytes"


def test_a_read_checks_its_file_with_one_stat(iotest_mod, tmp_path, monkeypatch):
    target = tmp_path / "f.bin"
    target.write_bytes(b"\x01" * 64)
    stats = []
    real_stat = iotest_mod.os.stat
    monkeypatch.setattr(iotest_mod.os, "stat", lambda *a, **k: stats.append(a[0]) or real_stat(*a, **k))
    for name in ("isfile", "getsize"):
        monkeypatch.setattr(iotest_mod.os.path, name, lambda *a: pytest.fail("a second stat"))
    op = iotest_mod.op_time(iotest_mod.read_file(str(target), 64, quiet=True))
    assert not isinstance(op, str), op
    assert stats == [str(target)]
