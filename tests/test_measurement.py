import os
import re
import tracemalloc
import time
import types

import pytest

import iotest as iotest_module


def test_fadvise_runs_after_fsync_and_not_before_the_write(iotest_mod, tmp_path, monkeypatch):
    if not hasattr(os, "posix_fadvise"):
        pytest.skip("no os.posix_fadvise here")
    calls = []
    real_fsync = os.fsync
    real_writev = os.writev

    def spy_fsync(fd):
        calls.append("fsync")
        real_fsync(fd)

    def spy_writev(fd, bufs):
        calls.append("write")
        return real_writev(fd, bufs)

    monkeypatch.setattr(iotest_mod.os, "fsync", spy_fsync)
    monkeypatch.setattr(iotest_mod.os, "writev", spy_writev)
    monkeypatch.setattr(iotest_mod.os, "posix_fadvise", lambda *a: calls.append("fadvise"))
    start, end = iotest_mod.create_file(str(tmp_path / "f.bin"), b"\x01" * 4096, 4096, quiet=True)
    assert end > start
    assert calls == ["write", "fsync", "fadvise"]


def test_the_whole_file_leaves_the_page_cache(iotest_mod, tmp_path, monkeypatch):
    # asked for by its size, Linux 4.7 to 4.15 keeps a last page that the file does not fill: 0 means up to the end
    if not hasattr(os, "posix_fadvise"):
        pytest.skip("no os.posix_fadvise here")
    asked = []
    monkeypatch.setattr(iotest_mod.os, "posix_fadvise", lambda fd, *what: asked.append(what))
    iotest_mod.create_file(str(tmp_path / "f.bin"), b"\x01" * 100, 100, quiet=True)
    iotest_mod.read_file(str(tmp_path / "f.bin"), 100, quiet=True)
    assert asked == [(0, 0, os.POSIX_FADV_DONTNEED)] * 2


def test_fadvise_is_not_part_of_the_timed_write(iotest_mod, tmp_path, monkeypatch):
    if not hasattr(os, "posix_fadvise"):
        pytest.skip("no os.posix_fadvise here")
    clock = iter(range(100, 200))
    monkeypatch.setattr(iotest_mod.time, "perf_counter", lambda: next(clock))
    marks = []
    monkeypatch.setattr(iotest_mod.os, "posix_fadvise", lambda *a: marks.append(next(clock)))
    start, end = iotest_mod.create_file(str(tmp_path / "f.bin"), b"\x01" * 64, 64, quiet=True)
    # the clock ticks once at start and once at end; fadvise ticks after both
    assert (start, end) == (100, 101)
    assert marks == [102]


@pytest.mark.skipif(iotest_module.fcntl is None, reason="fcntl is not available on Windows")
@pytest.mark.parametrize("op", ["write", "read"])
def test_f_nocache_is_set_when_the_constant_exists(iotest_mod, tmp_path, monkeypatch, op):
    target = tmp_path / "f.bin"
    target.write_bytes(b"\x01" * 64)
    seen = []
    monkeypatch.setattr(iotest_mod.fcntl, "F_NOCACHE", 48, raising=False)
    monkeypatch.setattr(iotest_mod.fcntl, "fcntl", lambda fd, cmd, arg=0: seen.append((cmd, arg)))
    if op == "write":
        iotest_mod.create_file(str(target), b"\x01" * 64, 64, quiet=True)
    else:
        iotest_mod.read_file(str(target), 64, quiet=True)
    assert seen == [(48, 1)]


@pytest.mark.skipif(iotest_module.fcntl is None, reason="fcntl is not available on Windows")
def test_f_nocache_is_skipped_without_the_constant(iotest_mod, tmp_path, monkeypatch):
    seen = []
    if hasattr(iotest_mod.fcntl, "F_NOCACHE"):
        monkeypatch.delattr(iotest_mod.fcntl, "F_NOCACHE")
    monkeypatch.setattr(iotest_mod.fcntl, "fcntl", lambda *a: seen.append(a))
    iotest_mod.create_file(str(tmp_path / "f.bin"), b"\x01" * 64, 64, quiet=True)
    assert seen == []


def test_late_worker_is_recorded(iotest_mod, work_dir):
    start = iotest_mod.shared_clock() - 5
    _, late, _ = iotest_mod.worker(1, 1024, str(work_dir), "write", "0", True, True, start)
    assert late >= 5


def test_punctual_worker_is_not_recorded(iotest_mod, work_dir):
    start = iotest_mod.shared_clock() + 0.3
    _, late, _ = iotest_mod.worker(1, 1024, str(work_dir), "write", "0", True, True, start)
    assert late is None


def make_late(iotest_mod, monkeypatch, seconds=5):
    real_worker = iotest_mod.worker

    def late_worker(*args):
        args = list(args)
        # thread_start_time
        args[7] -= seconds
        return real_worker(*args)

    monkeypatch.setattr(iotest_mod, "worker", late_worker)


@pytest.mark.patches_workers
def test_late_start_is_reported_and_warned(run_main, rec_tl, iotest_mod, monkeypatch):
    make_late(iotest_mod, monkeypatch)
    result = run_main(["write"], tl=rec_tl, process_count=2)
    n, longest = result["late_starts"]["write"]
    assert n == 2 and longest > 2
    line = [m for m in rec_tl.printed if "Late starts:" in m]
    assert len(line) == 1
    assert "Late starts:           \t2 of 2 workers, up to " in line[0]
    assert " s late (sync figures include the delay)" in line[0]
    # and they do
    assert result["totalTime"]["write"] > longest
    assert len([m for m in rec_tl.logged if "started late" in m]) == 1


@pytest.mark.patches_workers
def test_late_start_line_in_every_section_of_the_pass(run_main, rec_tl, iotest_mod, monkeypatch):
    make_late(iotest_mod, monkeypatch)
    result = run_main(["comprehensive"], tl=rec_tl)
    assert set(result["late_starts"]) == {"write", "move", "stat", "read"}
    assert "\n".join(rec_tl.printed).count("Late starts:") == 4
    assert len([m for m in rec_tl.logged if "started late" in m]) == 1


def test_no_late_line_when_nobody_is_late(run_main, rec_tl):
    result = run_main(["write"], tl=rec_tl)
    assert result["late_starts"] == {"write": (0, 0.0)}
    assert not any("Late starts" in m for m in rec_tl.messages)


@pytest.mark.patches_workers
def test_late_starts_follow_renamed_keys(run_main, iotest_mod, monkeypatch):
    make_late(iotest_mod, monkeypatch)
    result = run_main(["write", "write"])
    assert set(result["late_starts"]) == set(result["outResults"]) == {"write_1", "write_2"}


@pytest.mark.patches_workers
def test_random_mode_reports_reads_and_writes_separately(run_main, rec_tl, iotest_mod, monkeypatch):
    # both kinds must occur, so alternate instead of relying on luck
    flips = iter([1, 0, 1, 0])
    monkeypatch.setattr(iotest_mod.random, "getrandbits", lambda n: next(flips))
    result = run_main(["random"], tl=rec_tl, file_count=4)
    assert set(result["outResults"]) == {"random_write", "random_read"}
    assert len(result["outResults"]["random_write"]) == 2
    assert len(result["outResults"]["random_read"]) == 2
    text = "\n".join(rec_tl.printed)
    assert "Report for random_write mode:" in text
    assert "random_read bandwidth (sync):" in text
    assert "random_write bandwidth (call):" in text
    assert result["totalTime"]["random_write"] == result["totalTime"]["random_read"]
    assert result["mode_process_counts"] == {"random_write": 1, "random_read": 1}


@pytest.mark.patches_workers
def test_random_mode_only_lists_kinds_that_occurred(run_main, iotest_mod, monkeypatch):
    monkeypatch.setattr(iotest_mod.random, "getrandbits", lambda n: 1)
    result = run_main(["random"], file_count=2)
    assert list(result["outResults"]) == ["random_write"]


@pytest.mark.patches_workers
def test_random_mode_csv_columns_follow_the_keys(run_main, iotest_mod, work_dir, monkeypatch):
    flips = iter([1, 0, 1, 0])
    monkeypatch.setattr(iotest_mod.random, "getrandbits", lambda n: next(flips))
    run_main(["random"], file_count=4, no_report=False)
    csvs = [p for p in work_dir.glob("*.csv") if not p.name.endswith("_ops.csv")]
    assert len(csvs) == 1
    assert csvs[0].read_text().splitlines()[0] == "random_write_time,random_read_time"


@pytest.mark.patches_workers
def test_random_mode_dead_worker_failures_go_under_random(run_main, iotest_mod, monkeypatch):
    def dying_worker(*args):
        os._exit(3)

    monkeypatch.setattr(iotest_mod, "worker", dying_worker)
    result = run_main(["random"], file_count=2)
    assert list(result["outResults"]) == ["random"]
    assert len(result["failedOps"]["random"]) == 2
    assert result["late_starts"] == {"random": (0, 0.0)}
    # nobody was left to say when the pass was over
    assert result["totalTime"] == {}


def test_comprehensive_sections_carry_the_estimate_note(run_main, rec_tl):
    result = run_main(["comprehensive"], tl=rec_tl)
    assert result["sync_estimated"] == {"write": True, "move": True, "stat": True, "read": True}
    text = "\n".join(rec_tl.printed)
    note = "Note: sync figures are estimates: comprehensive mode splits the pass time across write/move/stat/read by their share of op time."
    assert text.count(note) == 4
    assert note + "\n" + "-" * 80 in text


@pytest.mark.patches_workers
def test_comprehensive_splits_the_pass_time_by_op_time(run_main, iotest_mod, monkeypatch):
    # write, move, stat and read share the pass's wall time in proportion to their op time: the worker says that it
    # was done 1000 s after the pass's start
    real = iotest_mod.results_record
    monkeypatch.setattr(iotest_mod, "results_record", lambda samples, kinds=None, ended=None: real(samples, kinds, 1000.0))
    result = run_main(["comprehensive"], file_count=4)
    keys = ("write", "move", "stat", "read")
    op_time = {key: sum(result["outResults"][key]) for key in keys}
    for key in keys:
        assert result["totalTime"][key] == pytest.approx(1000 * op_time[key] / sum(op_time.values()))


@pytest.mark.patches_workers
@pytest.mark.parametrize("slow,fast", [("write", "read"), ("read", "write")])
def test_each_simultaneous_role_is_timed_to_its_own_last_op(run_main, iotest_mod, monkeypatch, slow, fast):
    # the writers' files take far longer than the readers' (or the other way round): the sync figures of the role
    # that is done first are over its own time, not over the other's
    helper = {"write": "create_file", "read": "read_file"}[slow]
    real = getattr(iotest_mod, helper)

    def slowed(file_name, *args, **kwargs):
        if os.path.basename(file_name).startswith(slow):
            time.sleep(0.5)
        return real(file_name, *args, **kwargs)

    result = run_main(["simultaneous"], process_count=2, file_count=1)
    assert iotest_mod.total_failed_ops(result) == 0
    monkeypatch.setattr(iotest_mod, helper, slowed)
    result = run_main(["simultaneous"], process_count=2, file_count=4)
    assert iotest_mod.total_failed_ops(result) == 0
    assert result["totalTime"][slow] >= 2
    assert result["totalTime"][fast] < 1


@pytest.mark.patches_workers
@pytest.mark.parametrize("modes,process_count", [(["write", "read", "random", "index"], 1), (["comprehensive"], 1),
                                                 (["meta"], 1), (["simultaneous"], 2)])
def test_what_a_worker_does_after_its_last_op_is_not_in_the_pass_time(run_main, iotest_mod, monkeypatch, modes, process_count):
    # handing the results over and leaving take time too (more on a busy host): no figure counts it
    real = iotest_mod.worker

    def worker(*args, **kwargs):
        came_back = real(*args, **kwargs)
        time.sleep(1)
        return came_back

    monkeypatch.setattr(iotest_mod, "worker", worker)
    result = run_main(modes, process_count=process_count, file_count=2)
    assert iotest_mod.total_failed_ops(result) == 0
    # comprehensive's four keys share one pass's time
    times = result["totalTime"]
    longest = sum(times.values()) if modes == ["comprehensive"] else max(times.values())
    assert 0 < longest < 1


@pytest.mark.patches_workers
@pytest.mark.parametrize("modes,key", [(["read"], "read"), (["random"], "random_read"), (["comprehensive", "read"], "read_2")])
def test_no_figure_counts_the_writing_of_files_a_read_did_not_find(run_main, iotest_mod, monkeypatch, modes, key):
    # a new directory (or one a comprehensive pass has emptied): the files are laid out before the pass's clock
    # starts, however long that takes. random only reads here
    real = iotest_mod.create_file

    def slow(*args, **kwargs):
        time.sleep(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(iotest_mod, "create_file", slow)
    monkeypatch.setattr(iotest_mod.random, "getrandbits", lambda n: 0)
    result = run_main(modes, file_count=2)
    assert iotest_mod.total_failed_ops(result) == 0
    assert len(result["outResults"][key]) == 2
    assert 0 < result["totalTime"][key] < 1


def test_plain_write_pass_has_no_estimate_note(run_main, rec_tl):
    result = run_main(["write"], tl=rec_tl)
    assert result["sync_estimated"] == {"write": False}
    assert not any("sync figures are estimates" in m for m in rec_tl.messages)


MiB = 2 ** 20


def test_read_buffer_alloc_time(iotest_mod):
    alloc = iotest_mod.read_buffer_alloc_time
    margin = iotest_mod.ALLOC_MARGIN
    # one worker: its buffer at the measured rate, plus the margin
    assert alloc(2 ** 30, 1, 2 ** 30) == pytest.approx(1 * margin)
    # parallel workers share the memory bandwidth: together at most twice as fast as one
    assert alloc(2 ** 30, 2, 2 ** 30) == pytest.approx(1 * margin)
    assert alloc(2 ** 30, 8, 2 ** 30) == pytest.approx(4 * margin)
    assert alloc(512 * MiB, 8, 2 ** 30) == pytest.approx(2 * margin)
    # no worker allocates one, or no rate could be measured
    assert alloc(2 ** 30, 0, 2 ** 30) == 0
    assert alloc(2 ** 30, 8, None) == 0


def test_process_start_delay(iotest_mod):
    assert iotest_mod.process_start_delay(36) == pytest.approx(1.18)
    assert iotest_mod.process_start_delay(36, 0.5, 2.0) == pytest.approx(3.68)


@pytest.mark.parametrize(
    "modes,writers,workers",
    [
        (["read"], None, 6),
        (["random"], None, 6),
        (["comprehensive"], None, 6),
        (["write", "read", "index"], None, 6),
        # simultaneous: only its readers
        (["simultaneous"], None, 3),
        (["simultaneous"], 4, 2),
        (["write"], None, 0),
        (["index", "meta"], None, 0),
    ],
)
def test_read_buffer_workers(iotest_mod, modes, writers, workers):
    assert iotest_mod.read_buffer_workers(modes, 6, iotest_mod.simultaneous_split(6, writers)[1]) == workers


def test_alloc_speed_sample_is_at_most_64_mib(iotest_mod):
    tracemalloc.start()
    try:
        speed = iotest_mod.measure_alloc_speed(8 * 2 ** 30)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert speed > 0
    assert 64 * MiB <= peak < 65 * MiB


@pytest.mark.parametrize("prepared", [True, False])
def test_start_delay_covers_read_buffer_allocation(run_main, iotest_mod, monkeypatch, rec_tl, prepared):
    # 100 KiB/s: 2 workers x 1 KiB buffers take 2 KiB / (2 x 100 KiB/s) = 0.01 s, plus the margin. Read workers
    # generate nothing, whether the files are there or a layout pass writes them first
    if prepared:
        run_main(["write"], process_count=2)
    sizes = []
    monkeypatch.setattr(iotest_mod, "measure_alloc_speed", lambda size: sizes.append(size) or 100 * 1024)
    run_main(["read"], process_count=2, tl=rec_tl)
    assert sizes == [1024]
    alloc = 0.01 * iotest_mod.ALLOC_MARGIN
    assert f"Read buffer alloc time:\t{alloc:.4f} s" in rec_tl.printed
    delays = [line for line in rec_tl.printed if line.startswith("Process start delay:")]
    (delay,) = delays
    assert float(delay.split("\t")[1].split()[0]) == pytest.approx(0.005 * 2 + 1 + alloc, abs=2e-4)


def test_write_runs_add_no_read_buffer_allocation(run_main, iotest_mod, monkeypatch, rec_tl):
    monkeypatch.setattr(iotest_mod, "measure_alloc_speed", lambda size: pytest.fail("no read buffers to time"))
    run_main(["write", "index"], tl=rec_tl)
    assert not any(line.startswith("Read buffer alloc time") for line in rec_tl.printed)
    assert sum(line.startswith("Process start delay") for line in rec_tl.printed) == 1


def test_simultaneous_reader_allocates_its_buffer_before_the_start_barrier(iotest_mod, work_dir, rec_tl, monkeypatch):
    iotest_mod.run_layout(1, 4096, [str(work_dir)], "t", [0], True, True, rec_tl)
    made_at = []
    real = bytearray

    def spy(*args):
        if args == (4096,):
            made_at.append(iotest_mod.time.perf_counter())
        return real(*args)

    monkeypatch.setattr(iotest_mod, "bytearray", spy, raising=False)
    # the start goes in on shared_clock(); the worker's own clock is perf_counter()
    start, local_start = iotest_mod.shared_clock() + 0.3, iotest_mod.time.perf_counter() + 0.3
    record, _, _ = iotest_mod.worker(1, 4096, str(work_dir), "read", iotest_mod.worker_counter_name(0), True, True, start,
        simultaneous_run_id="t")
    assert len(made_at) == 1 and made_at[0] < local_start
    assert not [s for s in iotest_mod.result_samples([record]) if isinstance(s, str)]


QUIET_MODES = ["write", "read", "random", "comprehensive", "index", "meta_create"]


@pytest.mark.parametrize("mode", QUIET_MODES)
def test_quiet_workers_build_no_per_op_log_line(iotest_mod, work_dir, monkeypatch, mode):
    # with -q (the default) a log line per op costs about as much as a fast metadata op, inside the timed pass
    if mode in ("read", "random"):
        iotest_mod.worker(3, 1024, str(work_dir), "write", "0000", True, True, 0)
    monkeypatch.setattr(iotest_mod, "format_op", lambda *a: pytest.fail("a log line was built"))
    results = [iotest_mod.worker(3, 1024, str(work_dir), mode, "0000", True, True, 0)[0]]
    assert not [s for s in iotest_mod.result_samples(results) if isinstance(s, str)]


@pytest.mark.parametrize("role", ["write", "read"])
def test_quiet_simultaneous_workers_build_no_per_op_log_line(iotest_mod, work_dir, monkeypatch, role):
    iotest_mod.layout_worker(3, 1024, str(work_dir), "t", "0000", True, True)
    monkeypatch.setattr(iotest_mod, "format_op", lambda *a: pytest.fail("a log line was built"))
    results = [iotest_mod.worker(3, 1024, str(work_dir), role, "0000", True, True, 0, simultaneous_run_id="t")[0]]
    assert not [s for s in iotest_mod.result_samples(results) if isinstance(s, str)]


def test_quiet_workers_print_a_progress_digit_every_tenth_of_their_files(iotest_mod, work_dir, capsys):
    # the control of the next test: a plain quiet worker prints its digits, each after a carriage return
    iotest_mod.worker(3, 1024, str(work_dir), "write", "0000", True, True, 0)
    assert capsys.readouterr().out == "\r0\r1\r2"


@pytest.mark.parametrize("role", ["write", "read"])
def test_quiet_simultaneous_workers_print_no_progress_digits(iotest_mod, work_dir, capsys, role):
    iotest_mod.layout_worker(3, 1024, str(work_dir), "t", "0000", True, True)
    capsys.readouterr()
    iotest_mod.worker(3, 1024, str(work_dir), role, "0000", True, True, 0, simultaneous_run_id="t")
    captured = capsys.readouterr()
    assert (captured.out, captured.err) == ("", "")


@pytest.mark.parametrize("role", ["write", "read"])
def test_simultaneous_workers_use_their_runs_tree_and_the_role_names(iotest_mod, work_dir, role):
    # the layout leaves read_<i>.bin; a writer adds write_<i>.bin beside them, a reader adds nothing, and
    # neither touches the plain worker directory
    iotest_mod.layout_worker(3, 1024, str(work_dir), "t", "0000", True, True)
    iotest_mod.worker(3, 1024, str(work_dir), role, "0000", True, True, 0, simultaneous_run_id="t")
    names = {f"read_{i}.bin" for i in (1, 2, 3)} | ({f"write_{i}.bin" for i in (1, 2, 3)} if role == "write" else set())
    assert {p.name for p in (work_dir / ".iotest_simul_t" / "worker_0000").iterdir()} == names
    assert [p.name for p in work_dir.iterdir()] == [".iotest_simul_t"]


@pytest.mark.parametrize("mode,writes", [("meta_create", False), ("index", False), ("write", True), ("read", False)])
def test_only_passes_that_may_write_make_a_write_call_per_file(iotest_mod, work_dir, monkeypatch, mode, writes):
    made = []
    real_partial = iotest_mod.functools.partial

    def partial(func, *args, **kwargs):
        if getattr(func, "__func__", None) is iotest_mod.FileContent.write:
            made.append(kwargs["index"])
        return real_partial(func, *args, **kwargs)

    monkeypatch.setattr(iotest_mod, "functools", types.SimpleNamespace(partial=partial))
    iotest_mod.worker(3, 1024, str(work_dir), mode, "0000", True, True, 0)
    assert made == ([0, 1, 2] if writes else [])


@pytest.mark.parametrize("mode,verb", [("write", "Wrote"), ("read", "Read"), ("index", "Indexed"),
                                       ("meta_stat", "Stat"), ("meta_unlink", "Unlink")])
def test_verbose_workers_name_each_op(iotest_mod, work_dir, capsys, mode, verb):
    # read needs the files, and the meta passes the create's
    if mode == "read":
        iotest_mod.worker(3, 1024, str(work_dir), "write", "0000", True, True, 0)
    if mode.startswith("meta_"):
        iotest_mod.worker(3, 1024, str(work_dir), "meta_create", "0000", True, True, 0)
        if mode == "meta_unlink":
            iotest_mod.worker(3, 1024, str(work_dir), "meta_stat", "0000", True, True, 0)
    capsys.readouterr()
    iotest_mod.worker(3, 1024, str(work_dir), mode, "0000", False, True, 0)
    lines = [line for line in capsys.readouterr().out.splitlines() if "\tFile " in line]
    assert len(lines) == 3
    assert all(re.search(r"\t%s\t\d+\.\d+(e-\d+)? s" % verb, line) for line in lines), lines


@pytest.mark.parametrize("role,verb", [("write", "Wrote"), ("read", "Read")])
def test_verbose_simultaneous_workers_log_their_mode_ops_lateness_and_end(iotest_mod, work_dir, capsys, role, verb):
    iotest_mod.layout_worker(3, 1024, str(work_dir), "t", "0000", True, True)
    capsys.readouterr()
    _, late, _ = iotest_mod.worker(3, 1024, str(work_dir), role, "0000", False, True, iotest_mod.shared_clock() - 5,
        simultaneous_run_id="t")
    lines = capsys.readouterr().out.splitlines()
    assert re.search(r"Worker 0000 scheduled to start at -\d+\.\d{4} later in %s mode\.\x1b" % role, lines[0])
    assert late >= 5
    assert len([line for line in lines if "Worker 0000 started late, expected start time " in line]) == 1
    assert len([line for line in lines if "\tFile " in line and "\t%s\t" % verb in line]) == 3
    assert lines[-1].endswith("Worker 0000 finished.\x1b[0m")


def test_verbose_workers_log_each_op_as_before(iotest_mod, work_dir, capsys):
    iotest_mod.worker(12, 1024, str(work_dir), "meta_create", "0000", False, True, 0)
    lines = [line for line in capsys.readouterr().out.splitlines() if "\tCreate\t" in line]
    assert len(lines) == 12
    path = iotest_mod.meta_file_path(str(work_dir), "0000", 0, 12)
    assert re.search(r"\[Process %d\]\tFile 01/12:\t%s\tCreate\t\S+ s" % (os.getpid(), re.escape(path)), lines[0])
