import math
import random

import pytest


def assert_finite_positive(x):
    assert x is not None
    assert math.isfinite(x)
    assert x > 0


def test_tuning_attempt_write_bandwidth(iotest_mod, work_dir, make_tl, tiny):
    options = iotest_mod.RunOptions(
        file_size=tiny["file_size"],
        file_count=tiny["file_count"],
        process_count=2,
        directories=str(work_dir),
        modes=["write"],
        quiet=tiny["quiet"],
        zeros=tiny["zeros"],
        stealth=True,
        threshold_to_report_anomaly=0,
        benchmark_time=tiny["benchmarkTime"],
    )
    result = iotest_mod._run_tuning_main(options, make_tl(), 2)
    assert_finite_positive(iotest_mod.measure_role_bandwidth(result, "write"))


def test_tuning_attempt_reports_nothing_and_leaves_the_options_unchanged(iotest_mod, work_dir, rec_tl):
    # tuning reuses one options object for every attempt and for the final reported run
    options = iotest_mod.RunOptions(
        file_size=1024, file_count=1, process_count=1, directories=str(work_dir), modes=["write"],
        zeros=True, no_report=False, message_end_point_address="http://127.0.0.1:9/unused",
        benchmark_time=1,
    )
    before = dict(vars(options))
    iotest_mod.run_iotest(options, tl=rec_tl, tuning_attempt=True)
    assert vars(options) == before
    assert list(work_dir.glob("iotest_*")) == []
    assert not any("short report" in m for m in rec_tl.messages)


def test_tune_single_role_low_target_decreases_pc(iotest_mod, work_dir, make_tl, tiny, monkeypatch):
    pcs = []
    real = iotest_mod._run_tuning_main

    def spy(options, tl, process_count, *args, **kwargs):
        pcs.append(process_count)
        return real(options, tl, process_count, *args, **kwargs)

    monkeypatch.setattr(iotest_mod, "_run_tuning_main", spy)
    # Avoid final full re-run cost/noise
    monkeypatch.setattr(iotest_mod, "_finalize_tuning_run", lambda *a, **k: None)

    options = iotest_mod.RunOptions(
        file_size=tiny["file_size"],
        file_count=tiny["file_count"],
        process_count=4,
        directories=str(work_dir),
        modes=["write"],
        quiet=tiny["quiet"],
        zeros=tiny["zeros"],
        stealth=True,
        no_report=True,
        benchmark_time=tiny["benchmarkTime"],
    )
    iotest_mod.tune_for_targets(options, make_tl(), 1, None)  # absurdly low B/s target
    assert pcs, "expected at least one tuning attempt"
    # Either decreased across attempts, or best-effort accept at pc=1
    assert min(pcs) <= pcs[0]
    if len(pcs) > 1:
        assert pcs[1] < pcs[0]
    else:
        assert pcs[-1] == 1


def test_tune_single_role_high_target_exits(iotest_mod, work_dir, make_tl, tiny):
    options = iotest_mod.RunOptions(
        file_size=tiny["file_size"],
        file_count=tiny["file_count"],
        process_count=2,
        directories=str(work_dir),
        modes=["write"],
        quiet=tiny["quiet"],
        zeros=tiny["zeros"],
        stealth=True,
        no_report=True,
        benchmark_time=tiny["benchmarkTime"],
    )
    with pytest.raises(SystemExit) as ei:
        iotest_mod.tune_for_targets(options, make_tl(), 10**15, None)
    assert ei.value.code == 1


def test_tune_for_targets_read_path(iotest_mod, work_dir, make_tl, tiny, monkeypatch):
    # Seed files for read mode
    iotest_mod.main(
        tiny["file_size"],
        tiny["file_count"],
        2,
        str(work_dir),
        ["write"],
        tiny["quiet"],
        tiny["zeros"],
        tl=make_tl(),
        no_report=True,
        benchmarkTime=tiny["benchmarkTime"],
    )
    monkeypatch.setattr(iotest_mod, "_finalize_tuning_run", lambda *a, **k: None)
    # Drive through public entry with low read target (decrease-only / best-effort)
    options = iotest_mod.RunOptions(
        file_size=tiny["file_size"],
        file_count=tiny["file_count"],
        process_count=2,
        directories=str(work_dir),
        modes=["read"],
        quiet=tiny["quiet"],
        zeros=tiny["zeros"],
        stealth=True,
        no_report=True,
        benchmark_time=tiny["benchmarkTime"],
    )
    iotest_mod.tune_for_targets(options, make_tl(), None, 1)


def test_tune_simultaneous_dual_target_low(iotest_mod, work_dir, make_tl, tiny, monkeypatch):
    monkeypatch.setattr(iotest_mod, "_finalize_tuning_run", lambda *a, **k: None)
    # May SystemExit if either role cannot meet; low targets should succeed or accept pc=1 path
    options = iotest_mod.RunOptions(
        file_size=tiny["file_size"],
        file_count=tiny["file_count"],
        process_count=4,
        directories=str(work_dir),
        modes=["simultaneous"],
        quiet=tiny["quiet"],
        zeros=tiny["zeros"],
        stealth=True,
        no_report=True,
        benchmark_time=tiny["benchmarkTime"],
    )
    try:
        iotest_mod.tune_for_targets(options, make_tl(), 1, 1)
    except SystemExit as e:
        # Documented failure path if a role measures below target mid-tune
        assert e.code == 1


# ---------------------------------------------------------------------------
# two targets that share one process count (-wtpt + -rtpt on
# write+read / comprehensive) or one. _run_tuning_main and measure_role_bandwidth are
# stubbed so each branch is driven deterministically instead of depending on
# real disk throughput.
# ---------------------------------------------------------------------------


def _stub_runtime(iotest_mod, monkeypatch, process_count, write_bps, read_bps):
    """Stub tuning I/O: canned result + fixed measured bandwidths."""
    monkeypatch.setattr(
        iotest_mod,
        "_run_tuning_main",
        lambda *a, **k: {"process_count": process_count, "outResults": {}, "totalTime": {}},
    )
    monkeypatch.setattr(
        iotest_mod,
        "measure_role_bandwidth",
        lambda result, role: {"write": write_bps, "read": read_bps}[role],
    )


def _call_dual(iotest_mod, work_dir, rec_tl, write_target, read_target, **kw):
    defaults = dict(
        file_size=1024,
        file_count=1,
        process_count=4,
        directory=str(work_dir),
        modes=["write", "read"],
        quiet=True,
        zeros=True,
        tl=rec_tl,
    )
    defaults.update(kw)
    options = iotest_mod.RunOptions(
        file_size=defaults["file_size"], file_count=defaults["file_count"],
        process_count=defaults["process_count"], directories=defaults["directory"],
        modes=defaults["modes"], quiet=defaults["quiet"], zeros=defaults["zeros"],
        stealth=True, no_report=True, benchmark_time=1,
    )
    iotest_mod.tune_for_targets(options, defaults["tl"], write_target, read_target)


def test_dual_role_shared_pc_targets_met_finalizes(iotest_mod, work_dir, rec_tl, monkeypatch):
    # measured == target -> status 'ok' -> finalize and return 0
    _stub_runtime(iotest_mod, monkeypatch, 4, 1000, 2000)
    finalized = []
    monkeypatch.setattr(iotest_mod, "_finalize_tuning_run", lambda *a, **k: finalized.append(a))
    _call_dual(iotest_mod, work_dir, rec_tl, 1000, 2000)
    assert [a[2] for a in finalized] == [4]


def test_dual_role_shared_pc_best_effort_at_pc1(iotest_mod, work_dir, rec_tl, monkeypatch):
    # measured above target -> both 'above', effective_pc=1 -> accept best effort
    _stub_runtime(iotest_mod, monkeypatch, 1, 1000, 2000)
    finalized = []
    monkeypatch.setattr(iotest_mod, "_finalize_tuning_run", lambda *a, **k: finalized.append(a))
    _call_dual(iotest_mod, work_dir, rec_tl, 100, 100)
    assert [a[2] for a in finalized] == [1]
    assert any("best effort" in m for m in rec_tl.printed)


def test_dual_role_shared_pc_cannot_meet_exits(iotest_mod, work_dir, rec_tl, monkeypatch):
    # measured below target at attempt 1 -> sys.exit(1)
    _stub_runtime(iotest_mod, monkeypatch, 4, 1, 1)
    with pytest.raises(SystemExit) as ei:
        _call_dual(iotest_mod, work_dir, rec_tl, 10**15, 10**15)
    assert ei.value.code == 1


def test_dual_role_shared_pc_cannot_measure_exits(iotest_mod, work_dir, rec_tl, monkeypatch):
    monkeypatch.setattr(
        iotest_mod,
        "_run_tuning_main",
        lambda *a, **k: {"process_count": 4, "outResults": {}, "totalTime": {}},
    )
    monkeypatch.setattr(iotest_mod, "measure_role_bandwidth", lambda result, role: None)
    with pytest.raises(SystemExit) as ei:
        _call_dual(iotest_mod, work_dir, rec_tl, 1000, 2000)
    assert ei.value.code == 1


# ---------------------------------------------------------------------------
# tune_simultaneous (dedicated simultaneous + target tuning). Layout pass and
# tuning I/O are stubbed; the w/r ratio and process-count search is driven with
# fixed measured bandwidth.
# ---------------------------------------------------------------------------


def _call_simul(iotest_mod, work_dir, rec_tl, write_target, read_target, process_count=2):
    options = iotest_mod.RunOptions(
        file_size=1024, file_count=1, process_count=process_count, directories=[str(work_dir)],
        modes=["simultaneous"], quiet=True, zeros=True,
        stealth=True, no_report=True, benchmark_time=1,
    )
    iotest_mod.tune_for_targets(options, rec_tl, write_target, read_target)


def _simul_result(process_count, write_count):
    """What a simultaneous attempt returns."""
    return {"process_count": process_count, "mode_process_counts": {"write": write_count, "read": process_count - write_count},
            "outResults": {}, "totalTime": {}}


def _stub_simul(iotest_mod, monkeypatch, measure):
    """Stub simultaneous tuning I/O; `measure` is the fake bandwidth function."""
    monkeypatch.setattr(iotest_mod, "run_layout", lambda *a, **k: None)
    monkeypatch.setattr(
        iotest_mod,
        "_run_tuning_main",
        lambda options, tl, pc, write_count, session=None: _simul_result(pc, write_count),
    )
    if callable(measure):
        monkeypatch.setattr(iotest_mod, "measure_role_bandwidth", measure)
    else:
        monkeypatch.setattr(
            iotest_mod, "measure_role_bandwidth",
            lambda result, role: measure[role],
        )
    finalized = []
    monkeypatch.setattr(iotest_mod, "_finalize_tuning_run", lambda *a, **k: finalized.append(a))
    return finalized


def final_setting(finalized):
    """(processes, writers) of the one final run."""
    ((options, tl, process_count, writers),) = finalized
    return process_count, writers


def test_simul_tuning_both_targets_met_finalizes(iotest_mod, work_dir, rec_tl, monkeypatch):
    # measured == target for both: the first setting is the one
    finalized = _stub_simul(iotest_mod, monkeypatch, {"write": 1000, "read": 2000})
    _call_simul(iotest_mod, work_dir, rec_tl, 1000, 2000)
    assert final_setting(finalized) == (2, 1)


def test_simul_tuning_both_ok_above_pc2_finalizes(iotest_mod, work_dir, rec_tl, monkeypatch):
    # both within the tolerance at pc=4, split as the targets are: that setting is the one
    finalized = _stub_simul(iotest_mod, monkeypatch, {"write": 1000, "read": 2000})
    _call_simul(iotest_mod, work_dir, rec_tl, 1000, 2000, process_count=4)
    assert final_setting(finalized) == (4, 1)


def test_simul_tuning_cannot_meet_both_exits(iotest_mod, work_dir, rec_tl, monkeypatch):
    _stub_simul(iotest_mod, monkeypatch, {"write": 1, "read": 1})
    with pytest.raises(SystemExit) as ei:
        _call_simul(iotest_mod, work_dir, rec_tl, 10**15, 10**15)
    assert ei.value.code == 1


def test_simul_tuning_write_only_target_reached(iotest_mod, work_dir, rec_tl, monkeypatch):
    finalized = _stub_simul(iotest_mod, monkeypatch, {"write": 1000, "read": 2000})
    _call_simul(iotest_mod, work_dir, rec_tl, 1000, None)
    assert final_setting(finalized) == (2, 1)


def test_simul_tuning_read_only_target_reached(iotest_mod, work_dir, rec_tl, monkeypatch):
    finalized = _stub_simul(iotest_mod, monkeypatch, {"write": 1000, "read": 2000})
    _call_simul(iotest_mod, work_dir, rec_tl, None, 2000)
    assert final_setting(finalized) == (2, 1)


def test_simul_tuning_write_only_below_accepts_last_valid(iotest_mod, work_dir, rec_tl, monkeypatch, tiny):
    # attempt 1: write above, attempt 2 (one writer less): write below
    # -> the first one is accepted and finalized
    values = {"write": [2000, 500], "read": [2000, 2000]}
    counters = {"write": 0, "read": 0}

    def stateful(result, role):
        i = counters[role]
        counters[role] = i + 1
        return values[role][min(i, len(values[role]) - 1)]

    finalized = _stub_simul(iotest_mod, monkeypatch, stateful)
    _call_simul(iotest_mod, work_dir, rec_tl, 1000, None, process_count=4)
    assert final_setting(finalized) == (4, 2)


@pytest.mark.parametrize("role,expected_writers", [("write", 3), ("read", 1)])
def test_simul_tuning_below_target_first_moves_a_worker_to_the_target_role(iotest_mod, work_dir, rec_tl, monkeypatch, role, expected_writers):
    # one target, pc=4 (2 writers + 2 readers), the first attempt below it and no valid configuration yet: the
    # second attempt has one more worker in the target's role, so 3 writers for a write target, 1 for a read target
    measured = iter([500, 1000])
    finalized = _stub_simul(iotest_mod, monkeypatch, lambda result, r: next(measured) if r == role else 2000)
    attempts = []

    def run(options, tl, process_count, simultaneous_write_count=None, session=None):
        attempts.append((process_count, simultaneous_write_count))
        return _simul_result(process_count, simultaneous_write_count)

    monkeypatch.setattr(iotest_mod, "_run_tuning_main", run)
    _call_simul(iotest_mod, work_dir, rec_tl, 1000 if role == "write" else None, 1000 if role == "read" else None,
        process_count=4)
    assert attempts == [(4, 2), (4, expected_writers)]
    assert final_setting(finalized) == (4, expected_writers)


def test_simul_tuning_write_only_above_walks_to_minimum(iotest_mod, work_dir, rec_tl, monkeypatch):
    # write-only, write above target at pc=4 -> fewer writers until one is left,
    # which is accepted as best effort
    finalized = _stub_simul(iotest_mod, monkeypatch, {"write": 10**9, "read": 2000})
    _call_simul(iotest_mod, work_dir, rec_tl, 1000, None, process_count=4)
    assert final_setting(finalized) == (4, 1)


def test_simul_tuning_read_only_above_walks_to_minimum(iotest_mod, work_dir, rec_tl, monkeypatch):
    # read-only, read above target -> fewer readers until one is left
    finalized = _stub_simul(iotest_mod, monkeypatch, {"write": 1000, "read": 10**9})
    _call_simul(iotest_mod, work_dir, rec_tl, None, 1000, process_count=4)
    assert final_setting(finalized) == (4, 3)


def test_simul_tuning_one_below_rebalances_ratio_then_exits(iotest_mod, work_dir, rec_tl, monkeypatch):
    # write below, read ok -> the workers are shared out anew until a split comes
    # back, and none reached both targets -> exit 1
    _stub_simul(iotest_mod, monkeypatch, {"write": 500, "read": 2000})
    with pytest.raises(SystemExit) as ei:
        _call_simul(iotest_mod, work_dir, rec_tl, 1000, 2000, process_count=4)
    assert ei.value.code == 1


def test_simul_tuning_both_above_rebalances_and_accepts(iotest_mod, work_dir, rec_tl, monkeypatch):
    # Both roles well above target -> down to one worker each
    finalized = _stub_simul(iotest_mod, monkeypatch, {"write": 10**9, "read": 10**9})
    _call_simul(iotest_mod, work_dir, rec_tl, 1, 1, process_count=4)
    assert final_setting(finalized) == (2, 1)


def test_simul_tuning_asymmetric_above_ok_finalizes(iotest_mod, work_dir, rec_tl, monkeypatch):
    # write far above, read within the tolerance, and no split has fewer workers
    finalized = _stub_simul(iotest_mod, monkeypatch, {"write": 10**9, "read": 2000})
    _call_simul(iotest_mod, work_dir, rec_tl, 1000, 2000)
    assert final_setting(finalized) == (2, 1)


def test_simul_tuning_starts_with_the_workers_there_is_memory_for(iotest_mod, work_dir, rec_tl, monkeypatch, memory_left, spy_processes):
    # a real run with memory for 2.5 simultaneous workers, asked for 4: a writer and a reader. The check comes before
    # anything is written, the layout too: 3.73.0 laid out with 3 workers first
    memory_left(2.5 * iotest_mod.memory_per_process(["simultaneous"], 1024, 1))
    layout = []
    spy_processes(lambda target, args: layout.append(args[4]) if target is iotest_mod.layout_worker else None)
    finalized = []
    monkeypatch.setattr(iotest_mod, "_finalize_tuning_run", lambda *a, **k: finalized.append(a))
    _call_simul(iotest_mod, work_dir, rec_tl, 1, None, process_count=4)
    assert layout == ["0000"]
    (attempt,) = [m for m in rec_tl.printed if m.startswith("tpt attempt")]
    assert "pc=2 (1w+1r)" in attempt
    assert final_setting(finalized) == (2, 1)


@pytest.mark.parametrize("role,process_count,memory_for,needed,setting", [
    ("write", 36, 10, 4, (10, 4)), ("read", 36, 10, 4, (10, 6)), ("read", 16, 9, 8, (9, 1)),
])
def test_simul_tuning_shares_out_the_workers_that_a_memory_cut_left(iotest_mod, work_dir, rec_tl, monkeypatch, memory_left, role,
                                                                    process_count, memory_for, needed, setting):
    # `needed` workers of the role reach its target: the split moves within those that there is memory for
    memory_left((memory_for + 0.5) * iotest_mod.memory_per_process(["simultaneous"], 1024, 1))
    finalized = _stub_simul(iotest_mod, monkeypatch, lambda result, r: 10 * result["mode_process_counts"][r])
    targets = {"write": None, "read": None, role: 10 * needed - 1}
    _call_simul(iotest_mod, work_dir, rec_tl, targets["write"], targets["read"], process_count=process_count)
    assert final_setting(finalized) == setting


@pytest.mark.parametrize("modes", [["write"], ["simultaneous"]])
def test_a_tuning_asks_for_memory_and_space_once(iotest_mod, work_dir, rec_tl, monkeypatch, memory_left, modes):
    # its runs only get smaller: 3.73.0 warned and waited 15 s before each of them
    sleeps = memory_left(1000, 10**9)
    options = iotest_mod.RunOptions(file_size=1024, file_count=1, process_count=4, directories=str(work_dir), modes=modes,
        zeros=True, no_report=False, benchmark_time=1)
    iotest_mod.tune_for_targets(options, rec_tl, 1, None)
    # several attempts and the final run
    assert sum(m.startswith("tpt attempt") for m in rec_tl.printed) >= 2
    assert sum("continue anyway in" in m for m in rec_tl.logged) == 1
    assert sleeps.count(iotest_mod.MEMORY_WARNING_PAUSE) == 1


def test_a_tuning_without_a_final_run_says_what_makes_its_figures_too_good(iotest_mod, work_dir, rec_tl, monkeypatch):
    # -nr or -S, and no -j, -tl or -addr
    monkeypatch.setattr(iotest_mod, "dedup_warning", lambda directory, mountinfo_lines: "may deduplicate")
    monkeypatch.setattr(iotest_mod, "cache_warning", lambda directory, mountinfo_lines: "may come from a cache")
    # tmp_path can be on a tmpfs, which has a warning of its own
    monkeypatch.setattr(iotest_mod, "memory_warning", lambda directory, mountinfo_lines: None)
    options = iotest_mod.RunOptions(file_size=1024, file_count=1, process_count=2, directories=str(work_dir),
        modes=["write", "read"], zeros=True, no_report=True, benchmark_time=1)
    iotest_mod.tune_for_targets(options, rec_tl, 1, 1)
    # once, before the first attempt
    assert rec_tl.logged[:2] == ["may deduplicate", "may come from a cache"]
    assert not any("may " in m for m in rec_tl.logged[2:] + rec_tl.printed)


@pytest.mark.parametrize("reaches", [True, False])
def test_a_tuned_simultaneous_run_cleans_up_only_what_it_came_to_write(iotest_mod, run_main, work_dir, rec_tl, reaches):
    # its attempts write no plain files: the write pass before is in its final run alone, which there is none of when it gives up
    run_main(["write"], process_count=2, file_count=2)
    options = iotest_mod.RunOptions(file_size=1024, file_count=2, process_count=2, directories=str(work_dir), modes=["write", "simultaneous"],
        zeros=True, no_report=False, benchmark_time=1, cleanup=True)
    if reaches:
        iotest_mod.tune_for_targets(options, rec_tl, 1, None)
    else:
        with pytest.raises(SystemExit):
            iotest_mod.tune_for_targets(options, rec_tl, 2**50, None)
    assert len(list(work_dir.rglob("temp_*.bin"))) == (0 if reaches else 4)


def test_simul_tuning_cannot_measure_exits(iotest_mod, work_dir, rec_tl, monkeypatch):
    _stub_simul(iotest_mod, monkeypatch, {"write": None, "read": None})
    with pytest.raises(SystemExit) as ei:
        _call_simul(iotest_mod, work_dir, rec_tl, 1000, 2000)
    assert ei.value.code == 1


# ---------------------------------------------------------------------------
# The search itself, on made-up storage: a model says what each role moves at the counts an attempt runs with.
# ---------------------------------------------------------------------------


def tune(iotest_mod, monkeypatch, rec_tl, work_dir, model, write_target, read_target, process_count=36, modes=("write",)):
    """Tunes on a model of the storage, model(writers, readers) -> (write B/s, read B/s); a plain pass's workers all
    write, then all read. Returns the counts of the final run: (processes, writers), the writers None for a plain run."""
    def attempt(options, tl, process_count, simultaneous_write_count=None, session=None):
        if simultaneous_write_count is None:
            writers = readers = process_count
        else:
            writers, readers = simultaneous_write_count, process_count - simultaneous_write_count
        assert writers >= 1 and readers >= 1 and process_count <= options.process_count
        write_bps, read_bps = model(writers, readers)
        ran.append((process_count, simultaneous_write_count))
        return {"process_count": process_count, "mode_process_counts": {"write": writers, "read": readers},
                "measured": {"write": write_bps, "read": read_bps}}

    ran, final = [], []
    # as many as asked for, whatever this machine has
    monkeypatch.setattr(iotest_mod, "available_memory", lambda mountinfo_lines: (math.inf, 0, False))
    monkeypatch.setattr(iotest_mod, "run_layout", lambda *a, **k: None, raising=False)
    monkeypatch.setattr(iotest_mod, "run_simultaneous_layout", lambda *a, **k: None, raising=False)
    monkeypatch.setattr(iotest_mod, "_run_tuning_main", attempt)
    monkeypatch.setattr(iotest_mod, "measure_role_bandwidth", lambda result, role: result["measured"][role])
    monkeypatch.setattr(iotest_mod, "_finalize_tuning_run",
        lambda options, tl, process_count, write_count=None, session=None: final.append((process_count, write_count)))
    options = iotest_mod.RunOptions(file_size=1024, file_count=1, process_count=process_count, directories=[str(work_dir)],
        modes=list(modes), zeros=True, no_report=True, benchmark_time=1)
    iotest_mod.tune_for_targets(options, rec_tl, write_target, read_target)
    (setting,) = final
    return setting, ran


def test_tuning_storage_that_scales_evenly_ends_on_the_count_that_reaches_the_target(iotest_mod, monkeypatch, rec_tl, work_dir):
    # 36 processes move 360: 10.5 of them would move the target, so 11 are needed; 10 miss it
    setting, ran = tune(iotest_mod, monkeypatch, rec_tl, work_dir, lambda w, r: (10 * w, 10 * r), 105, None)
    assert setting == (11, None)
    assert [count for count, _ in ran] == [36, 11]
    assert any(m.startswith("Target throughput reached: process_count=11, ") for m in rec_tl.printed)


def test_tuning_goes_back_up_after_an_attempt_that_missed(iotest_mod, monkeypatch, rec_tl, work_dir):
    # 11 processes come out a little low this time: 12 reach the target
    setting, ran = tune(iotest_mod, monkeypatch, rec_tl, work_dir, lambda w, r: (10 * w - (w == 11) * 6, 0), 105, None)
    assert setting == (12, None)
    assert [count for count, _ in ran] == [36, 11, 12]


def test_tuning_ends_on_the_last_setting_that_reached_the_target_when_nothing_comes_closer(iotest_mod, monkeypatch, rec_tl, work_dir):
    # with few processes no count lands within 10 % of the target: 2 move 200, 1 moves 100
    setting, ran = tune(iotest_mod, monkeypatch, rec_tl, work_dir, lambda w, r: (100 * w, 0), 150, None, process_count=8)
    assert setting == (2, None)
    assert any("accepting as best effort: process_count=2, " in m for m in rec_tl.printed)


def test_tuning_one_process_count_for_two_targets_takes_the_role_that_needs_more(iotest_mod, monkeypatch, rec_tl, work_dir):
    # writes need 20 of the 36 processes, reads 9
    setting, _ = tune(iotest_mod, monkeypatch, rec_tl, work_dir, lambda w, r: (10 * w, 40 * r), 195, 350, modes=("write", "read"))
    assert setting == (20, None)


@pytest.mark.parametrize("write_target,read_target,setting", [(55, None, (36, 6)), (None, 55, (36, 30))])
def test_simultaneous_tuning_with_one_target_gives_its_role_the_workers_it_needs(iotest_mod, monkeypatch, rec_tl, work_dir,
                                                                                write_target, read_target, setting):
    result, ran = tune(iotest_mod, monkeypatch, rec_tl, work_dir, lambda w, r: (10 * w, 10 * r), write_target, read_target,
        modes=("simultaneous",))
    assert result == setting
    assert len(ran) == 2


def test_simultaneous_tuning_with_two_targets_finds_the_workers_each_needs(iotest_mod, monkeypatch, rec_tl, work_dir):
    # 3 writers and 5 readers reach them; the search starts with all 36
    setting, ran = tune(iotest_mod, monkeypatch, rec_tl, work_dir, lambda w, r: (10 * w, 10 * r), 29, 49, modes=("simultaneous",))
    assert setting == (8, 3)
    assert len(ran) <= 3


def test_simultaneous_tuning_moves_workers_to_the_role_that_misses(iotest_mod, monkeypatch, rec_tl, work_dir):
    # reads are three times as fast as writes: the split by the targets' ratio leaves writes short at 8 processes
    setting, _ = tune(iotest_mod, monkeypatch, rec_tl, work_dir, lambda w, r: (10 * w, 30 * r), 55, 59, process_count=8,
        modes=("simultaneous",))
    assert setting == (8, 6)


def test_simultaneous_tuning_shares_out_all_the_workers_there_are(iotest_mod, monkeypatch, rec_tl, work_dir):
    # 2 writers + 3 readers ask for 4 + 3, more than the 5 there are: in that ratio it is 3 + 2, which reach both targets
    moved = {(2, 3): (50, 160), (3, 2): (105, 155)}
    setting, ran = tune(iotest_mod, monkeypatch, rec_tl, work_dir, lambda w, r: moved[w, r], 100, 150, process_count=5,
        modes=("simultaneous",))
    assert ran == [(5, 2), (5, 3)]
    assert setting == (5, 3)


@pytest.mark.parametrize("process_count", [8, 36, 128, 1000])
@pytest.mark.parametrize("filled_by,above,fewest", [(1, 1.12, 1), (1, 3, 1), (10, 1.12, 9), (10, 1.7, 6)])
def test_tuning_storage_that_a_few_workers_fill_ends_on_the_fewest(iotest_mod, monkeypatch, rec_tl, work_dir, process_count,
                                                                   filled_by, above, fewest):
    # more workers than `filled_by` move no more, and all of them together move `above` times the target
    if process_count < filled_by:
        pytest.skip("they do not fill it")
    setting, ran = tune(iotest_mod, monkeypatch, rec_tl, work_dir, lambda w, r: (10 * min(w, filled_by), 0),
        10 * filled_by / above, None, process_count=process_count)
    assert setting == (fewest, None)
    # halving gets from 1000 to 1 in 10 attempts
    assert len(ran) <= 12


def test_simultaneous_tuning_storage_that_two_workers_fill_ends_on_them(iotest_mod, monkeypatch, rec_tl, work_dir):
    # both roles share what it moves, 100, and one worker each gets 50
    setting, ran = tune(iotest_mod, monkeypatch, rec_tl, work_dir, lambda w, r: (100 * w / (w + r), 100 * r / (w + r)), 40, 40,
        modes=("simultaneous",))
    assert setting == (2, 1)
    assert len(ran) <= 6


def test_tuning_ends_on_a_setting_that_reached_the_target_whatever_the_noise(iotest_mod, monkeypatch, work_dir, make_tl):
    # every attempt comes out up to 20 % off
    for seed in range(100):
        noise, moved = random.Random(seed), {}

        def model(w, r):
            moved[w] = 10 * min(w, 12) * noise.uniform(0.8, 1.2)
            return moved[w], 0

        setting, ran = tune(iotest_mod, monkeypatch, make_tl(), work_dir, model, 60, None)
        assert moved[setting[0]] >= 60
        assert len(ran) <= iotest_mod.MAX_TUNING_ATTEMPTS


def test_tuning_at_its_attempt_limit_takes_the_fewest_that_reached_the_target(iotest_mod, monkeypatch, rec_tl, work_dir):
    # 1000 processes reach it; from 500 up every attempt misses it by a hair and asks for one process more
    setting, ran = tune(iotest_mod, monkeypatch, rec_tl, work_dir, lambda w, r: (150 if w == 1000 else 99.99, 0), 100, None,
        process_count=1000)
    assert [count for count, _ in ran] == [1000] + list(range(500, 500 + iotest_mod.MAX_TUNING_ATTEMPTS - 1))
    assert setting == (1000, None)


def test_tuning_gives_up_when_no_attempt_reached_the_target(iotest_mod, monkeypatch, rec_tl, work_dir):
    with pytest.raises(SystemExit) as exit_info:
        tune(iotest_mod, monkeypatch, rec_tl, work_dir, lambda w, r: (10 * w, 0), 400, None)
    assert exit_info.value.code == 1
    # once, at the count asked for: more are never started
    (line,) = [m for m in rec_tl.printed if m.startswith("tpt attempt")]
    assert " pc=36 " in line


@pytest.mark.parametrize("modes,process_count", [(["write", "read", "write"], 1), (["write", "simultaneous"], 2)])
def test_a_write_target_with_two_write_passes_tunes_one_of_them(iotest_mod, work_dir, rec_tl, monkeypatch, modes, process_count):
    # their keys are write_1 and write_2. A simultaneous run tunes its simultaneous pass, a plain one its first
    final = []
    monkeypatch.setattr(iotest_mod, "_finalize_tuning_run", lambda *a, **k: final.append((a[0].modes, a[2])))
    options = iotest_mod.RunOptions(file_size=1024, file_count=1, process_count=process_count, directories=[str(work_dir)],
        modes=modes, zeros=True, no_report=True, benchmark_time=1)
    iotest_mod.tune_for_targets(options, rec_tl, 1, None)
    # the final run has every pass that was asked for
    assert final == [(modes, process_count)]
