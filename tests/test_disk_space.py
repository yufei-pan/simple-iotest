import os
import subprocess
import sys
import tracemalloc
import types
from pathlib import Path

import pytest

MODULE = Path(__file__).resolve().parents[1] / "iotest.py"


def fake_free(iotest_mod, monkeypatch, free):
    monkeypatch.setattr(iotest_mod.shutil, "disk_usage",
        lambda path: types.SimpleNamespace(total=free, used=0, free=free))
    # these tests count in the small files themselves
    monkeypatch.setattr(iotest_mod, "DISK_BLOCK", 1)


def fake_inodes(iotest_mod, monkeypatch, number, left):
    # with room for everything (shutil.disk_usage() reads that here)
    monkeypatch.setattr(iotest_mod.os, "statvfs", lambda path: types.SimpleNamespace(
        f_files=number, f_favail=left, f_frsize=4096, f_blocks=10**9, f_bfree=10**9, f_bavail=10**9))


def temp_files(work_dir):
    return sorted(p.relative_to(work_dir).as_posix() for p in Path(work_dir).rglob("temp_*.bin"))


def test_refuses_before_writing_when_space_is_short(run_main, work_dir, iotest_mod, monkeypatch, rec_tl):
    fake_free(iotest_mod, monkeypatch, 1000)
    with pytest.raises(SystemExit) as ei:
        run_main(["write"], tl=rec_tl)  # needs 1 x 1024 B
    assert ei.value.code == 1
    assert temp_files(work_dir) == []
    assert any(str(work_dir) in m for m in rec_tl.printed)


def test_files_from_a_previous_run_are_reclaimable(run_main, work_dir, iotest_mod, monkeypatch):
    run_main(["write"])
    fake_free(iotest_mod, monkeypatch, 0)
    # rewriting temp_1.bin frees its old 1024 B first, so no new space is needed
    result = run_main(["write"])
    assert len(result["outResults"]["write"]) == 1


@pytest.mark.parametrize(
    "modes,free,refuses",
    [
        # fs=1024 fc=10 pc=1: write keeps 10 files, comprehensive deletes each one after reading it
        (["write"], 2000, True),
        (["comprehensive"], 2000, False),
        (["index"], 0, False),
        # simultaneous pc=2 fc=2: a reader's 2 files, laid out, and a writer's 2 = 4 x 1024 = 4096 B
        (["simultaneous"], 4000, True),
        (["simultaneous"], 4400, False),
    ],
)
def test_space_needed_per_mode(run_main, work_dir, iotest_mod, monkeypatch, modes, free, refuses):
    fake_free(iotest_mod, monkeypatch, free)
    params = {"process_count": 2, "file_count": 2} if modes == ["simultaneous"] else {"file_count": 10}
    if refuses:
        with pytest.raises(SystemExit):
            run_main(modes, **params)
    else:
        run_main(modes, **params)


def test_cleanup_removes_worker_files_and_empty_dirs(run_main, work_dir):
    run_main(["write", "read"], process_count=2, file_count=2, cleanup=True)
    assert list(Path(work_dir).iterdir()) == []


def test_cleanup_keeps_files_it_did_not_create(run_main, work_dir):
    keep = work_dir / "0000" / "notes.txt"
    keep.parent.mkdir()
    keep.write_text("mine")
    run_main(["write"], file_count=2, cleanup=True)
    assert temp_files(work_dir) == []
    assert keep.read_text() == "mine"


def run_cli(*args):
    return subprocess.run([sys.executable, str(MODULE), *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, check=False)


def test_without_cleanup_files_stay_and_a_hint_is_printed(tmp_path):
    work = tmp_path / "w"
    proc = run_cli("-fs", "1k", "-fc", "2", "-pc", "2", "-d", str(work), "-nl", "-nr", "-z", "-bt", "1", "write")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert temp_files(work) == ["0000/temp_1.bin", "0000/temp_2.bin", "0001/temp_1.bin", "0001/temp_2.bin"]
    assert "--cleanup" in proc.stdout


def test_tuning_with_cleanup_prints_no_cleanup_hint(tmp_path):
    # the final tuning run used to suggest -cl although -cl was given
    work = tmp_path / "w"
    proc = run_cli("-fs", "1k", "-fc", "2", "-pc", "1", "-d", str(work), "-nl", "-z", "-bt", "1",
                   "-wtpt", "1k", "-cl", "write")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert temp_files(work) == []
    assert "--cleanup" not in proc.stdout


def test_leftover_hint_counts_only_the_runs_workers(iotest_mod, work_dir, run_files):
    for path in run_files([str(work_dir)], 14, 1):
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"x")
    # a run at 12 used workers 0000..0011; 0012 and 0013 belong to another run
    assert "Left 12 test files" in iotest_mod.leftover_hint([str(work_dir)], 12, 1)


def test_leftover_hint_covers_every_directory(iotest_mod, tmp_path, run_files):
    dirs = [str(tmp_path / "a"), str(tmp_path / "b")]
    for path in run_files(dirs, 4, 2):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x" * 100)
    hint = iotest_mod.leftover_hint(dirs, 4, 2)
    assert hint == "Left 8 test files (%sB) in %s; use -cl/--cleanup to remove them." % (
        iotest_mod.format_bytes(800), ", ".join(dirs))
    # -fc 10 names its files temp_01..temp_10
    assert iotest_mod.leftover_hint(dirs, 4, 10) is None


def test_leftover_hint_does_not_hold_every_path(iotest_mod, work_dir, run_files):
    for path in run_files([str(work_dir)], 4, 500):
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"x")
    tracemalloc.start()
    try:
        hint = iotest_mod.leftover_hint([str(work_dir)], 4, 500)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert hint.startswith("Left 2000 test files")
    # a set of the 2000 paths alone is several hundred KiB
    assert peak < 64 * 1024


def test_cleanup_reaches_tuning_runs(iotest_mod, work_dir, rec_tl, tiny):
    options = iotest_mod.RunOptions(file_size=1024, file_count=2, process_count=1, directories=str(work_dir),
        modes=["write"], quiet=True, zeros=True, no_report=True, benchmark_time=tiny["benchmarkTime"], cleanup=True)
    iotest_mod.tune_for_targets(options, rec_tl, 1, None)
    assert temp_files(work_dir) == []


def test_cli_cleanup_flag(tmp_path):
    work = tmp_path / "w"
    proc = subprocess.run(
        [sys.executable, str(MODULE), "-fs", "1k", "-fc", "2", "-pc", "1", "-d", str(work),
         "-nl", "-nr", "-z", "-bt", "1", "-cl", "write"],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True, check=False)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert list(work.iterdir()) == []


def test_read_counts_the_files_it_must_create(run_main, work_dir, iotest_mod, monkeypatch):
    # the layout pass before a read writes each missing file at full size
    fake_free(iotest_mod, monkeypatch, 1000)
    with pytest.raises(SystemExit):
        run_main(["read"])
    assert temp_files(work_dir) == []


def test_read_of_existing_files_needs_no_space(run_main, work_dir, iotest_mod, monkeypatch):
    run_main(["write"])
    fake_free(iotest_mod, monkeypatch, 0)
    result = run_main(["read"])
    assert len(result["outResults"]["read"]) == 1


def test_simultaneous_tuning_checks_space_before_its_layout(iotest_mod, work_dir, rec_tl, monkeypatch, tiny):
    layouts = []
    monkeypatch.setattr(iotest_mod, "run_layout", lambda *a, **k: layouts.append(a))
    fake_free(iotest_mod, monkeypatch, 1000)
    options = iotest_mod.RunOptions(file_size=1024, file_count=2, process_count=2, directories=str(work_dir),
        modes=["simultaneous"], quiet=True, zeros=True, no_report=True, benchmark_time=tiny["benchmarkTime"])
    with pytest.raises(SystemExit) as ei:
        iotest_mod.tune_for_targets(options, rec_tl, 1, None)
    assert ei.value.code == 1
    assert layouts == []


def test_tuning_cleans_up_only_after_the_last_attempt(run_main, iotest_mod, work_dir, rec_tl, monkeypatch, tiny):
    # deleting files between attempts would make every read attempt lay them out again
    run_main(["write"], process_count=2, file_count=2)
    events = []
    real_attempt, real_cleanup = iotest_mod._run_tuning_main, iotest_mod.cleanup_worker_files
    monkeypatch.setattr(iotest_mod, "_run_tuning_main",
        lambda *a, **k: events.append("attempt") or real_attempt(*a, **k))
    monkeypatch.setattr(iotest_mod, "cleanup_worker_files",
        lambda *a, **k: events.append("cleanup") or real_cleanup(*a, **k))
    # a 1 B/s read target: pc 2 is above it, so pc drops to 1 and the second attempt is accepted
    options = iotest_mod.RunOptions(file_size=1024, file_count=2, process_count=2, directories=str(work_dir),
        modes=["read"], quiet=True, zeros=True, no_report=True, benchmark_time=tiny["benchmarkTime"], cleanup=True)
    iotest_mod.tune_for_targets(options, rec_tl, None, 1)
    assert events.count("attempt") == 2
    last_attempt = max(i for i, e in enumerate(events) if e == "attempt")
    assert "cleanup" not in events[:last_attempt]
    assert temp_files(work_dir) == []


def test_tuning_cleanup_keeps_files_of_other_runs(iotest_mod, work_dir, rec_tl, tiny, run_files):
    # an earlier -pc 14 run left 0000..0013/temp_*.bin; tuning from -pc 12 runs attempts at 12 and 1,
    # so -cl removes the files of workers 0000..0011 but not those of 0012 and 0013
    for path in run_files([str(work_dir)], 14, 2):
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"x" * 1024)
    options = iotest_mod.RunOptions(file_size=1024, file_count=2, process_count=12, directories=str(work_dir),
        modes=["write"], quiet=True, zeros=True, no_report=True, benchmark_time=tiny["benchmarkTime"], cleanup=True)
    iotest_mod.tune_for_targets(options, rec_tl, 1, None)
    assert temp_files(work_dir) == [f"{c:04d}/temp_{i}.bin" for c in (12, 13) for i in (1, 2)]


def mountinfo_line(mount_point, fstype, source):
    return f"36 1 0:50 / {mount_point} rw,relatime shared:1 - {fstype} {source} rw"


ROOT = mountinfo_line("/", "ext4", "/dev/sda1")


@pytest.mark.skipif(sys.platform != "linux", reason="parses Linux /proc/self/mountinfo with POSIX paths")
@pytest.mark.parametrize(
    "a,b,same",
    [
        # btrfs subvolumes get their own st_dev but share the filesystem's free space
        (("/pool/a", "btrfs", "/dev/sdb"), ("/pool/b", "btrfs", "/dev/sdb"), True),
        (("/pool/a", "btrfs", "/dev/sdb"), ("/other", "btrfs", "/dev/sdc"), False),
        # ZFS datasets share their pool's free space
        (("/tank/a", "zfs", "tank/a"), ("/tank/b", "zfs", "tank/b"), True),
        (("/tank/a", "zfs", "tank/a"), ("/vault/b", "zfs", "vault/b"), False),
    ],
)
def test_space_pool(iotest_mod, a, b, same):
    lines = [ROOT, mountinfo_line(*a), mountinfo_line(*b)]
    assert (iotest_mod.space_pool(a[0], lines) == iotest_mod.space_pool(b[0], lines)) == same


@pytest.mark.skipif(sys.platform != "linux", reason="parses Linux /proc/self/mountinfo with POSIX paths")
def test_free_space_is_checked_per_pool(run_main, tmp_path, iotest_mod, monkeypatch):
    # two directories on different btrfs filesystems: each has its own free space
    d1, d2 = tmp_path / "d1", tmp_path / "d2"
    d1.mkdir()
    d2.mkdir()
    lines = [ROOT, mountinfo_line(str(d1), "btrfs", "/dev/sdb"), mountinfo_line(str(d2), "btrfs", "/dev/sdc")]
    monkeypatch.setattr(iotest_mod, "read_mountinfo", lambda: lines)
    fake_free(iotest_mod, monkeypatch, 1500)
    # 2 workers round-robin: 1024 B to each directory, which fits each pool on its own
    result = run_main(["write"], process_count=2, directory=[str(d1), str(d2)])
    assert len(result["outResults"]["write"]) == 2


def test_disk_check_comes_before_the_memory_pause(run_main, iotest_mod, monkeypatch, memory_left):
    # little RAM but plenty of swap: no process cut, but the 90% warning pauses
    sleeps = memory_left(1000, 10**9)
    fake_free(iotest_mod, monkeypatch, 0)
    with pytest.raises(SystemExit):
        run_main(["write"])
    assert iotest_mod.MEMORY_WARNING_PAUSE not in sleeps


@pytest.mark.parametrize("modes", [["write", "comprehensive"], ["simultaneous", "write"]])
def test_a_tunings_runs_rely_on_its_upfront_check(iotest_mod, work_dir, rec_tl, monkeypatch, modes):
    # attempts overwrite the files of earlier attempts, which still hold their space;
    # counting them again as new could stop tuning half way with a false "not enough space"
    real = iotest_mod.check_free_space

    def then_the_disk_is_full(*args):
        enough = real(*args)
        fake_free(iotest_mod, monkeypatch, 0)
        return enough

    monkeypatch.setattr(iotest_mod, "check_free_space", then_the_disk_is_full)
    options = iotest_mod.RunOptions(file_size=1024, file_count=1, process_count=4, directories=str(work_dir), modes=modes,
        zeros=True, no_report=False, benchmark_time=1)
    iotest_mod.tune_for_targets(options, rec_tl, 1, None)
    # several attempts, then the final run with every pass
    assert sum(m.startswith("tpt attempt") for m in rec_tl.printed) >= 2
    assert any("Report for write_2 mode:" in m for m in rec_tl.printed)


@pytest.mark.parametrize("modes,process_count,needs", [
    # 4 writers of a file each, and one file of each comprehensive worker
    (["write", "comprehensive"], 4, 8),
    # all but one can come to write, and all but one to read
    (["simultaneous"], 4, 6),
    (["simultaneous", "write", "comprehensive"], 4, 14)])
def test_a_tuning_asks_for_all_the_room_its_runs_take(iotest_mod, work_dir, rec_tl, monkeypatch, modes, process_count, needs):
    # the laid out files stay beside those of the final run's other passes
    asked = []
    monkeypatch.setattr(iotest_mod, "DISK_BLOCK", 1)
    monkeypatch.setattr(iotest_mod, "check_free_space", lambda needed, *args: asked.append(needed) or False)
    options = iotest_mod.RunOptions(file_size=1024, file_count=1, process_count=process_count, directories=str(work_dir), modes=modes,
        zeros=True, no_report=False, benchmark_time=1)
    with pytest.raises(SystemExit):
        iotest_mod.tune_for_targets(options, rec_tl, 1, None)
    assert asked == [{str(work_dir): needs * 1024}]


@pytest.mark.parametrize("modes,larger", [(["simultaneous", "write"], 2 + 1), (["write"], 1)])
def test_larger_files_of_an_earlier_run_make_no_room(run_main, iotest_mod, work_dir, monkeypatch, modes, larger):
    # worker 0000's file of 10 KiB goes when it is written again at 1 KiB: 0001 may come first, and a simultaneous pass does
    (work_dir / "0000").mkdir()
    (work_dir / "0000" / "temp_1.bin").write_bytes(b"x" * 10240)
    asked = []
    monkeypatch.setattr(iotest_mod, "DISK_BLOCK", 1)
    monkeypatch.setattr(iotest_mod, "check_free_space", lambda needed, *args: asked.append(needed) or False)
    with pytest.raises(SystemExit):
        run_main(modes, process_count=2)
    assert asked == [{str(work_dir): larger * 1024}]


def test_a_small_file_takes_a_whole_block(run_main, iotest_mod, work_dir, monkeypatch):
    # 4 x 10 files of 1 KiB hold 40 KiB and take 160: 3.73.0 began, and filled the disk
    def free(size):
        monkeypatch.setattr(iotest_mod.shutil, "disk_usage", lambda path: types.SimpleNamespace(total=size, used=0, free=size))

    free(100 * 1024)
    with pytest.raises(SystemExit):
        run_main(["write"], process_count=4, file_count=10)
    assert temp_files(work_dir) == []
    free(180 * 1024)
    run_main(["write"], process_count=4, file_count=10)
    # written again they need no more
    free(0)
    assert iotest_mod.total_failed_ops(run_main(["write"], process_count=4, file_count=10)) == 0


@pytest.mark.skipif(not hasattr(os, "statvfs"), reason="Windows has no inodes to count")
@pytest.mark.parametrize("modes,files", [
    # 2 workers with 5 files each, one of which is there
    (["write"], 9), (["read"], 9), (["index"], None), (["comprehensive"], 2), (["meta"], 10), (["write", "meta"], 19),
    # a writer's and a reader's
    (["simultaneous"], 10)])
def test_a_run_that_has_not_enough_inodes_says_so(run_main, iotest_mod, work_dir, rec_tl, monkeypatch, modes, files):
    # not refused: some filesystems make more as they need them
    (work_dir / "0001").mkdir()
    (work_dir / "0001" / "temp_3.bin").write_bytes(b"x" * 1024)
    for left, warned in (((files or 2) - 1, files is not None), (files or 2, False)):
        rec_tl.logged.clear()
        fake_inodes(iotest_mod, monkeypatch, 1000, left)
        monkeypatch.setattr(iotest_mod, "run_passes", lambda *args, **kwargs: None)
        run_main(modes, process_count=2, file_count=5, tl=rec_tl)
        found = [m for m in rec_tl.logged if "inodes" in m]
        assert found == ([f"Warning! This run makes {files} files in {work_dir}, where the filesystem has inodes for {left} more. "
                          "Reduce -fc or -pc."] if warned else [])


@pytest.mark.skipif(not hasattr(os, "statvfs"), reason="Windows has no inodes to count")
def test_a_filesystem_without_a_number_of_inodes_is_not_warned_about(iotest_mod, work_dir, rec_tl, monkeypatch):
    # btrfs
    fake_inodes(iotest_mod, monkeypatch, 0, 0)
    iotest_mod.warn_few_inodes({str(work_dir): 1000}, rec_tl)
    assert rec_tl.messages == []


@pytest.mark.skipif(not hasattr(os, "statvfs"), reason="Windows has no inodes to count")
def test_directories_on_one_filesystem_share_its_inodes(iotest_mod, tmp_path, rec_tl, monkeypatch):
    dirs = [str(tmp_path / "a"), str(tmp_path / "b")]
    for d in dirs:
        os.mkdir(d)
    fake_inodes(iotest_mod, monkeypatch, 1000, 15)
    iotest_mod.warn_few_inodes(dict.fromkeys(dirs, 10), rec_tl)
    assert [f"makes 20 files in {dirs[0]}, {dirs[1]}, where" in m for m in rec_tl.logged] == [True]


@pytest.mark.skipif(sys.platform != "linux", reason="parses Linux /proc/self/mountinfo with POSIX paths")
def test_a_run_names_the_filesystem_of_each_directory(run_main, iotest_mod, tmp_path, rec_tl, monkeypatch):
    # the second is a share's, which is not mounted: 3.73.0 made the directory without a word and measured the root's disk
    lines = [ROOT, mountinfo_line(os.path.realpath(tmp_path / "nas"), "nfs4", "server:/export")]
    monkeypatch.setattr(iotest_mod, "read_mountinfo", lambda: lines)
    there, made = tmp_path / "nas", tmp_path / "share" / "run1"
    there.mkdir()
    run_main(["index"], process_count=2, directory=[str(there), str(made)], tl=rec_tl)
    assert f"{there} is on {there} (nfs4, server:/export)" in rec_tl.printed
    assert f"{made} is on / (ext4, /dev/sda1) and was not there: iotest has made it" in rec_tl.printed


def test_a_directory_that_was_not_there_is_named_everywhere(run_main, iotest_mod, tmp_path, rec_tl, monkeypatch):
    # macOS and Windows have no mountinfo
    monkeypatch.setattr(iotest_mod, "read_mountinfo", lambda: [])
    for _ in range(2):
        run_main(["index"], directory=str(tmp_path / "new"), tl=rec_tl)
    assert [m for m in rec_tl.printed if m.startswith(str(tmp_path))] == [f"{tmp_path / 'new'} was not there: iotest has made it"]


@pytest.mark.skipif(sys.platform != "linux", reason="parses Linux /proc/self/mountinfo with POSIX paths")
def test_rewrites_on_copy_on_write_filesystems_warn_instead_of_refusing(run_main, work_dir, iotest_mod, monkeypatch, rec_tl):
    # on btrfs/ZFS a rewrite frees the old blocks only if no snapshot holds them: a run that
    # fits only under that assumption goes ahead with a warning; one that cannot fit is refused
    run_main(["write"])
    lines = [ROOT, mountinfo_line(os.path.realpath(work_dir), "btrfs", "/dev/sdb")]
    monkeypatch.setattr(iotest_mod, "read_mountinfo", lambda: lines)
    fake_free(iotest_mod, monkeypatch, 0)
    result = run_main(["write"], tl=rec_tl)
    assert len(result["outResults"]["write"]) == 1
    assert any("snapshot" in m for m in rec_tl.messages)
    # reading existing full-size files rewrites nothing, so it needs no space
    assert len(run_main(["read"])["outResults"]["read"]) == 1
    # without files to rewrite there is nothing to reclaim
    for path in Path(work_dir).rglob("temp_*.bin"):
        path.unlink()
    with pytest.raises(SystemExit):
        run_main(["write"])


@pytest.mark.skipif(sys.platform != "linux", reason="parses Linux /proc/self/mountinfo with POSIX paths")
def test_each_directory_is_checked_against_its_own_free_space(run_main, tmp_path, iotest_mod, monkeypatch):
    # same btrfs pool, but d1 is limited (qgroup / ZFS quota): it must not borrow d2's room
    d1, d2 = tmp_path / "d1", tmp_path / "d2"
    d1.mkdir()
    d2.mkdir()
    lines = [ROOT, mountinfo_line(str(d1), "btrfs", "/dev/sdb"), mountinfo_line(str(d2), "btrfs", "/dev/sdb")]
    monkeypatch.setattr(iotest_mod, "read_mountinfo", lambda: lines)
    free = {str(d1): 10, str(d2): 10**9}
    monkeypatch.setattr(iotest_mod.shutil, "disk_usage",
        lambda path: types.SimpleNamespace(total=free[str(path)], used=0, free=free[str(path)]))
    with pytest.raises(SystemExit):
        run_main(["write"], process_count=2, directory=[str(d2), str(d1)])


def test_tuning_cleanup_covers_an_attempt_that_did_not_finish(iotest_mod, work_dir, rec_tl, tiny, monkeypatch):
    # the attempt's workers have written their files when the report step fails (Ctrl+C,
    # ENOSPC writing the report, ...); -cl must still remove them
    def broken_report(*a, **k):
        raise RuntimeError("report failed")
    monkeypatch.setattr(iotest_mod, "calc_iops", broken_report)
    options = iotest_mod.RunOptions(file_size=1024, file_count=2, process_count=2, directories=str(work_dir),
        modes=["write"], quiet=True, zeros=True, no_report=True, benchmark_time=tiny["benchmarkTime"], cleanup=True)
    with pytest.raises(RuntimeError):
        iotest_mod.tune_for_targets(options, rec_tl, 1, None)
    assert temp_files(work_dir) == []


@pytest.mark.skipif(sys.platform != "linux", reason="parses Linux /proc/self/mountinfo with POSIX paths")
def test_tuning_warns_about_snapshots_once_before_it_starts(run_main, iotest_mod, work_dir, rec_tl, monkeypatch, tiny):
    run_main(["write"])
    lines = [ROOT, mountinfo_line(os.path.realpath(work_dir), "btrfs", "/dev/sdb")]
    monkeypatch.setattr(iotest_mod, "read_mountinfo", lambda: lines)
    fake_free(iotest_mod, monkeypatch, 0)
    options = iotest_mod.RunOptions(file_size=1024, file_count=1, process_count=1, directories=str(work_dir),
        modes=["write"], quiet=True, zeros=True, no_report=True, benchmark_time=tiny["benchmarkTime"])
    iotest_mod.tune_for_targets(options, rec_tl, 1, None)
    assert sum("snapshot" in m for m in rec_tl.messages) == 1


@pytest.mark.skipif(sys.platform != "linux", reason="parses Linux /proc/self/mountinfo with POSIX paths")
def test_snapshot_warning_counts_directories_that_share_a_pool(run_main, tmp_path, iotest_mod, monkeypatch, memory_left, rec_tl):
    # each subvolume alone fits with its rewrite headroom (1024 B <= 0.95 x 1500 B),
    # but together they need 2048 B of the same 1500 B
    d1, d2 = tmp_path / "d1", tmp_path / "d2"
    d1.mkdir()
    d2.mkdir()
    run_main(["write"], process_count=2, directory=[str(d1), str(d2)])
    lines = [ROOT, mountinfo_line(str(d1), "btrfs", "/dev/sdb"), mountinfo_line(str(d2), "btrfs", "/dev/sdb")]
    memory_left(10**12)
    monkeypatch.setattr(iotest_mod, "read_mountinfo", lambda: lines)
    fake_free(iotest_mod, monkeypatch, 1500)
    run_main(["write"], process_count=2, directory=[str(d1), str(d2)], tl=rec_tl)
    assert any("snapshot" in m for m in rec_tl.messages)
