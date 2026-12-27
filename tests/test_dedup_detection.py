import os
import sys

import pytest

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="parses Linux /proc/self/mountinfo with POSIX paths")


def mountinfo_line(mount_point, fstype, source):
    # same layout as /proc/self/mountinfo: fields, "-" separator, fstype, source, super options
    return f"36 1 0:50 / {mount_point} rw,relatime shared:1 - {fstype} {source} rw"


ROOT = mountinfo_line("/", "ext4", "/dev/sda1")


@pytest.mark.parametrize("fstype", ["nfs", "nfs4", "cifs", "smb3"])
def test_network_filesystems_warn(iotest_mod, fstype):
    lines = [ROOT, mountinfo_line("/mnt/nas", fstype, "server:/export")]
    warning = iotest_mod.dedup_warning("/mnt/nas/run1", lines)
    assert warning is not None
    assert fstype in warning
    assert "/mnt/nas/run1" in warning


def test_local_filesystem_is_quiet(iotest_mod):
    lines = [ROOT, mountinfo_line("/data", "xfs", "/dev/nvme0n1p1")]
    assert iotest_mod.dedup_warning("/data/run1", lines) is None


def test_longest_mount_point_wins(iotest_mod):
    lines = [ROOT, mountinfo_line("/mnt", "nfs4", "server:/export"),
             mountinfo_line("/mnt/local", "xfs", "/dev/sdb1")]
    assert iotest_mod.dedup_warning("/mnt/local/run1", lines) is None
    assert iotest_mod.dedup_warning("/mnt/other", lines) is not None


def test_mount_point_matches_whole_path_components(iotest_mod):
    # /mnt/nasty is not inside the /mnt/nas mount
    lines = [ROOT, mountinfo_line("/mnt/nas", "nfs4", "server:/export")]
    assert iotest_mod.dedup_warning("/mnt/nasty", lines) is None


def test_escaped_mount_point(iotest_mod):
    # mountinfo writes a space in a mount point as \040
    lines = [ROOT, mountinfo_line("/mnt/my\\040nas", "nfs4", "server:/export")]
    assert iotest_mod.dedup_warning("/mnt/my nas/run1", lines) is not None


@pytest.mark.parametrize("dedup,warns", [("on", True), ("sha256,verify", True), ("off", False), (None, False)])
def test_zfs_warns_only_when_dedup_is_on(iotest_mod, monkeypatch, dedup, warns):
    asked = []

    def fake_zfs_dedup(dataset):
        asked.append(dataset)
        return dedup

    monkeypatch.setattr(iotest_mod, "zfs_dedup_property", fake_zfs_dedup)
    lines = [ROOT, mountinfo_line("/tank/data", "zfs", "tank/data")]
    warning = iotest_mod.dedup_warning("/tank/data/run1", lines)
    assert asked == ["tank/data"]
    assert (warning is not None) == warns


def test_main_warns_and_reports_on_dedup_storage(run_main, work_dir, rec_tl, iotest_mod, monkeypatch):
    lines = [ROOT, mountinfo_line(os.path.realpath(work_dir), "nfs4", "server:/export")]
    monkeypatch.setattr(iotest_mod, "read_mountinfo", lambda: lines)
    run_main(["write"], tl=rec_tl)
    report = "\n".join(rec_tl.printed)
    assert "nfs4" in report[report.index("Report for write mode"):]


def test_main_skips_the_warning_with_unique(run_main, work_dir, rec_tl, iotest_mod, monkeypatch):
    lines = [ROOT, mountinfo_line(os.path.realpath(work_dir), "nfs4", "server:/export")]
    monkeypatch.setattr(iotest_mod, "read_mountinfo", lambda: lines)
    run_main(["write"], tl=rec_tl, unique=True)
    assert not any("deduplicate" in m for m in rec_tl.messages)


def test_modes_that_write_nothing_skip_dedup_detection(run_main, work_dir, rec_tl, iotest_mod, monkeypatch):
    lines = [ROOT, mountinfo_line(os.path.realpath(work_dir), "nfs4", "server:/export")]
    monkeypatch.setattr(iotest_mod, "read_mountinfo", lambda: lines)
    run_main(["index"], tl=rec_tl)
    assert not any("deduplicate" in m for m in rec_tl.messages)


# ---------------------------------------------------------------------------
# files that never reach a disk
# ---------------------------------------------------------------------------

THOSE_OF_MEMORY = "the figures are those of memory. To measure the disks, give a directory on them (-d)."


@pytest.mark.parametrize("fstype,options,reason", [
    ("tmpfs", "rw,size=1048576k", "is on tmpfs, which keeps its files in memory"),
    ("ramfs", "rw", "is on ramfs, which keeps its files in memory"),
    # the root of some containers: podman's option, and the newer kernels' word for it
    ("overlay", "rw,lowerdir=/l,upperdir=/u,workdir=/w,volatile", "is on an overlay mounted volatile, where fsync does nothing"),
    ("overlay", "rw,lowerdir=/l,upperdir=/u,workdir=/w,fsync=volatile", "is on an overlay mounted volatile, where fsync does nothing"),
    ("overlay", "rw,lowerdir=/l,upperdir=/volatile,workdir=/w", None),
    ("ext4", "rw", None)])
def test_a_directory_whose_files_stay_in_memory_is_named(iotest_mod, fstype, options, reason):
    lines = [ROOT, f"37 36 0:51 / /mnt/fast rw,relatime - {fstype} none {options}"]
    warning = iotest_mod.memory_warning("/mnt/fast/run1", lines)
    assert warning == (None if reason is None else f"Warning! /mnt/fast/run1 {reason}: {THOSE_OF_MEMORY}")


@pytest.mark.parametrize("modes,sections", [(["write", "index"], ["write", "index"]), (["meta"], ["meta_create", "meta_unlink"])])
def test_every_section_says_that_its_files_stay_in_memory(run_main, iotest_mod, work_dir, rec_tl, monkeypatch, modes, sections):
    lines = [ROOT, mountinfo_line(os.path.realpath(work_dir), "tmpfs", "none")]
    monkeypatch.setattr(iotest_mod, "read_mountinfo", lambda: lines)
    run_main(modes, tl=rec_tl)
    assert len([m for m in rec_tl.logged if THOSE_OF_MEMORY in m]) == 1
    for key in sections:
        assert THOSE_OF_MEMORY in report_section(rec_tl, key)


def test_the_benchmark_mode_has_no_files_to_warn_about(run_main, iotest_mod, work_dir, rec_tl, monkeypatch):
    lines = [ROOT, mountinfo_line(os.path.realpath(work_dir), "tmpfs", "none")]
    monkeypatch.setattr(iotest_mod, "read_mountinfo", lambda: lines)
    run_main(["benchmark"], tl=rec_tl)
    assert not any(THOSE_OF_MEMORY in m for m in rec_tl.messages)


# ---------------------------------------------------------------------------
# reads that a cache iotest cannot drop can answer
# ---------------------------------------------------------------------------

FROM_MEMORY = "To measure the disks, read more than that memory holds (-ts)."


def on_zfs(iotest_mod, monkeypatch, work_dir):
    lines = [ROOT, mountinfo_line(os.path.realpath(work_dir), "zfs", "tank/data")]
    monkeypatch.setattr(iotest_mod, "read_mountinfo", lambda: lines)
    monkeypatch.setattr(iotest_mod, "zfs_dedup_property", lambda dataset: "off")


def report_section(rec_tl, key):
    report = "\n".join(rec_tl.printed)
    return report.split("Report for %s mode:" % key, 1)[1].split("-" * 80, 1)[0]


@pytest.mark.parametrize("modes,read_key,other_key", [(["write", "read"], "read", "write"), (["simultaneous"], "read", "write"),
                                                      (["comprehensive"], "read", "stat")])
def test_reads_on_zfs_say_that_they_can_come_from_memory(run_main, iotest_mod, work_dir, rec_tl, monkeypatch, modes, read_key, other_key):
    on_zfs(iotest_mod, monkeypatch, work_dir)
    run_main(modes, process_count=2, tl=rec_tl)
    assert len([m for m in rec_tl.logged if FROM_MEMORY in m and "is on ZFS (tank/data)" in m]) == 1
    assert FROM_MEMORY in report_section(rec_tl, read_key)
    assert FROM_MEMORY not in report_section(rec_tl, other_key)


@pytest.mark.patches_workers
def test_random_reads_on_zfs_say_it_too(run_main, iotest_mod, work_dir, rec_tl, monkeypatch):
    on_zfs(iotest_mod, monkeypatch, work_dir)
    flips = iter([1, 0])
    monkeypatch.setattr(iotest_mod.random, "getrandbits", lambda n: next(flips))
    run_main(["random"], file_count=2, tl=rec_tl)
    assert FROM_MEMORY in report_section(rec_tl, "random_read")
    assert FROM_MEMORY not in report_section(rec_tl, "random_write")


@pytest.mark.parametrize("modes", [["write"], ["index", "meta"]])
def test_no_such_note_where_nothing_is_read(run_main, iotest_mod, work_dir, rec_tl, monkeypatch, modes):
    on_zfs(iotest_mod, monkeypatch, work_dir)
    run_main(modes, tl=rec_tl)
    assert not any(FROM_MEMORY in m for m in rec_tl.messages)


@pytest.mark.parametrize("fstype,reason", [("nfs4", "whose server can answer reads from its memory"),
                                           ("cifs", "whose server can answer reads from its memory"),
                                           ("fuse.mergerfs", "whose own program can answer reads from memory"),
                                           ("fuseblk", "whose own program can answer reads from memory"), ("xfs", None)])
def test_reads_that_a_server_or_a_fuse_program_can_answer_from_memory_say_so(iotest_mod, fstype, reason):
    lines = [ROOT, mountinfo_line("/mnt/nas", fstype, "pool")]
    warning = iotest_mod.cache_warning("/mnt/nas/run1", lines)
    assert warning == (None if reason is None else f"Warning! /mnt/nas/run1 is on {fstype} (pool), {reason}. {FROM_MEMORY}")
