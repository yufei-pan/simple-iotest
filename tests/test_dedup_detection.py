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
    assert not any("nfs4" in m for m in rec_tl.messages)


def test_modes_that_write_nothing_skip_dedup_detection(run_main, work_dir, rec_tl, iotest_mod, monkeypatch):
    lines = [ROOT, mountinfo_line(os.path.realpath(work_dir), "nfs4", "server:/export")]
    monkeypatch.setattr(iotest_mod, "read_mountinfo", lambda: lines)
    run_main(["index"], tl=rec_tl)
    assert not any("nfs4" in m for m in rec_tl.messages)


# ---------------------------------------------------------------------------
# reads that a cache iotest cannot drop can answer
# ---------------------------------------------------------------------------

FROM_MEMORY = "To measure the disks, read more than that memory holds (-ts)."


def on_zfs(iotest_mod, monkeypatch, work_dir, drops_cache):
    lines = [ROOT, mountinfo_line(os.path.realpath(work_dir), "zfs", "tank/data")]
    monkeypatch.setattr(iotest_mod, "read_mountinfo", lambda: lines)
    monkeypatch.setattr(iotest_mod, "zfs_dedup_property", lambda dataset: "off")
    # raising=False: these tests also run against older releases, which do not ask
    monkeypatch.setattr(iotest_mod, "zfs_drops_its_cache", lambda: drops_cache, raising=False)


def report_section(rec_tl, key):
    report = "\n".join(rec_tl.printed)
    return report.split("Report for %s mode:" % key, 1)[1].split("-" * 80, 1)[0]


@pytest.mark.parametrize("modes,read_key,other_key", [(["write", "read"], "read", "write"), (["simultaneous"], "read", "write"),
                                                      (["comprehensive"], "read", "stat")])
def test_reads_on_zfs_say_that_they_can_come_from_memory(run_main, iotest_mod, work_dir, rec_tl, monkeypatch, modes, read_key, other_key):
    on_zfs(iotest_mod, monkeypatch, work_dir, drops_cache=False)
    run_main(modes, process_count=2, tl=rec_tl)
    assert len([m for m in rec_tl.logged if FROM_MEMORY in m and "is on ZFS (tank/data)" in m]) == 1
    assert FROM_MEMORY in report_section(rec_tl, read_key)
    assert FROM_MEMORY not in report_section(rec_tl, other_key)


@pytest.mark.patches_workers
def test_random_reads_on_zfs_say_it_too(run_main, iotest_mod, work_dir, rec_tl, monkeypatch):
    on_zfs(iotest_mod, monkeypatch, work_dir, drops_cache=False)
    flips = iter([1, 0])
    monkeypatch.setattr(iotest_mod.random, "getrandbits", lambda n: next(flips))
    run_main(["random"], file_count=2, tl=rec_tl)
    assert FROM_MEMORY in report_section(rec_tl, "random_read")
    assert FROM_MEMORY not in report_section(rec_tl, "random_write")


@pytest.mark.parametrize("modes,drops_cache", [(["write", "read"], True), (["write"], False), (["index", "meta"], False)])
def test_no_such_note_where_the_cache_is_dropped_or_nothing_is_read(run_main, iotest_mod, work_dir, rec_tl, monkeypatch, modes, drops_cache):
    on_zfs(iotest_mod, monkeypatch, work_dir, drops_cache)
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


@pytest.mark.parametrize("version,drops", [("2.4.0-1", True), ("2.4.4-pve1", True), ("3.0.1", True), ("2.10.0", True), ("2.3.9-1", False),
                                           ("2.2.99", False), ("0.8.6-1", False), ("", False), (None, False)])
def test_zfs_drops_its_cache_from_2_4(iotest_mod, monkeypatch, tmp_path, version, drops):
    path = tmp_path / "version"
    if version is not None:
        path.write_text(version + "\n")
    real_open = open
    asked = []
    monkeypatch.setattr(iotest_mod, "open", lambda name, *a, **k: asked.append(name) or real_open(str(path), *a, **k), raising=False)
    assert iotest_mod.zfs_drops_its_cache() is drops
    assert asked == ["/sys/module/zfs/version"]
