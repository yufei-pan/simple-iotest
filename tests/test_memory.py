import math
import multiprocessing
import os
import re
import subprocess
import sys
import tracemalloc
import types

import pytest

MiB = 2**20
GiB = 2**30


def traced_peak(fn, *args, **kwargs):
    tracemalloc.start()
    try:
        fn(*args, **kwargs)
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def generators(iotest_mod):
    yield False
    if iotest_mod.numpy_available:
        yield True


def test_almost_urandom_holds_one_copy(iotest_mod, monkeypatch):
    monkeypatch.setattr(iotest_mod, "GEN_CHUNK", 1 * MiB, raising=False)
    for use_numpy in generators(iotest_mod):
        monkeypatch.setattr(iotest_mod, "numpy_available", use_numpy)
        # a second full-size copy (numpy array + .tobytes(), or int + to_bytes) would be 2x
        assert traced_peak(iotest_mod.almost_urandom, 8 * MiB) < 1.5 * 8 * MiB


def test_almost_urandom_chunks_continue_the_stream(iotest_mod, monkeypatch):
    monkeypatch.setattr(iotest_mod, "GEN_CHUNK", 1024, raising=False)
    for use_numpy in generators(iotest_mod):
        monkeypatch.setattr(iotest_mod, "numpy_available", use_numpy)
        buf = iotest_mod.almost_urandom(4 * 1024 + 100)
        assert isinstance(buf, bytearray)
        assert len(buf) == 4 * 1024 + 100
        chunks = [bytes(buf[o:o + 1024]) for o in range(0, 4 * 1024, 1024)]
        assert len(set(chunks)) == 4


def test_generation_benchmark_holds_one_copy(iotest_mod, monkeypatch):
    monkeypatch.setattr(iotest_mod, "GEN_CHUNK", 1 * MiB, raising=False)
    # 3 generations; keeping the previous buffer alive while making the next is 2-3x
    speeds = []
    peak = traced_peak(lambda: speeds.append(iotest_mod.benchmarkGenSpeed(8 * MiB, 3, False, 60)))
    assert speeds[0] > 0
    assert peak < 1.5 * 8 * MiB


def test_read_file_reads_into_the_given_buffer(iotest_mod, tmp_path):
    content = os.urandom(2500)
    target = tmp_path / "f.bin"
    target.write_bytes(content)
    buffer = bytearray(2500)
    op = iotest_mod.op_time(iotest_mod.read_file(str(target), 2500, quiet=True, buffer=buffer))
    assert not isinstance(op, str), op
    assert bytes(buffer) == content


def spy_read_buffers(iotest_mod, monkeypatch):
    seen = []
    real = iotest_mod.read_file

    def spy(*args, **kwargs):
        seen.append(kwargs.get("buffer"))
        return real(*args, **kwargs)

    monkeypatch.setattr(iotest_mod, "read_file", spy)
    return seen


@pytest.mark.parametrize("mode", ["read", "comprehensive"])
def test_worker_reuses_one_read_buffer(iotest_mod, work_dir, monkeypatch, mode):
    seen = spy_read_buffers(iotest_mod, monkeypatch)
    iotest_mod.worker(3, 4096, str(work_dir), mode, "0", True, True, 0)
    assert len(seen) == 3
    assert seen[0] is not None
    assert all(b is seen[0] for b in seen)


def test_simultaneous_reader_reuses_one_read_buffer(iotest_mod, work_dir, monkeypatch):
    seen = spy_read_buffers(iotest_mod, monkeypatch)
    iotest_mod.worker(3, 4096, str(work_dir), "read", "0", True, True, 0, simultaneous_run_id="t")
    assert len(seen) == 3
    assert seen[0] is not None
    assert all(b is seen[0] for b in seen)


@pytest.mark.parametrize(
    "modes,contents,reads",
    [
        (["write"], 1, 0),
        # index and meta move no data
        (["index"], 0, 0),
        (["meta"], 0, 0),
        (["index", "meta"], 0, 0),
        (["index", "write"], 1, 0),
        # the generation benchmark's processes each hold file content
        (["benchmark"], 1, 0),
        # read workers hold only their read buffer; the workers of a layout pass before them hold file content
        (["read"], 0, 1),
        (["read", "layout"], 1, 0),
        # the write pass holds more: file content is never smaller than a read buffer
        (["write", "read"], 1, 0),
        # a writer or a reader, counted as a writer
        (["simultaneous"], 1, 0),
        # these workers write and read, so they hold file content and a read buffer
        (["comprehensive"], 1, 1),
        (["random"], 1, 1),
    ],
)
def test_buffer_memory_per_mode(iotest_mod, modes, contents, reads):
    # the most any one pass holds: file content (the whole file, or with -bs the chunk pool) and read buffers
    # (the whole file, or one block) count at their own sizes
    assert iotest_mod.buffer_memory(modes, 1000, 1) == contents * 1000 + reads
    assert iotest_mod.buffer_memory(modes, 1, 1) == contents + reads


@pytest.mark.parametrize("missing,block_size,expected_pc", [
    (0, None, 4), (4, None, 4), (0, 512, 4), (4, 512, 4),
    # the layout pass has one worker, which holds no more than the readers after it
    (1, 512, 4)])
def test_memory_guard_counts_read_buffers_and_the_layout_before_them(run_main, iotest_mod, work_dir, memory_left, bare_workers, missing,
                                                                     block_size, expected_pc):
    # just enough for 4 read workers, which hold only a read buffer. A layout pass runs before them, not in them: its
    # workers hold a file each, more than the readers do when those go block by block: then they start in turns
    available = int(4 * iotest_mod.memory_per_process(["read"], 1024, 1, read_size=block_size)) + 1
    run_main(["write"], process_count=4)
    for counter in range(missing):
        (work_dir / f"{counter:04d}" / "temp_1.bin").unlink()
    memory_left(available)
    result = run_main(["read"], process_count=4, block_size=block_size)
    assert result["process_count"] == expected_pc


@pytest.mark.parametrize("limited,into", [(False, "all the memory of this machine"), (True, "what that limit leaves")])
@pytest.mark.parametrize("modes,block_size,fewest,advice", [
    (["write"], None, "1 process", "Reduce -fs or -fc, or give -bs (such as -bs 1m)"), (["simultaneous"], None, "2 processes", "Reduce -fs or -fc"),
    (["write"], 199 * MiB, "1 process", "Reduce -bs or -fc.")])
def test_a_run_that_cannot_fit_is_refused(run_main, iotest_mod, work_dir, monkeypatch, memory_left, rec_tl, modes, block_size, fewest, advice,
                                          limited, into):
    # 3.73.0 warned, waited 15 s and went on: a process of 200 GiB takes a machine down as well as 36 of 3 GiB
    monkeypatch.setattr(iotest_mod, "whole_memory", lambda: GiB if limited else 100 * MiB)
    sleeps = memory_left(100 * MiB, 100 * MiB, limited)
    with pytest.raises(SystemExit) as exit_info:
        run_main(modes, process_count=4, file_size=200 * MiB, block_size=block_size, tl=rec_tl)
    assert exit_info.value.code == 1
    assert any(m.startswith(f"Not even {fewest} would fit into {into}. Nothing was written. {advice}") for m in rec_tl.printed)
    assert list(work_dir.iterdir()) == [] and sleeps == []


@pytest.mark.parametrize("swap", [0, 32 * MiB])
def test_a_run_that_the_machine_has_the_memory_for_is_warned_not_refused(run_main, iotest_mod, monkeypatch, memory_left, rec_tl, swap):
    # what is in use now may make room: a Mac swaps
    monkeypatch.setattr(iotest_mod, "whole_memory", lambda: GiB)
    sleeps = memory_left(1 * MiB, swap)
    result = run_main(["write"], process_count=4, file_size=8 * MiB, tl=rec_tl)
    assert result["process_count"] == 1
    assert not any("Not even" in m for m in rec_tl.printed)
    assert sleeps[0] == 15


# as macOS's vm_stat prints it (the figures are made up): what is free, holds files or was let go of counts
VM_STAT = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages free:                                5041.
Pages active:                            119474.
Pages inactive:                          118081.
Pages speculative:                         1220.
Pages throttled:                              0.
Pages wired down:                        104367.
Pages purgeable:                           1541.
"Translation faults":                1131442372.
Pages copy-on-write:                   62146098.
Pages zero filled:                    621498323.
Pages reactivated:                     33716497.
Pages purged:                          15262317.
File-backed pages:                        81543.
Anonymous pages:                         157232.
Pages stored in compressor:              380121.
Pages occupied by compressor:            152683.
Decompressions:                        51205312.
Compressions:                          62218212.
Pageins:                               19874123.
Pageouts:                                225341.
Swapins:                                2154321.
Swapouts:                               2671234.
"""


def test_a_mac_has_its_free_pages_and_its_file_cache_and_no_swap(iotest_mod, monkeypatch):
    def run(command, **kwargs):
        assert command == ["vm_stat"]
        return types.SimpleNamespace(stdout=VM_STAT)

    monkeypatch.setattr(iotest_mod.sys, "platform", "darwin")
    monkeypatch.setattr(iotest_mod.subprocess, "run", run)
    assert iotest_mod.read_meminfo() == ((5041 + 1541 + 81543) * 16384, 0)


@pytest.mark.parametrize("answer", [FileNotFoundError(2, "vm_stat"), subprocess.TimeoutExpired("vm_stat", 5), "nothing it knows"])
def test_a_mac_that_does_not_say_what_it_has_has_no_limit(iotest_mod, monkeypatch, answer):
    def run(command, **kwargs):
        if isinstance(answer, str):
            return types.SimpleNamespace(stdout=answer)
        raise answer

    monkeypatch.setattr(iotest_mod.sys, "platform", "darwin")
    monkeypatch.setattr(iotest_mod.subprocess, "run", run)
    assert iotest_mod.read_meminfo() == (math.inf, 0)


@pytest.mark.skipif(sys.platform != "darwin", reason="the Mac's own vm_stat")
def test_this_mac_says_what_it_has(iotest_mod):
    memory, swap = iotest_mod.read_meminfo()
    whole = int(subprocess.run(["sysctl", "-n", "hw.memsize"], stdout=subprocess.PIPE, universal_newlines=True, check=True).stdout)
    assert 0 < memory < whole and swap == 0
    assert iotest_mod.whole_memory() == whole


@pytest.mark.skipif(sys.platform != "linux", reason="Linux's /proc/meminfo")
def test_this_linux_says_what_it_has(iotest_mod):
    memory, swap = iotest_mod.read_meminfo()
    assert 0 < memory < iotest_mod.whole_memory() < math.inf and swap >= 0


# as ZFS shows it
ARCSTATS = """24 1 0x01 148 40256 10304121892 279913600155055
name                            type data
hits                            4    0
c                               4    900000
c_min                           4    {smallest}
size                            4    {size}
"""


@pytest.mark.skipif(sys.platform == "win32", reason="opens a file in the place of Linux's")
@pytest.mark.parametrize("arcstats,zfs,lxc,first_user", [
    (None, 0, False, 0), (ARCSTATS.format(size=800000, smallest=300000), 500000, False, 0),
    (ARCSTATS.format(size=7680, smallest=300000), 0, False, 0), ("something else\n", 0, False, 0),
    (ARCSTATS.format(size=800000, smallest=300000), 0, True, 0), (ARCSTATS.format(size=800000, smallest=300000), 0, False, 100000)],
    ids=["no ZFS", "a full cache", "an empty one", "not what it knows", "an LXC container, which sees the cache of the whole host",
         "Docker inside an LXC container, whose limit nothing shows"])
def test_what_linux_has_left(iotest_mod, monkeypatch, tmp_path, arcstats, zfs, lxc, first_user):
    # neither what is free without the caches, nor the swap that is there in all; and what ZFS can give back of its cache, which
    # Linux counts as used
    meminfo, arc, users = tmp_path / "meminfo", tmp_path / "arcstats", tmp_path / "uid_map"
    users.write_text("%10d %10d %10d\n" % (0, first_user, 65536 if first_user else 4294967295))
    meminfo.write_text("MemTotal: 900 kB\nMemFree: 100 kB\nMemAvailable: 500 kB\nSwapTotal: 800 kB\nSwapFree: 700 kB\nHugePages_Total: 0\n")
    if arcstats is not None:
        arc.write_text(arcstats)
    fakes = {"/proc/meminfo": str(meminfo), "/proc/spl/kstat/zfs/arcstats": str(arc), "/proc/self/uid_map": str(users)}
    # lxcfs is mounted on it there
    monkeypatch.setattr(iotest_mod.os.path, "ismount", lambda path: lxc and path == "/proc/meminfo")
    monkeypatch.setattr(iotest_mod.sys, "platform", "linux")
    monkeypatch.setattr(iotest_mod, "open", lambda path: open(fakes.get(path, path)), raising=False)
    assert iotest_mod.read_meminfo() == (500 * 1024 + zfs, 700 * 1024)


def test_a_worker_counts_beside_its_test_data(iotest_mod):
    own = 24 if multiprocessing.get_start_method() == "spawn" else 8
    assert iotest_mod.memory_per_process(["index"], 2**30, 0) == own * MiB
    assert iotest_mod.memory_per_process(["write"], 10 * MiB, 0) == pytest.approx((own + 12) * MiB)


V2_MOUNT = "35 24 0:30 / {point} rw,nosuid shared:9 - cgroup2 cgroup2 rw,nsdelegate"
V1_MOUNTS = ["30 24 0:26 {root} {point}/cpu,cpuacct rw,nosuid shared:10 - cgroup cgroup rw,cpuacct,cpu",
             "31 24 0:27 {root} {point}/memory rw,nosuid shared:11 - cgroup cgroup rw,memory"]
V1_NO_LIMIT = 9223372036854771712


@pytest.fixture
def control_groups(iotest_mod, monkeypatch, tmp_path):
    """Makes this process's control groups: lines of its /proc/self/cgroup, mountinfo lines (their {point} is the folder below
    which the groups are) and {folder: {file: content}}; the host has 64 GiB of memory and 16 GiB of swap left. Returns the
    answer of available_memory()."""
    def _groups(cgroup_lines, mount_lines, groups, root="/", lxc=False):
        for folder, files in groups.items():
            (tmp_path / folder).mkdir(parents=True, exist_ok=True)
            for name, content in files.items():
                (tmp_path / folder / name).write_text(f"{content}\n")
        own = tmp_path / "self_cgroup"
        own.write_text("".join(line + "\n" for line in cgroup_lines))
        real_open = open
        monkeypatch.setattr(iotest_mod, "open", lambda path, *a, **k: real_open(own if path == "/proc/self/cgroup" else path, *a, **k),
                            raising=False)
        monkeypatch.setattr(iotest_mod, "read_meminfo", lambda: (64 * GiB, 16 * GiB))
        monkeypatch.setattr(iotest_mod, "in_lxc", lambda: lxc, raising=False)
        return iotest_mod.available_memory([line.format(point=tmp_path, root=root) for line in mount_lines])

    return _groups


def v2(maximum, current, swap_max="max", swap_current=0, cache=0, high="max"):
    return {"memory.max": maximum, "memory.current": current, "memory.high": high, "memory.swap.max": swap_max,
            "memory.swap.current": swap_current, "memory.stat": f"anon 5\ninactive_file {cache}\nactive_file {cache}\nslab_reclaimable {cache}"}


def v1(limit, usage, memsw_limit=V1_NO_LIMIT, memsw_usage=0, cache=0):
    # its own figures beside those with the groups below it
    return {"memory.limit_in_bytes": limit, "memory.usage_in_bytes": usage, "memory.memsw.limit_in_bytes": memsw_limit,
            "memory.memsw.usage_in_bytes": memsw_usage,
            "memory.stat": f"inactive_file 1\nactive_file 1\ntotal_inactive_file {cache}\ntotal_active_file {cache}"}


posix_paths = pytest.mark.skipif(sys.platform == "win32", reason="control groups are Linux's")


@posix_paths
def test_what_an_lxc_container_has_left_is_what_its_limit_leaves(control_groups):
    # Proxmox sets it on a group above those that the container sees
    assert control_groups(["0::/"], [V2_MOUNT], {"": v2("max", GiB)}, lxc=True) == (64 * GiB, 16 * GiB, True)


@posix_paths
@pytest.mark.parametrize("groups,expected", [
    # no limit anywhere, as on a host without a batch system
    ({"a": v2("max", GiB), "a/b": v2("max", GiB)}, (64 * GiB, 16 * GiB, False)),
    # the process's own group: what it has left, its caches of files and of their inodes included, and what it may swap
    ({"a": v2("max", GiB), "a/b": v2(4 * GiB, 2 * GiB, 1 * GiB, 0, cache=GiB // 4)}, (2.75 * GiB, 1 * GiB, True)),
    # a group above it, whose use counts what the other groups in it take
    ({"a": v2(8 * GiB, 7 * GiB, 0), "a/b": v2(4 * GiB, 0)}, (1 * GiB, 0, True)),
    # above memory.high a process is slowed down until it stands still
    ({"a": v2("max", GiB, high=3 * GiB), "a/b": v2("max", 0)}, (2 * GiB, 16 * GiB, True)),
    # more in use than the limit that somebody has just lowered
    ({"a": v2("max", GiB), "a/b": v2(GiB, 2 * GiB)}, (0, 16 * GiB, True)),
    # a limit beyond what the host has left
    ({"a": v2("max", GiB), "a/b": v2(100 * GiB, 0)}, (64 * GiB, 16 * GiB, False)),
])
def test_the_limit_of_a_cgroup_v2_counts(control_groups, groups, expected):
    assert control_groups(["0::/a/b"], [V2_MOUNT], groups) == expected


@posix_paths
@pytest.mark.parametrize("groups,expected", [
    ({"memory/job": v1(V1_NO_LIMIT, 0)}, (64 * GiB, 16 * GiB, False)),
    # memory and swap together have a limit of their own: here no swap at all, then half a GiB
    ({"memory/job": v1(4 * GiB, 1 * GiB, 4 * GiB, 1 * GiB, cache=GiB // 4)}, (3.5 * GiB, 0, True)),
    ({"memory/job": v1(4 * GiB, 1 * GiB, 5 * GiB, 1.5 * GiB)}, (3 * GiB, 0.5 * GiB, True)),
    # the job above its step
    ({"memory/job": v1(2 * GiB, 0), "memory/job/step": v1(V1_NO_LIMIT, 0)}, (2 * GiB, 16 * GiB, True)),
])
def test_the_limit_of_a_cgroup_v1_counts(control_groups, groups, expected):
    # CentOS 7, with Slurm's groups for example
    own = "/job/step" if "memory/job/step" in groups else "/job"
    lines = ["9:cpuacct,cpu:/other", f"4:memory:{own}", "1:name=systemd:/user.slice"]
    groups = {folder: {name: int(content) if isinstance(content, float) else content for name, content in files.items()}
              for folder, files in groups.items()}
    assert control_groups(lines, V1_MOUNTS, groups) == expected


@posix_paths
def test_a_cgroup_v1_without_swap_accounting_leaves_the_hosts_swap(control_groups):
    files = v1(4 * GiB, 1 * GiB)
    del files["memory.memsw.limit_in_bytes"], files["memory.memsw.usage_in_bytes"]
    assert control_groups(["4:memory:/job"], V1_MOUNTS, {"memory/job": files}) == (3 * GiB, 16 * GiB, True)


@posix_paths
@pytest.mark.parametrize("line,mount,root", [
    # Docker on CentOS 7: the container sees its own group mounted, and its path on the host
    ("4:memory:/docker/0123", V1_MOUNTS[1], "/docker/0123"),
    # a mount of some other group: the top of what can be seen
    ("4:memory:/docker/0123", V1_MOUNTS[1], "/docker/4567"),
    # cgroup v2 in a namespace of its own
    ("0::/", V2_MOUNT.replace("{point}", "{point}/memory"), "/"),
])
def test_a_container_that_sees_only_its_own_group(control_groups, line, mount, root):
    files = v1(4 * GiB, 1 * GiB) if "memory:" in line else v2(4 * GiB, 1 * GiB)
    assert control_groups([line], [mount], {"memory": files}, root=root) == (3 * GiB, 16 * GiB, True)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux's control groups")
def test_this_hosts_control_groups_are_read(iotest_mod):
    memory, swap, limited = iotest_mod.available_memory(iotest_mod.read_mountinfo())
    assert 0 < memory <= iotest_mod.read_meminfo()[0] * 1.5
    assert swap >= 0


def test_a_run_says_that_the_limit_is_a_containers(run_main, iotest_mod, memory_left, rec_tl):
    memory_left(2.5 * iotest_mod.memory_per_process(["write"], 1024, 1), limited=True)
    assert run_main(["write"], process_count=4, tl=rec_tl)["process_count"] == 2
    assert any(m.startswith("Physical available memory: ") and m.endswith("B (what the memory limit of this container or batch job leaves)")
               for m in rec_tl.printed)


@pytest.mark.skipif(sys.platform != "linux", reason="parses Linux /proc/self/mountinfo with POSIX paths")
@pytest.mark.parametrize("fstype,process_count", [("tmpfs", 2), ("ramfs", 2), ("ext4", 4)])
def test_test_files_that_are_in_memory_count(run_main, iotest_mod, work_dir, monkeypatch, memory_left, bare_workers, fstype, process_count):
    # 4 workers hold a file of 1 MiB each, and leave 4 of them: with room for 14 MiB 2 workers fit where the files are in memory
    lines = ["36 1 0:50 / / rw - ext4 /dev/sda1 rw", f"37 36 0:51 / {os.path.realpath(work_dir)} rw - {fstype} none rw"]
    monkeypatch.setattr(iotest_mod, "read_mountinfo", lambda: lines)
    memory_left(14 * MiB)
    result = run_main(["write"], process_count=4, file_count=4, file_size=MiB)
    assert result["process_count"] == process_count


@pytest.mark.parametrize("limited", [False, True])
def test_test_files_that_cannot_stay_in_memory_are_refused(run_main, iotest_mod, work_dir, monkeypatch, memory_left, bare_workers, rec_tl, limited):
    # one worker's 30 files of 1 MiB beside the one that it holds: more than the 14 MiB that are left, on a machine that has 1 GiB.
    # The files are no process's: the OOM killer would end others for them
    lines = ["36 1 0:50 / / rw - ext4 /dev/sda1 rw", f"37 36 0:51 / {os.path.realpath(work_dir)} rw - tmpfs none rw"]
    monkeypatch.setattr(iotest_mod, "read_mountinfo", lambda: lines)
    monkeypatch.setattr(iotest_mod, "whole_memory", lambda: 1024 * MiB)
    memory_left(14 * MiB, limited=limited)
    with pytest.raises(SystemExit) as stop:
        run_main(["write"], process_count=4, file_count=30, file_size=MiB, tl=rec_tl)
    assert stop.value.code == 1
    assert any("whose test files stay in memory" in m and "Reduce -fs or -fc." in m for m in rec_tl.printed)
    assert not list(work_dir.rglob("temp_*"))


@pytest.mark.parametrize("method,most", [("fork", 8), ("forkserver", 40), ("spawn", 12)])
def test_a_run_counts_what_it_takes_once(iotest_mod, monkeypatch, method, most):
    # with Python 3.14's fork server a container of 200 MB lost processes, the main one too, to -fs 5m: nobody counted the server
    monkeypatch.setattr(iotest_mod.multiprocessing, "get_start_method", lambda: method)
    assert iotest_mod.shared_memory() == most * MiB


def test_what_a_run_takes_once_leaves_less_for_its_workers(run_main, iotest_mod, monkeypatch, memory_left, bare_workers):
    memory_left(40 * MiB + 2.5 * iotest_mod.memory_per_process(["write"], 1024, 1))
    monkeypatch.setattr(iotest_mod, "shared_memory", lambda: 40 * MiB, raising=False)
    assert run_main(["write"], process_count=6)["process_count"] == 2
    # an estimate on the safe side is no reason to refuse a run
    memory_left(20 * MiB, limited=True)
    assert run_main(["write"], process_count=6)["process_count"] == 1


@pytest.mark.parametrize("content,kills", [("0x0007\n", True), ("0x0001\n", True), ("0x0006\n", False), ("0x0000\n", False), (None, False)])
def test_whether_a_limit_kills_who_writes(iotest_mod, monkeypatch, tmp_path, content, kills):
    # the first bit is the kernel's main switch; no such file before Linux 6.1, or built without it
    switch = tmp_path / "enabled"
    if content is not None:
        switch.write_text(content)
    monkeypatch.setattr(iotest_mod, "open", lambda path: open(str(switch) if path == "/sys/kernel/mm/lru_gen/enabled" else path), raising=False)
    assert iotest_mod.limit_kills_writers() is kills


@pytest.mark.parametrize("modes,limited,kills_writers,process_count", [
    # each holds a file, and as much of it waits for the disk
    (["write"], True, True, 5),
    # Linux waits for the disk; or no limit but the machine's
    (["write"], True, False, 8), (["write"], False, True, 8),
    # two files and one that waits, in the place of the margin of a fifth
    (["random"], True, True, 3), (["random"], True, False, 4),
    # half of them write
    (["simultaneous"], True, True, 6),
    # a layout pass comes before it, and the last three have their files
    (["read"], True, True, 8), (["read", "write"], True, True, 5),
    # nothing is written
    (["index"], True, True, 8), (["benchmark"], True, True, 8),
])
def test_files_that_wait_for_the_disk_count_against_a_limit(run_main, iotest_mod, work_dir, memory_left, bare_workers, modes, limited,
                                                            kills_writers, process_count):
    # 3.75.0 lost a process in one of three runs that just fit into a container of 400 MB
    if "read" in modes:
        run_main(["write"], process_count=8, file_size=MiB)
        for counter in range(2):
            (work_dir / f"{counter:04d}" / "temp_1.bin").unlink()
    memory_left(10.1 * MiB, limited=limited, kills_writers=kills_writers)
    result = run_main(modes, process_count=8, file_size=MiB)
    assert result["process_count"] == process_count


def test_no_more_of_the_files_waits_than_linux_lets(run_main, iotest_mod, monkeypatch, memory_left, bare_workers, rec_tl):
    # 8 files of 1 MiB with 4 KiB blocks: 2 MiB of them, beside 8 pools of 68 KiB
    monkeypatch.setattr(iotest_mod, "CHUNK_POOL_SIZE", 64 * 1024)
    monkeypatch.setattr(iotest_mod, "MOST_UNWRITTEN", 2 * MiB, raising=False)
    memory_left(2.7 * MiB, limited=True, kills_writers=True)
    assert run_main(["write"], process_count=8, file_size=MiB, block_size=4096, tl=rec_tl)["process_count"] == 8
    assert not any("files to write" in m for m in rec_tl.printed)


def test_no_more_than_a_gigabyte_and_a_half_of_the_files_counts(iotest_mod, work_dir, monkeypatch, memory_left, bare_workers, rec_tl):
    # nothing was killed from 1.5 GB of files on: with 2 GiB counted, one of these eight processes was started
    memory_left(1800 * MiB, limited=True, kills_writers=True)
    # 8 GiB of files that are never written
    monkeypatch.setattr(iotest_mod, "check_free_space", lambda *args: True)
    options = iotest_mod.RunOptions(file_size=GiB, file_count=1, process_count=8, directories=str(work_dir), modes=["write"], block_size=MiB,
        zeros=True)
    assert iotest_mod.check_run(options, rec_tl, iotest_mod.scan_run_files(options))[0] == 8


@pytest.mark.parametrize("verify", [False, True])
def test_a_file_that_does_not_fit_into_the_limit_is_said_and_lowers_nothing(run_main, iotest_mod, monkeypatch, memory_left, bare_workers, rec_tl,
                                                                            verify):
    # a container of 200 MB lost its only writer of a file of 300 MB in 9 of 10 runs, and one of four in 6 of 10
    monkeypatch.setattr(iotest_mod, "CHUNK_POOL_SIZE", 64 * 1024)
    memory_left(0.9 * MiB, limited=True, kills_writers=True)
    assert run_main(["write"], process_count=8, file_size=MiB, block_size=4096, verify=verify, tl=rec_tl)["process_count"] == 8
    assert [m[:22] for m in rec_tl.printed if "this Linux may kill" in m] == ["The files to write do "]


@pytest.mark.parametrize("files_there", [0, 8])
@pytest.mark.parametrize("kills_writers", [True, False])
def test_a_lowered_count_says_that_the_files_count(run_main, memory_left, bare_workers, rec_tl, kills_writers, files_there):
    if files_there:
        run_main(["write"], process_count=files_there, file_size=MiB)
    memory_left(5 * MiB, limited=True, kills_writers=kills_writers)
    run_main(["write"], process_count=8, file_size=MiB, tl=rec_tl)
    total = next(m for m in rec_tl.printed if m.startswith("Estimated total memory usage: "))
    assert total.endswith(" (the files being written count under this limit)") is kills_writers


@pytest.mark.parametrize("verify", [False, True])
def test_a_lowered_count_of_a_read_says_nothing_of_files_being_written(run_main, memory_left, bare_workers, rec_tl, verify):
    # all are there; a verified read writes none that is not
    run_main(["write"], process_count=2 if verify else 8, file_size=MiB, verify=verify)
    memory_left(5 * MiB, limited=True, kills_writers=True)
    run_main(["read"], process_count=8, file_size=MiB, verify=verify, tl=rec_tl)
    total = next(m for m in rec_tl.printed if m.startswith("Estimated total memory usage: "))
    assert total.endswith("B")


def test_a_verified_read_of_files_that_are_gone_says_nothing_of_files_to_write(run_main, iotest_mod, monkeypatch, memory_left, bare_workers, rec_tl):
    monkeypatch.setattr(iotest_mod, "CHUNK_POOL_SIZE", 64 * 1024)
    memory_left(0.9 * MiB, limited=True, kills_writers=True)
    run_main(["read"], file_size=MiB, block_size=4096, verify=True, tl=rec_tl)
    assert not any("files to write" in m for m in rec_tl.printed)


def test_a_run_that_does_not_fit_without_its_files_says_nothing_about_them(run_main, iotest_mod, monkeypatch, memory_left, bare_workers, rec_tl):
    # a file of 1 MiB under a limit of 64 MB on Python 3.14: what a run takes once is more than it leaves, not the file
    memory_left(30 * MiB, limited=True, kills_writers=True)
    monkeypatch.setattr(iotest_mod, "shared_memory", lambda: 40 * MiB, raising=False)
    assert run_main(["write"], file_size=MiB, tl=rec_tl)["process_count"] == 1
    assert any(m.startswith("Estimated total memory usage is more than") for m in rec_tl.printed)
    assert not any("files to write" in m for m in rec_tl.printed)


@pytest.mark.skipif(sys.platform != "linux", reason="parses Linux /proc/self/mountinfo with POSIX paths")
@pytest.mark.parametrize("fstype,process_count", [("zfs", 8), ("tmpfs", 4), ("ext4", 5)])
def test_only_files_in_the_page_cache_wait_there(run_main, iotest_mod, work_dir, monkeypatch, memory_left, bare_workers, fstype, process_count):
    # ZFS keeps what it writes in a cache that no control group counts; what is on a tmpfs stays there, and counts as before
    lines = ["36 1 0:50 / / rw - ext4 /dev/sda1 rw", f"37 36 0:51 / {os.path.realpath(work_dir)} rw - {fstype} none rw"]
    memory_left(10.1 * MiB, limited=True, kills_writers=True)
    monkeypatch.setattr(iotest_mod, "read_mountinfo", lambda: lines)
    assert run_main(["write"], process_count=8, file_size=MiB)["process_count"] == process_count


@pytest.mark.parametrize("use_numpy", [False, True])
def test_generating_data_takes_little_beside_the_buffer(iotest_mod, monkeypatch, use_numpy):
    # 3.73.0 took 49 MiB a worker beside its 30 MiB file, which no estimate counted
    if use_numpy and not iotest_mod.numpy_available:
        pytest.skip("needs numpy")
    monkeypatch.setattr(iotest_mod, "numpy_available", use_numpy)
    assert traced_peak(iotest_mod.almost_urandom, 32 * MiB) < 36 * MiB


def test_memory_cut_keeps_at_least_one_simultaneous_reader(run_main, iotest_mod, memory_left):
    # memory for 2.5 simultaneous workers: 2 processes fit, fewer than the 3 writers asked for;
    # the split must shrink to 1 + 1, not fail with 0 readers
    available = int(2.5 * iotest_mod.memory_per_process(["simultaneous"], 1024, 1))
    memory_left(available)
    result = run_main(["simultaneous"], process_count=4, simultaneous_write_count=3)
    assert result["process_count"] == 2
    assert result["mode_process_counts"] == {"write": 1, "read": 1}


def test_memory_warning_waits_as_long_as_it_says(run_main, iotest_mod, memory_left, rec_tl):
    # little RAM but plenty of swap: no process cut, but the 90% warning pauses before the run
    sleeps = memory_left(1000, 10**9)
    run_main(["write"], tl=rec_tl)
    (line,) = [m for m in rec_tl.logged if "continue anyway in" in m]
    said = int(re.search(r"continue anyway in (\d+) seconds", line).group(1))
    # the parent's first sleep is the pause (forked workers' barrier sleeps land in their own copy of the list)
    assert sleeps[0] == said == 15


def test_memory_cut_keeps_two_simultaneous_processes(run_main, iotest_mod, memory_left, bare_workers, rec_tl):
    # memory for 1.9 simultaneous workers, with the margin: one process would leave no reader, so the cut keeps a writer and a
    # reader, whose files themselves do fit
    available = int(1.9 * iotest_mod.memory_per_process(["simultaneous"], 1024, 1))
    memory_left(available)
    result = run_main(["simultaneous"], process_count=4, tl=rec_tl)
    assert result["process_count"] == 2
    assert result["mode_process_counts"] == {"write": 1, "read": 1}
    assert "Reducing the number of processes to 2" in rec_tl.printed


def test_memory_cut_says_nothing_when_the_floor_keeps_the_count(run_main, iotest_mod, memory_left, bare_workers, rec_tl):
    # memory for 1.9 simultaneous workers, and the run asks for 2: with the margin it does not fit, but 2 is the fewest it can have
    available = int(1.9 * iotest_mod.memory_per_process(["simultaneous"], 1024, 1))
    memory_left(available)
    result = run_main(["simultaneous"], process_count=2, tl=rec_tl)
    assert result["process_count"] == 2
    assert any(m.startswith("Estimated total memory usage is more than the all available memory") for m in rec_tl.printed)
    assert not any("Reducing the number of processes" in m for m in rec_tl.printed)


def test_read_worker_holds_only_its_read_buffer(iotest_mod, work_dir):
    iotest_mod.worker(2, 4 * MiB, str(work_dir), "write", "0", True, True, 0)
    peak = traced_peak(iotest_mod.worker, 2, 4 * MiB, str(work_dir), "read", "0", True, False, 0)
    assert peak < 1.5 * 4 * MiB


def test_a_layout_worker_writes_only_what_a_read_would_not_find(iotest_mod, work_dir):
    iotest_mod.worker(3, 4096, str(work_dir), "write", "0", True, False, 0)
    files = [work_dir / "0" / f"temp_{i}.bin" for i in (1, 2, 3)]
    files[1].unlink()
    files[2].write_bytes(b"short")
    before = files[0].read_bytes(), files[0].stat().st_mtime_ns
    iotest_mod.layout_worker(3, 4096, str(work_dir), None, "0", True, False)
    assert [p.stat().st_size for p in files] == [4096] * 3
    assert (files[0].read_bytes(), files[0].stat().st_mtime_ns) == before
    results = [iotest_mod.worker(3, 4096, str(work_dir), "read", "0", True, False, 0)[0]]
    samples = list(iotest_mod.result_samples(results))
    assert len(samples) == 3 and not [s for s in samples if isinstance(s, str)]


def test_index_worker_holds_no_file_data(iotest_mod, work_dir):
    peak = traced_peak(iotest_mod.worker, 2, 4 * MiB, str(work_dir), "index", "0", True, False, 0)
    assert peak < 0.5 * 4 * MiB


def test_simultaneous_reader_holds_only_its_read_buffer(iotest_mod, work_dir, rec_tl):
    iotest_mod.run_layout(2, 4 * MiB, [str(work_dir)], "t", [0], True, True, rec_tl)
    peak = traced_peak(iotest_mod.worker, 2, 4 * MiB, str(work_dir), "read", iotest_mod.worker_counter_name(0),
        True, False, 0, simultaneous_run_id="t")
    assert peak < 1.5 * 4 * MiB


@pytest.mark.parametrize(
    "modes,prepared,skipped",
    [
        (["read"], True, True),
        # the layout pass before it has no start barrier to be ready for
        (["read"], False, True),
        (["index"], False, True),
        (["write"], False, False),
        (["write", "read"], False, False),
    ],
)
def test_generation_benchmark_runs_only_when_workers_generate_data(run_main, rec_tl, modes, prepared, skipped):
    # it estimates how long workers take to generate their data before the start barrier
    if prepared:
        run_main(["write"])
    run_main(modes, tl=rec_tl)
    assert any("Skipping file generation benchmark" in m for m in rec_tl.printed) == skipped


def test_memory_cut_keeps_the_files_of_the_first_workers(run_main, iotest_mod, memory_left):
    # a -pc 12 write leaves 0000..0011. The memory fits 9 workers: they are 0000..0008, whose files are all there
    read_only = iotest_mod.memory_per_process(["read"], 1024, 1)
    available = int(9 * read_only) + 1
    run_main(["write"], process_count=12)
    memory_left(available)
    result = run_main(["read"], process_count=12)
    assert result["process_count"] == 9


def test_worker_names_do_not_depend_on_the_process_count(iotest_mod):
    assert [iotest_mod.worker_counter_name(c) for c in (0, 9, 11, 9999, 12345)] == [
        "0000", "0009", "0011", "9999", "12345"]
    assert [name for _, name in iotest_mod.worker_dirs(["d"], 3)] == ["0000", "0001", "0002"]


def test_a_read_at_a_smaller_process_count_finds_the_files_of_a_larger_write(run_main, work_dir, rec_tl):
    # -t 12 then -t 9 used to look for 0..8 instead of the 00..11 the write left, and write every file anew
    run_main(["write"], process_count=12, file_count=2)
    written = {p: p.stat().st_mtime_ns for p in work_dir.rglob("temp_*.bin")}
    assert sorted({p.parent.name for p in written}) == [f"{c:04d}" for c in range(12)]
    result = run_main(["read"], process_count=9, file_count=2, tl=rec_tl)
    assert len(result["outResults"]["read"]) == 18
    assert {p: p.stat().st_mtime_ns for p in work_dir.rglob("temp_*.bin")} == written
    # every file is there: no layout pass
    assert not any("Layout pass" in m for m in rec_tl.printed)


def test_every_mode_has_its_per_op_figures(iotest_mod):
    modes = set(iotest_mod.OPS_PER_FILE)
    assert modes == {"write", "read", "random", "index", "comprehensive", "meta", "simultaneous"}
    assert set(iotest_mod.RESULT_BYTES_PER_OP) == set(iotest_mod.TIMELINE_BYTES_PER_OP) == modes
    assert all(v > 0 for v in iotest_mod.RESULT_BYTES_PER_OP.values())
    assert all(v > 0 for v in iotest_mod.TIMELINE_BYTES_PER_OP.values())


@pytest.mark.parametrize(
    "mode,ops_per_file",
    [
        ("write", 1),
        ("read", 1),
        ("random", 1),
        ("index", 1),
        ("comprehensive", 4),
        # three passes of one op
        ("meta", 3),
        # each simultaneous worker, writer or reader, does one op per file
        ("simultaneous", 1),
    ],
)
def test_memory_per_process_counts_every_op_at_its_modes_figure(iotest_mod, bare_workers, mode, ops_per_file):
    per_process = iotest_mod.memory_per_process
    result, timeline = iotest_mod.RESULT_BYTES_PER_OP[mode], iotest_mod.TIMELINE_BYTES_PER_OP[mode]
    buffers = per_process([mode], 1024, 0)
    # grows with the file count, and more with --timeline
    assert per_process([mode], 1024, 1000) == pytest.approx(buffers + 1000 * ops_per_file * result)
    assert per_process([mode], 1024, 1000, timeline=True) == pytest.approx(
        buffers + 1000 * ops_per_file * (result + timeline))


def test_memory_per_process_adds_the_modes_ops_to_the_buffers(iotest_mod, bare_workers):
    per_process = iotest_mod.memory_per_process
    result, timeline = iotest_mod.RESULT_BYTES_PER_OP, iotest_mod.TIMELINE_BYTES_PER_OP
    # the data buffers, as before
    assert per_process(["write"], 1024, 0) == pytest.approx(1024 * 1.2)
    assert per_process(["comprehensive"], 1024, 0) == pytest.approx(2 * 1024 * 1.2)
    # one figure per pass's mode
    assert per_process(["write", "read", "index"], 1024, 10) == pytest.approx(
        1024 * 1.2 + 10 * (result["write"] + result["read"] + result["index"]))
    assert per_process(["write", "read"], 1024, 10, timeline=True) == pytest.approx(
        1024 * 1.2 + 10 * (result["write"] + timeline["write"] + result["read"] + timeline["read"]))
    # benchmark performs no ops
    assert per_process(["benchmark"], 1024, 10) == pytest.approx(1024 * 1.2)
    # meta holds no data, but no longer estimates zero
    assert per_process(["meta"], 1024, 10) == pytest.approx(30 * result["meta"])


@pytest.mark.parametrize("timeline", [False, True])
def test_memory_guard_counts_the_ops_of_a_meta_run(run_main, iotest_mod, memory_left, rec_tl, timeline):
    # room for 2.5 processes' results (and timeline): 2 of the 4 run
    per_process = iotest_mod.memory_per_process(["meta"], 1024, 100, timeline=timeline)
    memory_left(int(2.5 * per_process))
    result = run_main(["meta"], process_count=4, file_count=100, tl=rec_tl, timeline=timeline)
    assert result["process_count"] == 2
    assert f"Estimated total memory usage: {iotest_mod.format_bytes(4 * per_process)}B" in rec_tl.printed
    assert "Reducing the number of processes to 2" in rec_tl.printed


def spy_passes(iotest_mod, spy_processes):
    # the workers started, pass by pass: (what they do, which of them)
    seen = []

    def spy(target, args):
        if target in (iotest_mod.worker, iotest_mod.layout_worker):
            what, counter = (args[3], args[4]) if target is iotest_mod.worker else ("layout", args[4])
            if not seen or seen[-1][0] != what or counter in seen[-1][1]:
                seen.append((what, []))
            seen[-1][1].append(counter)

    spy_processes(spy)
    return seen


BOTH = ["0000", "0001"]


@pytest.mark.parametrize(
    "modes,layout_before",
    [
        # as found: worker 0001 has a file missing
        (["read"], {0: ["0001"]}),
        (["random"], {0: ["0001"]}),
        (["index", "read"], {1: ["0001"]}),
        # laid out once
        (["read", "read"], {0: ["0001"]}),
        (["random", "read"], {0: ["0001"]}),
        # a write pass before it writes every file, one after it does not help
        (["write", "read"], {}),
        (["read", "write"], {0: ["0001"]}),
        # a comprehensive pass renames and deletes every file
        (["comprehensive", "read"], {1: BOTH}),
        (["write", "comprehensive", "read"], {2: BOTH}),
        (["read", "comprehensive", "random"], {0: ["0001"], 2: BOTH}),
        # the last pass before the read decides
        (["comprehensive", "write", "read"], {}),
        (["write"], {}),
        (["comprehensive"], {}),
    ],
)
def test_only_what_a_reading_pass_would_not_find_is_laid_out(run_main, iotest_mod, work_dir, spy_processes, modes, layout_before):
    run_main(["write"], process_count=2, file_count=2)
    (work_dir / "0001" / "temp_2.bin").unlink()
    seen = spy_passes(iotest_mod, spy_processes)
    result = run_main(modes, process_count=2, file_count=2)
    assert iotest_mod.total_failed_ops(result) == 0
    expected = []
    for index, mode in enumerate(modes):
        if index in layout_before:
            expected.append(("layout", layout_before[index]))
        expected.append((mode, BOTH))
    assert seen == expected


def test_only_missing_and_wrong_size_files_are_written_for_a_read(run_main, iotest_mod, work_dir, spy_processes):
    run_main(["write"], process_count=4, file_count=2)
    (work_dir / "0001" / "temp_2.bin").unlink()
    (work_dir / "0003" / "temp_1.bin").write_bytes(b"short")
    before = {p: p.stat().st_mtime_ns for p in work_dir.rglob("temp_*.bin")}
    del before[work_dir / "0003" / "temp_1.bin"]
    assert len(before) == 6
    seen = spy_passes(iotest_mod, spy_processes)
    result = run_main(["read"], process_count=4, file_count=2)
    assert iotest_mod.total_failed_ops(result) == 0
    assert seen == [("layout", ["0001", "0003"]), ("read", ["0000", "0001", "0002", "0003"])]
    after = {p: p.stat().st_mtime_ns for p in work_dir.rglob("temp_*.bin")}
    assert len(after) == 8
    # what was right is not written anew
    assert {p: after[p] for p in before} == before


def test_startup_stats_every_worker_file_once(run_main, iotest_mod, work_dir, monkeypatch, memory_left):
    # isfile + getsize for what is missing and two more for the free-space check used to be four per file,
    # and a memory cut walked them again
    run_main(["write"], process_count=3, file_count=4)
    stats = []
    real = os.stat

    def spy(path, *args, **kwargs):
        if isinstance(path, str) and os.path.basename(path).startswith("temp_"):
            stats.append(path)
        return real(path, *args, **kwargs)

    per_worker = iotest_mod.memory_per_process(["read", "write"], 1024, 4)
    memory_left(int(2 * per_worker) + 1)
    monkeypatch.setattr(iotest_mod.os, "stat", spy)
    result = run_main(["read", "write"], process_count=3, file_count=4)
    monkeypatch.setattr(iotest_mod.os, "stat", real)
    assert result["process_count"] == 2
    assert len(stats) == 12
    assert len(set(stats)) == 12


def test_scan_worker_files(iotest_mod, work_dir, run_files):
    dirs = [str(work_dir / "a"), str(work_dir / "b")]
    for path in run_files(dirs, 3, 2):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(b"x" * 100)
    os.remove(iotest_mod.worker_file_path(dirs[1], "0001", 0, 2))
    with open(iotest_mod.worker_file_path(dirs[0], "0002", 1, 2), "wb") as f:
        f.write(b"x" * 30)
    # a directory where a file belongs holds no bytes and is not the file
    os.makedirs(iotest_mod.worker_file_path(dirs[1], "0003", 0, 2))
    assert iotest_mod.scan_worker_files(dirs, 4, 2, 100) == [
        (2 * 4096, 0, 0), (4096, 1, 1), (2 * 4096, 1, 0), (0, 2, 2)]


def test_every_mode_has_its_buffer_count(iotest_mod):
    assert set(iotest_mod.BUFFER_COPIES) == set(iotest_mod.OPS_PER_FILE) | {"benchmark", "layout"}


def test_index_and_meta_runs_reserve_no_buffer_memory(iotest_mod, bare_workers):
    result = iotest_mod.RESULT_BYTES_PER_OP
    for modes in (["index"], ["meta"], ["index", "meta"]):
        ops = sum(iotest_mod.OPS_PER_FILE[mode] * result[mode] for mode in modes)
        # only the per-op figures, however large the files would be
        assert iotest_mod.memory_per_process(modes, 2 ** 30, 10) == pytest.approx(10 * ops)


def test_index_only_run_is_not_cut_for_buffers_it_never_holds(run_main, iotest_mod, memory_left):
    # 4 workers' results fit; one 64 MiB buffer would not
    per_process = iotest_mod.memory_per_process(["index"], 64 * MiB, 10)
    assert per_process < 64 * MiB
    memory_left(int(4 * per_process) + 1)
    result = run_main(["index"], process_count=4, file_count=10, file_size=64 * MiB)
    assert result["process_count"] == 4


@pytest.mark.parametrize("modes,files_there,memory,process_count", [
    # the layout pass writes every file, in turns of 4, and lowers no count: 8 read
    (["read"], 0, 10.1, 8),
    # comprehensive writes too, and its files are not laid out before
    (["comprehensive"], 0, 10.1, 3),
    # nothing is written: the margin of a fifth stays
    (["read"], 8, 9, 7),
    # random over files that are there writes as well: no layout pass counts its writers
    (["random"], 8, 10.1, 3),
])
def test_who_writes_under_a_limit(run_main, work_dir, memory_left, bare_workers, modes, files_there, memory, process_count):
    if files_there:
        run_main(["write"], process_count=files_there, file_size=MiB)
    memory_left(memory * MiB, limited=True, kills_writers=True)
    assert run_main(modes, process_count=8, file_size=MiB)["process_count"] == process_count


@pytest.mark.skipif(sys.platform != "linux", reason="parses Linux /proc/self/mountinfo with POSIX paths")
def test_one_directory_in_the_page_cache_is_enough(run_main, iotest_mod, work_dir, monkeypatch, memory_left, bare_workers):
    second = work_dir.parent / "second"
    second.mkdir()
    lines = ["36 1 0:50 / / rw - ext4 /dev/sda1 rw", f"37 36 0:51 / {os.path.realpath(work_dir)} rw - zfs none rw"]
    memory_left(10.1 * MiB, limited=True, kills_writers=True)
    monkeypatch.setattr(iotest_mod, "read_mountinfo", lambda: lines)
    assert run_main(["write"], process_count=8, file_size=MiB, directory=[str(work_dir), str(second)])["process_count"] == 5


@pytest.fixture
def layout_turns(iotest_mod, monkeypatch):
    # the workers of each turn of the layout passes, all of which are done before the next turn starts
    turns = []
    real = iotest_mod.run_processes

    def spy(processes):
        names = [p._args[4] for p in processes if p._target is iotest_mod.layout_worker]
        real(processes)
        if names:
            assert not any(p.is_alive() for p in processes)
            turns.append(names)

    monkeypatch.setattr(iotest_mod, "run_processes", spy)
    return turns


def names(*counters):
    return [f"{counter:04d}" for counter in counters]


@pytest.mark.parametrize("memory,limited,block_size,turns", [
    # a turn's workers hold a file each, and as much of it waits for the disk. The 8 readers take 9.6 MiB: more than
    # 90 % of 10.1 MiB, so no turn takes more than they do
    (10.1, True, None, [names(0, 1, 2, 3), names(4, 5, 6, 7)]),
    # 90 % of the memory is more than the readers take: a turn is as large as fits into that
    (16.1, True, None, [names(0, 1, 2, 3, 4, 5, 6), names(7)]),
    (18, True, None, [names(*range(8))]),
    # no limit but the machine's: a writer takes what a reader does, so all write at once
    (10.1, False, None, [names(*range(8))]),
    # the readers hold a block, the layout's workers a file (with -bs up to 16 MiB of it)
    (5, False, 4096, [names(0, 1, 2), names(3, 4, 5), names(6, 7)]),
])
def test_a_layout_pass_writes_in_turns_of_as_many_as_fit(run_main, work_dir, memory_left, bare_workers, layout_turns, rec_tl, memory, limited,
                                                          block_size, turns):
    # 3.76.0 ran the whole read with as many processes as could write at a time
    memory_left(memory * MiB, limited=limited, kills_writers=True)
    result = run_main(["read"], process_count=8, file_size=MiB, block_size=block_size, tl=rec_tl)
    assert result["process_count"] == 8 and len(result["outResults"]["read"]) == 8
    assert layout_turns == turns
    line = next(m for m in rec_tl.printed if m.startswith("Layout pass, not timed: "))
    assert line.endswith("(8 workers)..." if len(turns) == 1 else f"(8 workers, {len(turns[0])} at a time)...")


def test_a_layout_in_turns_counts_the_failures_of_each(run_main, work_dir, memory_left, bare_workers, layout_turns, rec_tl):
    # a folder where a file belongs, in the first turn and in the second
    for name in names(1, 6):
        (work_dir / name / "temp_1.bin").mkdir(parents=True)
    memory_left(10.1 * MiB, limited=True, kills_writers=True)
    result = run_main(["read"], process_count=8, file_size=MiB, tl=rec_tl)
    assert len(layout_turns) == 2
    assert len(result["failedOps"]["layout"]) == 2 and result["mode_process_counts"] == {"layout": 8}


def test_a_tuning_lays_out_in_turns(iotest_mod, work_dir, memory_left, bare_workers, layout_turns, rec_tl):
    # every run of a tuning goes by what was found before the first
    memory_left(10.1 * MiB, limited=True, kills_writers=True)
    options = iotest_mod.RunOptions(file_size=MiB, file_count=1, process_count=8, directories=str(work_dir), modes=["read"], zeros=True,
        no_report=True, benchmark_time=1)
    iotest_mod.tune_for_targets(options, rec_tl, None, 1)
    assert layout_turns == [names(0, 1, 2, 3), names(4, 5, 6, 7)]


@pytest.mark.parametrize("memory,sleeps_expected,turn", [
    # the 8 readers take 9.6 MiB, a layout of all 8 writers 16: a turn fits into 90 %, and nothing is warned of
    (10.8, [], 4),
    (11.2, [], 5),
    # the readers alone are over 90 %: warned, and turns of as much as they take
    (10.5, [15], 4),
])
def test_the_turns_of_a_layout_add_no_pause(run_main, work_dir, memory_left, bare_workers, layout_turns, rec_tl, memory,
                                            sleeps_expected, turn):
    sleeps = memory_left(memory * MiB, limited=True, kills_writers=True)
    run_main(["read"], process_count=8, file_size=MiB, tl=rec_tl)
    assert sleeps == sleeps_expected and len(layout_turns[0]) == turn
    if sleeps_expected:
        assert "Estimated total memory usage: 9.60 MiB" in rec_tl.printed


@pytest.mark.parametrize("files_there", [0, 5, 8])
def test_a_lowered_count_of_a_read_says_nothing_of_files(run_main, memory_left, bare_workers, rec_tl, files_there):
    # 8 readers hold 9.6 MiB, whether their files are there or not: the turns of the layout take less, so no file counts in that figure
    if files_there:
        run_main(["write"], process_count=files_there, file_size=MiB)
    memory_left(5 * MiB, limited=True, kills_writers=True)
    result = run_main(["read"], process_count=8, file_size=MiB, tl=rec_tl)
    assert result["process_count"] == 4
    assert "Estimated total memory usage: 9.60 MiB" in rec_tl.printed


def test_a_read_that_cannot_lay_out_is_refused(run_main, work_dir, memory_left, bare_workers, rec_tl):
    # a reader holds a block, but no writer of the layout (16 MiB of the file) fits
    memory_left(8 * MiB, limited=True)
    with pytest.raises(SystemExit):
        run_main(["read"], process_count=4, file_size=32 * MiB, block_size=4096, tl=rec_tl)
    assert any(m.startswith("Not even 1 process would fit into what that limit leaves.") for m in rec_tl.printed)


def test_a_read_with_its_files_there_is_not_refused(run_main, work_dir, memory_left, bare_workers, rec_tl):
    # a writer of the layout would hold the whole file of 8 MiB, which 2 MiB have no room for: nothing is laid out
    run_main(["write"], process_count=4, file_size=8 * MiB)
    memory_left(2 * MiB, limited=True)
    assert run_main(["read"], process_count=4, file_size=8 * MiB, block_size=MiB, tl=rec_tl)["process_count"] == 1


def test_where_no_file_fits_the_layout_writes_all_at_once(run_main, iotest_mod, monkeypatch, memory_left, bare_workers, layout_turns, rec_tl):
    # a file of 1 MiB does not fit beside its writer into 0.55 MiB. In turns all 8 would run, and each file more is one that
    # can lose its writer
    monkeypatch.setattr(iotest_mod, "CHUNK_POOL_SIZE", 64 * 1024)
    memory_left(0.55 * MiB, limited=True, kills_writers=True)
    assert run_main(["read"], process_count=8, file_size=MiB, block_size=4096, tl=rec_tl)["process_count"] == 6
    assert layout_turns == [names(*range(6))]
    assert [m[:22] for m in rec_tl.printed if "this Linux may kill" in m] == ["The files to write do "]


def test_a_file_that_does_not_fit_keeps_the_processes_whose_files_are_there(run_main, iotest_mod, work_dir, monkeypatch, memory_left, bare_workers,
                                                                           layout_turns, rec_tl):
    # no turn is small enough: under a limit of 200 MB two of four writers of 300 MiB were lost, and one process with its file read it well
    monkeypatch.setattr(iotest_mod, "CHUNK_POOL_SIZE", 64 * 1024)
    run_main(["write"], process_count=2, file_size=MiB)
    memory_left(0.9 * MiB, limited=True, kills_writers=True)
    assert run_main(["read"], process_count=8, file_size=MiB, block_size=4096, tl=rec_tl)["process_count"] == 2
    assert layout_turns == []
