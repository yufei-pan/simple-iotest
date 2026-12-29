import json
import os
import shutil
import struct
import types
import zlib
from pathlib import Path

import pytest

from test_cli import run_iotest


def stored_crc(data):
    return struct.unpack("<I", data[-4:])[0]


def computed_crc(data):
    return zlib.crc32(data[:-4]) & 0xffffffff


def mismatch(path, data):
    return (f"verify failed: {path}: CRC-32 mismatch "
            f"(stored 0x{stored_crc(data):08x}, computed 0x{computed_crc(data):08x})")


def flip(path, offset):
    data = bytearray(path.read_bytes())
    data[offset] ^= 0x01
    path.write_bytes(bytes(data))
    return bytes(data)


def blocks(data, size=512):
    return {data[o:o + size] for o in range(0, len(data), size)}


def worker_files(work_dir):
    return [(work_dir / "0000" / name).read_bytes() for name in ("temp_1.bin", "temp_2.bin")]


@pytest.fixture
def run_short(run_main, iotest_mod, monkeypatch):
    # a run that has room for no more than so many processes, whatever its -pc
    def _run(room, modes, **options):
        with monkeypatch.context() as patch:
            patch.setattr(iotest_mod, "allow_open_files", lambda process_count: min(process_count, room))
            result = run_main(modes, **options)
        assert result["process_count"] == min(room, options["process_count"])
        return result

    return _run


def test_verify_implies_unique_and_survives_replace(iotest_mod):
    options = iotest_mod.RunOptions(file_size=28, file_count=1, process_count=1, modes=["write"], verify=True)
    # tuning runs every attempt through replace(), which rebuilds the options from their attributes
    for opts in (options, options.replace(process_count=2)):
        assert opts.verify is True and opts.unique is True
    plain = iotest_mod.RunOptions(file_size=28, file_count=1, process_count=1, modes=["write"], unique=True)
    assert plain.verify is False


# 2498: the trailer spans the last two chunks; 3 and 1: blocks smaller than the trailer
@pytest.mark.parametrize("block_size", [None, 1000, 2498, 3, 1])
def test_the_trailer_is_the_crc_of_the_bytes_before_it(iotest_mod, tmp_path, block_size):
    content = iotest_mod.FileContent(2500, False, True, 1, block_size=block_size, verify=True)
    target = tmp_path / "f.bin"
    # the reused buffer still holds the first file's trailer when the second is written
    for index in range(2):
        op = iotest_mod.op_time(content.write(str(target), index, quiet=True))
        assert not isinstance(op, str), op
        data = target.read_bytes()
        assert len(data) == 2500
        assert stored_crc(data) == computed_crc(data)
        op = iotest_mod.op_time(iotest_mod.read_file(str(target), 2500, quiet=True, block_size=block_size,
            verify=True))
        assert not isinstance(op, str), op


@pytest.mark.parametrize("block_size", [None, 300])
@pytest.mark.parametrize("modes", [["write", "read"], ["random"], ["random", "read"], ["comprehensive"], ["comprehensive", "read"]])
def test_every_mode_writes_and_checks_the_trailer(run_main, iotest_mod, work_dir, modes, block_size):
    result = run_main(modes, process_count=2, file_count=2, file_size=1024, zeros=False, verify=True,
        block_size=block_size)
    assert iotest_mod.total_failed_ops(result) == 0
    for path in work_dir.glob("*/*.bin"):
        data = path.read_bytes()
        assert len(data) == 1024 and stored_crc(data) == computed_crc(data), path


def damage(work_dir):
    # of the 6 files of 2 workers: one cut short, one emptied, one gone; returns those that are left, as they are
    os.truncate(str(work_dir / "0000" / "temp_1.bin"), 500)
    os.truncate(str(work_dir / "0000" / "temp_2.bin"), 0)
    (work_dir / "0001" / "temp_3.bin").unlink()
    return {p: p.read_bytes() for p in work_dir.glob("*/*.bin")}


def test_a_verified_read_reports_files_that_are_gone_or_cut_short(run_main, iotest_mod, work_dir):
    run_main(["write"], process_count=2, file_count=3, verify=True)
    left = damage(work_dir)
    assert len(left) == 5
    # a second read pass finds them as they were: nothing is written in their place
    result = run_main(["read", "read"], process_count=2, file_count=3, verify=True)
    for key in ("read_1", "read_2"):
        assert sorted(result["failedOps"][key]) == [f"{work_dir / name} is missing or not 1024 bytes" for name in (
            Path("0000", "temp_1.bin"), Path("0000", "temp_2.bin"), Path("0001", "temp_3.bin"))]
        assert len(result["outResults"][key]) == 3
    assert {p: p.read_bytes() for p in work_dir.glob("*/*.bin")} == left


@pytest.mark.parametrize("short_of,last_there", [("memory", True), ("memory", False), ("open files", True)])
def test_a_verified_read_reports_the_files_that_it_had_no_room_to_check(run_main, run_short, iotest_mod, work_dir, memory_left, monkeypatch,
                                                                        rec_tl, short_of, last_there):
    run_short(3, ["write"], process_count=5, file_count=2, verify=True)
    if not last_there:
        # the files of the others say that there were some
        shutil.rmtree(str(work_dir / "0002"))
    if short_of == "memory":
        memory_left(1.5 * iotest_mod.memory_per_process(["read"], 1024, 2))
    else:
        monkeypatch.setattr(iotest_mod, "allow_open_files", lambda process_count: 1)
    # the fourth and the fifth have no files: the run that wrote them had no more than three either
    result = run_main(["read"], process_count=5, file_count=2, verify=True, tl=rec_tl)
    assert result["process_count"] == 1 and len(result["outResults"]["read"]) == 2
    assert "--verify looks for the files of 1 of 5 processes: there is no room for more." in rec_tl.printed
    assert result["failedOps"]["read"] == [
        f"not checked: no room for the process that reads the files of {name}" for name in ("0001", "0001", "0002", "0002")]
    # what this run wrote itself is what it checks, and a benchmark of reads checks nothing
    for modes, verify in ((["write", "read"], True), (["read"], False)):
        result = run_main(modes, process_count=5, file_count=2, verify=verify)
        assert result["process_count"] == 1
        assert iotest_mod.total_failed_ops(result) == 0


@pytest.mark.patches_workers
@pytest.mark.parametrize("mode", ["write", "a random pass that only reads", "a random pass that only writes"])
@pytest.mark.parametrize("block_size", [None, 4096])
def test_a_verified_read_has_as_many_processes_as_the_run_that_wrote_its_files(run_main, iotest_mod, monkeypatch, memory_left, bare_workers,
                                                                               mode, block_size):
    # under a limit that leaves fewer writers than readers it looked for files that no process had written, and exited 1
    monkeypatch.setattr(iotest_mod, "CHUNK_POOL_SIZE", 64 * 1024)
    memory_left(4.2 * 2**20, limited=True, kills_writers=True)
    # (the files that it only reads are its layout pass's)
    monkeypatch.setattr(iotest_mod.random, "getrandbits", lambda n: 0 if mode.endswith("reads") else 2**n - 1)
    options = dict(process_count=8, file_size=2**20, block_size=block_size, verify=True)
    wrote = run_main(["write" if mode == "write" else "random"], **options)["process_count"]
    result = run_main(["read"], **options)
    assert wrote < result["process_count"] and result["mode_process_counts"] == {"read": wrote}
    assert iotest_mod.total_failed_ops(result) == 0


@pytest.mark.parametrize("process_count", [3, 8])
@pytest.mark.parametrize("left", ["an empty file", "its folder", "nothing"])
@pytest.mark.parametrize("by_this_version", [True, False])
def test_a_verified_read_misses_the_files_of_the_last_process(run_main, run_short, iotest_mod, work_dir, monkeypatch, memory_left, bare_workers,
                                                              rec_tl, by_this_version, left, process_count):
    # a run with more memory had three processes. Here three readers fit and two writers, which is how many still have files. What a
    # run takes once would leave room for two readers, one fewer than in 3.75.0
    if by_this_version:
        run_short(3, ["write"], process_count=process_count, file_size=2**20, verify=True)
    else:
        # as 3.75.0 wrote them: they do not say how many
        iotest_mod.run_layout(1, 2**20, [str(work_dir)], None, range(3), True, True, rec_tl, True, None, True)
    path = work_dir / "0002" / "temp_1.bin"
    path.unlink()
    if left == "an empty file":
        path.write_bytes(b"")
    elif left == "nothing":
        path.parent.rmdir()
    memory_left(4.2 * 2**20, limited=True, kills_writers=True)
    monkeypatch.setattr(iotest_mod, "shared_memory", lambda: 2**20)
    result = run_main(["read"], process_count=process_count, file_size=2**20, verify=True)
    assert result["failedOps"]["read"] == [f"{path} is missing or not 1048576 bytes"] and len(result["outResults"]["read"]) == 2


def test_a_verified_read_says_that_fewer_processes_wrote(run_main, run_short, iotest_mod, rec_tl):
    # the other passes have as many as asked for
    said = "--verify looks for the files of 4 of 8 processes: the run that wrote them had 4."
    run_short(4, ["write"], process_count=8, file_count=2, verify=True)
    result = run_main(["read", "index"], process_count=8, file_count=2, verify=True, tl=rec_tl)
    assert result["mode_process_counts"] == {"read": 4, "index": 8} and iotest_mod.total_failed_ops(result) == 0
    assert said in rec_tl.printed
    del rec_tl.printed[:]
    # files that were not written with --verify say nothing, whatever is in them
    run_main(["write"], process_count=5, file_count=2, zeros=False)
    result = run_main(["read"], process_count=6, file_count=2, verify=True, tl=rec_tl)
    assert len(result["failedOps"]["read"]) == 12 and not any(m.startswith("--verify looks") for m in rec_tl.printed)


def test_a_verified_read_misses_a_lost_directory_of_four(run_main, run_short, tmp_path):
    # each process has its files in the next directory: the last one's were all that said how many there are
    options = dict(process_count=8, directory=[str(tmp_path / name) for name in "abcd"], verify=True)
    run_short(4, ["write"], **options)
    path = tmp_path / "d" / "0003" / "temp_1.bin"
    path.unlink()
    result = run_main(["read"], **options)
    assert result["mode_process_counts"] == {"read": 4}
    assert result["failedOps"]["read"] == [f"{path} is missing or not 1024 bytes"]


@pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0, reason="root reads every file")
def test_a_verified_read_goes_on_where_the_file_that_says_the_count_cannot_be_read(run_main, run_short, iotest_mod, work_dir):
    run_short(2, ["write"], process_count=4, verify=True)
    path = work_dir / "0001" / "temp_1.bin"
    path.chmod(0)
    result = run_main(["read"], process_count=4, verify=True)
    path.chmod(0o644)
    # that one, and those of the two that had no process
    assert iotest_mod.total_failed_ops(result) == 3


@pytest.mark.parametrize("process_count,then", [(8, 8), (3, 3), (3, 2)])
def test_a_verified_read_misses_a_lost_file_that_a_smaller_run_had_left(run_main, run_short, work_dir, process_count, then):
    # three processes wrote, then two, as there was room for no more or none asked for: the files of those two are there
    run_short(3, ["write"], process_count=process_count, verify=True)
    run_short(2, ["write"], process_count=then, verify=True)
    path = work_dir / "0002" / "temp_1.bin"
    path.unlink()
    result = run_main(["read"], process_count=process_count, verify=True)
    assert result["failedOps"]["read"] == [f"{path} is missing or not 1024 bytes"] and len(result["outResults"]["read"]) == 2


@pytest.mark.parametrize("block_size", [None, 300])
def test_a_plain_read_beside_verified_files_writes_what_a_verified_one_can_check(run_main, run_short, iotest_mod, work_dir, block_size):
    # it can have room for more processes than the run that wrote, and writes the files of the others: they were called damaged
    options = dict(process_count=6, file_count=2, block_size=block_size)
    run_short(2, ["write"], verify=True, **options)
    assert iotest_mod.total_failed_ops(run_short(4, ["read"], **options)) == 0
    result = run_main(["read"], verify=True, **options)
    assert result["mode_process_counts"] == {"read": 4} and iotest_mod.total_failed_ops(result) == 0
    path = work_dir / "0003" / "temp_2.bin"
    path.unlink()
    result = run_main(["read"], verify=True, **options)
    assert result["failedOps"]["read"] == [f"{path} is missing or not 1024 bytes"]


@pytest.mark.parametrize("count", [1, 2, 255])
def test_a_damaged_count_takes_no_file_out_of_the_check(run_main, work_dir, count):
    run_main(["write"], process_count=3, verify=True)
    path = work_dir / "0002" / "temp_1.bin"
    data = bytearray(path.read_bytes())
    # all of -pc wrote: the files are those of 3.75.0
    assert data[:16] == bytes(16)
    data[4] = count
    path.write_bytes(bytes(data))
    result = run_main(["read"], process_count=3, verify=True)
    assert result["failedOps"]["read"] == [mismatch(path, data)] and len(result["outResults"]["read"]) == 2


@pytest.mark.parametrize("process_count", [8, 12])
@pytest.mark.parametrize("block_size,kills_writers", [(None, True), (4096, True), (4096, False)])
def test_a_verified_read_checks_what_a_run_with_more_memory_wrote(run_main, run_short, iotest_mod, monkeypatch, memory_left, bare_workers,
                                                                  block_size, kills_writers, process_count):
    # another host, or 3.75.0, had room for 8 writers. A reader takes less than a writer: it needs none of the room of the files
    # that wait for the disk, nor with -bs a pool of test data
    monkeypatch.setattr(iotest_mod, "CHUNK_POOL_SIZE", 64 * 1024)
    size = 2**20 if kills_writers else 2**17
    options = dict(file_count=1, file_size=size, block_size=block_size, verify=True)
    run_short(8, ["write"], process_count=process_count, **options)
    memory_left(9.7 * (size if block_size is None else 8192), limited=True, kills_writers=kills_writers)
    result = run_main(["read"], process_count=process_count, **options)
    assert result["mode_process_counts"] == {"read": 8} and iotest_mod.total_failed_ops(result) == 0


@pytest.mark.parametrize("gone", [0, 1])
def test_a_verified_read_after_a_write_whose_one_file_does_not_fit(run_main, iotest_mod, work_dir, monkeypatch, memory_left, bare_workers, gone):
    # then the files being written do not count for the write; they did for the read, which passed over the last one that was gone
    monkeypatch.setattr(iotest_mod, "CHUNK_POOL_SIZE", 64 * 1024)
    memory_left(0.4 * 2**20, limited=True, kills_writers=True)
    options = dict(process_count=8, file_size=2**20, block_size=4096, verify=True)
    assert run_main(["write"], **options)["process_count"] == 5
    if gone:
        (work_dir / "0004" / "temp_1.bin").unlink()
    result = run_main(["read"], **options)
    assert result["mode_process_counts"] == {"read": 5} and iotest_mod.total_failed_ops(result) == gone


def test_a_verified_read_of_a_damaged_file_needs_no_free_space(run_main, iotest_mod, work_dir, monkeypatch):
    run_main(["write"], verify=True)
    (work_dir / "0000" / "temp_1.bin").unlink()
    monkeypatch.setattr(iotest_mod.shutil, "disk_usage", lambda path: types.SimpleNamespace(total=0, used=0, free=0))
    result = run_main(["read"], verify=True)
    assert len(result["failedOps"]["read"]) == 1


def test_a_read_without_verify_still_writes_what_is_missing(run_main, iotest_mod, work_dir):
    # the control: a benchmark of reads, whatever was there before
    run_main(["write"], process_count=2, file_count=3)
    damage(work_dir)
    result = run_main(["read"], process_count=2, file_count=3)
    assert iotest_mod.total_failed_ops(result) == 0
    assert [p.stat().st_size for p in work_dir.glob("*/*.bin")] == [1024] * 6


@pytest.mark.patches_workers
@pytest.mark.parametrize("size_before", [None, 512, 2048])
def test_a_verified_random_pass_has_its_files_whatever_was_there(run_main, iotest_mod, work_dir, monkeypatch, size_before):
    # it writes as well as reads, so it checks its own files, not an earlier run's: one of another size (a run at another
    # -fs left it) is written anew before the pass, like a missing one. It only reads here
    monkeypatch.setattr(iotest_mod.random, "getrandbits", lambda n: 0)
    if size_before:
        run_main(["write"], process_count=2, file_count=3, file_size=size_before, verify=True)
    result = run_main(["random"], process_count=2, file_count=3, verify=True)
    assert iotest_mod.total_failed_ops(result) == 0
    assert len(result["outResults"]["random_read"]) == 6


@pytest.mark.patches_workers
def test_a_random_pass_after_a_verified_read_has_its_files(run_main, iotest_mod, monkeypatch):
    # the read reports what is not there and writes nothing; the pass after it needs the files all the same. It only reads here
    monkeypatch.setattr(iotest_mod.random, "getrandbits", lambda n: 0)
    result = run_main(["read", "random"], process_count=2, file_count=4, verify=True)
    assert {key: len(errors) for key, errors in result["failedOps"].items() if errors} == {"read": 8}
    assert len(result["outResults"]["random_read"]) == 8


@pytest.mark.patches_workers
def test_a_file_cut_short_between_its_write_and_its_read_fails_the_read(run_main, iotest_mod, work_dir, monkeypatch):
    real = iotest_mod.move_file

    def cutting_move(src, dst, quiet=False):
        moved = real(src, dst, quiet=quiet)
        if src.endswith("temp_2.bin"):
            os.truncate(dst, 100)
        return moved

    monkeypatch.setattr(iotest_mod, "move_file", cutting_move)
    result = run_main(["comprehensive"], file_count=3, verify=True)
    assert len(result["outResults"]["read"]) == 2
    (error,) = result["failedOps"]["read"]
    assert error == f"{work_dir / '0000' / 'temp_2.bin'}.moved is missing or not 1024 bytes"


@pytest.mark.parametrize("block_size", [None, 300])
def test_simultaneous_writers_and_layout_write_and_check_the_trailer(run_main, iotest_mod, work_dir, block_size):
    result = run_main(["simultaneous"], process_count=2, file_count=2, file_size=1024, verify=True,
        block_size=block_size, simultaneous_run_id="t", simultaneous_skip_cleanup=True)
    assert iotest_mod.total_failed_ops(result) == 0
    files = list((work_dir / ".iotest_simul_t" / "worker_0000").iterdir())
    assert sorted(p.name for p in files) == ["read_1.bin", "read_2.bin", "write_1.bin", "write_2.bin"]
    for path in files:
        data = path.read_bytes()
        assert stored_crc(data) == computed_crc(data), path


@pytest.mark.parametrize("block_size", [None, 1000])
# a data byte at a chunk start, one mid-file, and one inside the trailer
@pytest.mark.parametrize("position", [0, 1500, 2498])
def test_a_flipped_byte_fails_a_later_verified_read(run_main, iotest_mod, work_dir, block_size, position):
    run_main(["write"], file_size=2500, verify=True, block_size=block_size)
    path = work_dir / "0000" / "temp_1.bin"
    data = flip(path, position)
    result = run_main(["read"], file_size=2500, verify=True, block_size=block_size)
    assert result["outResults"]["read"] == []
    assert result["failedOps"]["read"] == [mismatch(path, data)]
    assert iotest_mod.total_failed_ops(result) == 1


def test_files_written_without_verify_fail_it(run_main, work_dir):
    run_main(["write"], file_size=2500)
    path = work_dir / "0000" / "temp_1.bin"
    result = run_main(["read"], file_size=2500, verify=True)
    assert result["failedOps"]["read"] == [mismatch(path, path.read_bytes())]


def test_verify_alone_stamps_blocks_as_unique_does(run_main, work_dir):
    # with -z and no stamps, every 512-byte block would be the same zeros
    run_main(["write"], file_count=2, file_size=8192, zeros=True, verify=True)
    first, second = worker_files(work_dir)
    assert len(blocks(first)) == len(blocks(second)) == 16
    assert blocks(first).isdisjoint(blocks(second))


def tick_on_crc(iotest_mod, monkeypatch):
    clock = iter(range(100, 200))
    monkeypatch.setattr(iotest_mod.time, "perf_counter", lambda: next(clock))
    marks = []
    real_add = iotest_mod.CrcTrailer.add

    def add(self, chunk, offset):
        marks.append(next(clock))
        return real_add(self, chunk, offset)

    monkeypatch.setattr(iotest_mod.CrcTrailer, "add", add)
    return marks


CHUNKED_POOL = 256 * 2**10
CHUNKED_SIZE = 600 * 2**10 + 100


@pytest.mark.patches_workers
# a data byte in the first chunk, one in the second round of the chunk pool (shrunk to 256 KiB for the workers, so a
# small file comes round it), and one inside the trailer
@pytest.mark.parametrize("position", [100, CHUNKED_POOL + 5000, CHUNKED_SIZE - 2])
def test_files_larger_than_the_chunk_pool_verify_and_a_flipped_byte_fails(run_main, iotest_mod, work_dir, monkeypatch, position):
    # the second file is written from the pool the first one's tags and trailer went into
    monkeypatch.setattr(iotest_mod, "CHUNK_POOL_SIZE", CHUNKED_POOL)
    assert iotest_mod.content_size(CHUNKED_SIZE, 4096) < CHUNKED_SIZE
    result = run_main(["write", "read"], file_count=2, file_size=CHUNKED_SIZE, zeros=False, verify=True,
        block_size=4096)
    assert iotest_mod.total_failed_ops(result) == 0
    for name in ("temp_1.bin", "temp_2.bin"):
        data = (work_dir / "0000" / name).read_bytes()
        assert len(data) == CHUNKED_SIZE and stored_crc(data) == computed_crc(data)
    path = work_dir / "0000" / "temp_2.bin"
    data = flip(path, position)
    result = run_main(["read"], file_count=2, file_size=CHUNKED_SIZE, verify=True, block_size=4096)
    assert result["failedOps"]["read"] == [mismatch(path, data)]
    assert len(result["outResults"]["read"]) == 1


def test_whole_file_crc_stays_outside_the_timed_write_and_read(iotest_mod, tmp_path, monkeypatch):
    marks = tick_on_crc(iotest_mod, monkeypatch)
    target = str(tmp_path / "f.bin")
    content = iotest_mod.FileContent(2500, True, True, 1, verify=True)
    assert content.write(target, 0, quiet=True) == (101, 102)
    assert marks == [100]
    marks.clear()
    assert iotest_mod.read_file(target, 2500, quiet=True, verify=True) == (103, 104)
    assert marks == [105]


def test_chunked_crc_is_inside_the_timed_write_and_read(iotest_mod, tmp_path, monkeypatch):
    marks = tick_on_crc(iotest_mod, monkeypatch)
    target = str(tmp_path / "f.bin")
    content = iotest_mod.FileContent(2500, True, True, 1, block_size=1000, verify=True)
    start, end = content.write(target, 0, quiet=True)
    assert len(marks) == 3 and all(start < tick < end for tick in marks)
    marks.clear()
    start, end = iotest_mod.read_file(target, 2500, quiet=True, block_size=1000, verify=True)
    assert len(marks) == 3 and all(start < tick < end for tick in marks)


def test_simultaneous_tuning_lays_out_with_verify(iotest_mod, work_dir, rec_tl, monkeypatch):
    class Stop(Exception):
        pass

    seen = []

    def spy(*args):
        seen.append(args[-1])
        raise Stop

    monkeypatch.setattr(iotest_mod, "run_layout", spy)
    options = iotest_mod.RunOptions(file_size=8192, file_count=1, process_count=2, directories=str(work_dir),
        modes=["simultaneous"], no_report=True, benchmark_time=1, verify=True)
    with pytest.raises(Stop):
        iotest_mod.tune_for_targets(options, rec_tl, 1, None)
    assert seen == [True]


def test_cli_verify_catches_a_flipped_byte(tmp_path):
    work = tmp_path / "w"
    out = tmp_path / "out.json"
    common = ["-fs", "4k", "-fc", "1", "-pc", "1", "-d", str(work), "-nl", "-nr", "-bt", "1", "--verify"]
    proc = run_iotest(common + ["-j", str(out), "write"])
    assert proc.returncode == 0, proc.stdout + proc.stderr
    options = json.loads(out.read_text())["options"]
    assert options["verify"] is True and options["unique"] is True
    path = work / "0000" / "temp_1.bin"
    data = flip(path, 100)
    proc = run_iotest(common + ["read"])
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert mismatch(path, data) in proc.stdout


@pytest.mark.parametrize("size,code", [("4b", 2), ("8b", 2), ("27b", 2), ("28b", 0)])
def test_cli_verify_needs_a_file_size_of_at_least_28_bytes(tmp_path, size, code):
    work = tmp_path / "w"
    proc = run_iotest(["-fs", size, "-fc", "1", "-pc", "1", "-d", str(work), "-nl", "-nr", "-bt", "1", "--verify",
                       "write"])
    assert proc.returncode == code, proc.stdout + proc.stderr
    assert "Traceback" not in proc.stderr
    if code == 2:
        # argparse's usage error, before anything runs
        assert "--verify" in proc.stderr and not work.exists()
    else:
        data = (work / "0000" / "temp_1.bin").read_bytes()
        assert len(data) == 28 and stored_crc(data) == computed_crc(data)


def spy_verify_reads(iotest_mod, monkeypatch, log):
    real = iotest_mod.read_file

    def spy(*args, **kwargs):
        with open(str(log), "a") as f:
            f.write("{}\n".format(kwargs.get("verify")))
        return real(*args, **kwargs)

    monkeypatch.setattr(iotest_mod, "read_file", spy)


@pytest.mark.patches_workers
def test_comprehensive_passes_verify_to_its_read(run_main, iotest_mod, monkeypatch, tmp_path):
    log = tmp_path / "verify.log"
    spy_verify_reads(iotest_mod, monkeypatch, log)
    result = run_main(["comprehensive"], file_size=1024, verify=True)
    assert not any(result["failedOps"].values())
    assert log.read_text().split() == ["True"]


@pytest.mark.patches_workers
def test_simultaneous_readers_detect_a_flipped_layout_byte(run_main, iotest_mod, work_dir, monkeypatch):
    real = iotest_mod.layout_worker

    def corrupting(file_count, file_size, base_directory, run_id, counter, *args, **kwargs):
        failures = real(file_count, file_size, base_directory, run_id, counter, *args, **kwargs)
        worker_dir = iotest_mod.simultaneous_worker_dir(base_directory, run_id, counter)
        for name in sorted(os.listdir(worker_dir)):
            flip(Path(worker_dir) / name, 0)
        return failures

    monkeypatch.setattr(iotest_mod, "layout_worker", corrupting)
    result = run_main(["simultaneous"], process_count=2, file_count=2, file_size=1024, verify=True)
    failed = [e for errors in result["failedOps"].values() for e in errors]
    assert failed and all("CRC-32 mismatch" in e for e in failed)


def test_two_workers_write_different_files_at_the_smallest_verify_size(tmp_path):
    work = tmp_path / "w"
    proc = run_iotest(["-fs", "28b", "-fc", "1", "-pc", "2", "-d", str(work), "-nl", "-nr", "-bt", "1", "--verify", "write"])
    assert proc.returncode == 0, proc.stdout + proc.stderr
    files = [p.read_bytes() for p in sorted(work.glob("*/temp_1.bin"))]
    assert len(files) == 2 and files[0] != files[1]
    # the worker id sits in the tag, ahead of the CRC
    assert files[0][16:24] != files[1][16:24]
