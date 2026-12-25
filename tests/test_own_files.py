# a test file is always a file of its own, in a folder of its own, and so is a result file
import os
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from test_cli import MODULE

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="links need a privilege on Windows")


@pytest.fixture
def other(tmp_path):
    """A folder that is none of the run's, with a file in it."""
    folder = tmp_path / "other"
    folder.mkdir()
    (folder / "file").write_bytes(b"not a test file")
    return folder


def put(kind, path, target):
    path.parent.mkdir(parents=True, exist_ok=True)
    if kind == "symlink":
        path.symlink_to(target)
    elif kind == "hard link":
        os.link(str(target), str(path))
    else:
        path.symlink_to(target.parent / "nothing")


def assert_untouched(other):
    assert [p.name for p in other.iterdir()] == ["file"]
    assert (other / "file").read_bytes() == b"not a test file"


def assert_own(path, size):
    st = os.lstat(str(path))
    assert stat.S_ISREG(st.st_mode) and st.st_nlink == 1 and st.st_size == size


@pytest.mark.parametrize("kind", ["symlink", "hard link", "dangling symlink"])
@pytest.mark.parametrize("modes", [["write"], ["read"], ["random"], ["write", "read"]])
def test_a_test_file_is_always_a_file_of_its_own(run_main, iotest_mod, work_dir, other, modes, kind):
    path = work_dir / "0000" / "temp_1.bin"
    put(kind, path, other / "file")
    result = run_main(modes, file_count=2)
    assert iotest_mod.total_failed_ops(result) == 0
    assert_untouched(other)
    assert_own(path, 1024)
    assert_own(work_dir / "0000" / "temp_2.bin", 1024)


@pytest.mark.parametrize("modes", [["write"], ["read"]])
def test_a_pipe_in_the_place_of_a_test_file_is_replaced(run_main, iotest_mod, work_dir, modes):
    path = work_dir / "0000" / "temp_1.bin"
    path.parent.mkdir()
    os.mkfifo(str(path))
    result = run_main(modes)
    assert iotest_mod.total_failed_ops(result) == 0
    assert_own(path, 1024)


def test_a_rewrite_uses_the_file_that_is_there(run_main, work_dir):
    # as every version did: taking it away and making a new one would cost the sync figures of small files
    run_main(["write"], file_count=2, file_size=2048)
    files = [work_dir / "0000" / name for name in ("temp_1.bin", "temp_2.bin")]
    before = [p.stat().st_ino for p in files]
    run_main(["write"], file_count=2, zeros=False)
    assert [p.stat().st_ino for p in files] == before
    for path in files:
        assert_own(path, 1024)


@pytest.mark.parametrize("kind", ["symlink", "hard link", "dangling symlink"])
def test_a_comprehensive_and_a_simultaneous_run_make_files_of_their_own(run_main, iotest_mod, work_dir, other, kind):
    put(kind, work_dir / "0000" / "temp_1.bin", other / "file")
    put(kind, work_dir / "0000" / "temp_1.bin.moved", other / "file")
    for name in ("read_1.bin", "write_1.bin"):
        put(kind, work_dir / ".iotest_simul_t" / "worker_0000" / name, other / "file")
    result = run_main(["comprehensive", "simultaneous"], process_count=2, simultaneous_run_id="t")
    assert iotest_mod.total_failed_ops(result) == 0
    assert_untouched(other)


@pytest.mark.parametrize("modes,key", [(["write"], "write"), (["read"], "layout"), (["random"], "layout"), (["index"], "index"),
                                       (["comprehensive"], "write"), (["meta"], "meta_create")])
def test_a_workers_folder_is_never_a_link_to_another(run_main, iotest_mod, work_dir, other, modes, key):
    # its operations fail; the other workers' do not
    (work_dir / "0000").symlink_to(other)
    result = run_main(modes, process_count=2, file_count=2, cleanup=True)
    assert_untouched(other)
    assert result["failedOps"][key] == ["worker process exited with code 1 before reporting results"] * 2


def test_the_tree_of_a_simultaneous_run_is_never_a_link_to_another(run_main, iotest_mod, work_dir, other):
    (work_dir / ".iotest_simul_t").symlink_to(other)
    result = run_main(["simultaneous"], process_count=2, simultaneous_run_id="t")
    assert_untouched(other)
    assert len(result["failedOps"]["layout"]) == 2


def test_leftovers_are_removed_from_the_run_s_own_folders_only(iotest_mod, work_dir, tmp_path):
    away = tmp_path / "away"
    (away / "meta").mkdir(parents=True)
    names = ["temp_1.bin", "temp_1.bin.moved", "meta/meta_1"]
    for name in names:
        (away / name).write_bytes(b"x")
    (work_dir / "0000").symlink_to(away)
    (work_dir / "0001").mkdir()
    (work_dir / "0001" / "meta").symlink_to(away / "meta")
    iotest_mod.cleanup_worker_files([str(work_dir)], 2, 1)
    iotest_mod.cleanup_meta_dirs([str(work_dir)], 2)
    assert all((away / name).exists() for name in names)


def test_the_result_files_are_files_of_their_own(run_main, work_dir, other, rec_tl):
    run_main(["write"], tl=rec_tl, no_report=False, timeline=True)
    reports = list(work_dir.glob("iotest_*"))
    assert len(reports) == 3
    for path in reports:
        path.unlink()
        path.symlink_to(other / "file")
    # the same names: rec_tl's date does not change
    result = run_main(["write"], tl=rec_tl, no_report=False, timeline=True)
    assert result["report_errors"] == []
    assert_untouched(other)
    assert sorted(work_dir.glob("iotest_*")) == sorted(reports)
    for path in reports:
        assert_own(path, path.stat().st_size)


def test_the_json_path_is_the_users_and_may_be_a_link(run_main, work_dir, tmp_path, rec_tl):
    target = tmp_path / "real.json"
    target.write_text("old")
    link = tmp_path / "link.json"
    link.symlink_to(target)
    run_main(["write"], tl=rec_tl, json_path=str(link))
    assert link.is_symlink() and target.read_text().startswith("{")


def test_the_directory_itself_may_be_a_link(run_main, iotest_mod, tmp_path):
    # -d is the user's word
    (tmp_path / "real").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "real")
    result = run_main(["write", "read", "simultaneous", "meta"], directory=str(tmp_path / "link"), process_count=2)
    assert iotest_mod.total_failed_ops(result) == 0
    assert len(list((tmp_path / "real").rglob("temp_1.bin"))) == 2


@pytest.mark.skipif(not hasattr(os, "O_PATH") or not hasattr(os, "geteuid") or os.geteuid() != 0, reason="needs O_PATH, and root to become another user")
def test_a_directory_that_may_be_written_but_not_listed_will_do():
    def run_as_nobody(args):
        def become():
            os.setgid(65534)
            os.setuid(65534)

        return subprocess.run([sys.executable, *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              universal_newlines=True, check=False, preexec_fn=become)

    if run_as_nobody([str(MODULE), "-V"]).returncode != 0:
        pytest.skip("another user cannot read iotest.py here")
    # a shared scratch directory; pytest's own temporary directories let no other user in
    shared = Path(tempfile.mkdtemp())
    try:
        shared.chmod(0o1733)
        proc = run_as_nobody([str(MODULE), "-fs", "1k", "-fc", "1", "-pc", "2", "-d", str(shared), "-nl", "-nr", "-z", "-bt", "1",
                              "-cl", "write", "read", "s"])
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert list(shared.iterdir()) == []
    finally:
        shutil.rmtree(str(shared))
