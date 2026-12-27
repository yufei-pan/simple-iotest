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

DIED = "worker process exited with code 1 before reporting results"


@pytest.fixture
def other(tmp_path):
    """A folder that is none of the run's, with a file in it."""
    folder = tmp_path / "other"
    folder.mkdir()
    (folder / "file").write_bytes(b"not a test file")
    return folder


@pytest.fixture
def away(tmp_path):
    """A folder that is none of the run's, with everything in it that a worker with 2 files uses."""
    folder = tmp_path / "away"
    (folder / "meta").mkdir(parents=True)
    for name in ("temp_1.bin", "temp_2.bin", "temp_1.bin.moved", "meta/meta_1", "meta/meta_2"):
        (folder / name).write_bytes(b"x" * 1024)
    return folder


def contents(folder):
    return {str(p.relative_to(folder)): p.read_bytes() if p.is_file() else None for p in folder.rglob("*")}


@pytest.fixture
def somebody_elses_link(iotest_mod, monkeypatch):
    """Makes a link that neither the user who runs iotest nor root made: root gives it away, and anybody else's run takes
    it for another user's (its workers too when they are forked, so these tests are marked patches_workers)."""
    def _make(link, target):
        # these tests may run under sudo themselves
        monkeypatch.delenv("SUDO_UID", raising=False)
        link.symlink_to(target)
        if os.geteuid() == 0:
            os.lchown(str(link), 65534, 65534)
        else:
            owner = os.lstat(str(link)).st_uid
            monkeypatch.setattr(iotest_mod.os, "geteuid", lambda: owner + 1)

    return _make


@pytest.fixture(params=["held open", "by its name"])
def how_a_link_is_looked_at(request, iotest_mod, monkeypatch):
    """Linux holds a link open to look at whose it is; macOS, which has no O_PATH, looks at it by its name. Linux can do
    both, so there these tests run both ways."""
    if request.param == "by its name":
        monkeypatch.delattr(os, "O_PATH", raising=False)
        monkeypatch.setattr(iotest_mod.WorkFolder, "flags", getattr(os, "O_SEARCH", os.O_RDONLY) | os.O_DIRECTORY)
    elif not hasattr(os, "O_PATH"):
        pytest.skip("no O_PATH here")


def put(kind, path, target):
    path.parent.mkdir(parents=True, exist_ok=True)
    if kind == "symlink":
        path.symlink_to(target)
    elif kind == "hard link":
        os.link(str(target), str(path))
    elif kind == "pipe":
        os.mkfifo(str(path))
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
def test_a_pipe_in_the_place_of_a_test_file_is_replaced(run_main, iotest_mod, work_dir, other, modes):
    path = work_dir / "0000" / "temp_1.bin"
    put("pipe", path, other)
    result = run_main(modes)
    assert iotest_mod.total_failed_ops(result) == 0
    assert_own(path, 1024)


def test_a_rewrite_uses_the_file_that_is_there(run_main, work_dir):
    # as every version did: taking it away and making a new one would cost the sync figures of small files
    run_main(["write"], file_count=2, file_size=2048)
    files = [work_dir / "0000" / name for name in ("temp_1.bin", "temp_2.bin")]
    # held open, so that a new file cannot get the number of one that was taken away
    held = [p.open("rb") for p in files]
    try:
        run_main(["write"], file_count=2, zeros=False)
        assert [p.stat().st_ino for p in files] == [os.fstat(f.fileno()).st_ino for f in held]
    finally:
        for f in held:
            f.close()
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


@pytest.mark.parametrize("modes,relative", [(["write", "read"], False), (["write"], True), (["random"], False), (["index"], False),
                                            (["comprehensive"], False), (["meta"], False)])
def test_a_workers_folder_may_be_a_link_of_the_users_own(run_main, iotest_mod, work_dir, tmp_path, modes, relative):
    # say, to have the workers on several disks. Every pass, the hint and -cl follow it, and the link itself stays
    disk = tmp_path / "disk"
    disk.mkdir()
    link = work_dir / "0000"
    link.symlink_to(os.path.relpath(str(disk), str(work_dir)) if relative else str(disk))
    result = run_main(modes, process_count=2, file_count=2)
    assert iotest_mod.total_failed_ops(result) == 0
    if modes[0] in ("write", "random"):
        assert sorted(p.name for p in disk.iterdir()) == ["temp_1.bin", "temp_2.bin"]
        assert "Left 4 test files" in iotest_mod.leftover_hint([str(work_dir)], 2, 2)
    result = run_main(modes, process_count=2, file_count=2, cleanup=True)
    assert iotest_mod.total_failed_ops(result) == 0
    assert list(disk.iterdir()) == []
    assert [p.name for p in work_dir.iterdir()] == ["0000"] and link.is_symlink()


@pytest.mark.patches_workers
@pytest.mark.parametrize("modes,file_size,keys", [
    (["write"], 1024, ["write"]),
    # the files are there at the size asked for: nothing is laid out before the pass
    (["read"], 1024, ["read"]),
    (["random"], 1024, ["random"]),
    (["read"], 512, ["layout"]),
    (["index"], 1024, ["index"]),
    (["comprehensive"], 1024, ["write", "move", "stat", "read"]),
    (["meta"], 1024, ["meta_create", "meta_stat", "meta_unlink"]),
])
def test_a_workers_folder_that_is_somebody_elses_link_is_refused(run_main, iotest_mod, work_dir, away, somebody_elses_link,
                                                                 modes, file_size, keys):
    # by every pass: its operations fail, the other worker's do not
    somebody_elses_link(work_dir / "0000", away)
    before = contents(away)
    result = run_main(modes, process_count=2, file_count=2, file_size=file_size, cleanup=True)
    assert contents(away) == before
    assert {key: errors for key, errors in result["failedOps"].items() if errors} == {key: [DIED] * 2 for key in keys}


@pytest.mark.patches_workers
def test_a_meta_folder_that_is_somebody_elses_link_is_refused(run_main, work_dir, away, somebody_elses_link):
    (work_dir / "0000").mkdir()
    somebody_elses_link(work_dir / "0000" / "meta", away / "meta")
    before = contents(away)
    result = run_main(["meta"], process_count=2, file_count=2)
    assert contents(away) == before
    assert result["failedOps"] == {key: [DIED] * 2 for key in ("meta_create", "meta_stat", "meta_unlink")}


@pytest.mark.patches_workers
def test_the_tree_of_a_simultaneous_run_is_never_somebody_elses(run_main, work_dir, other, somebody_elses_link):
    somebody_elses_link(work_dir / ".iotest_simul_t", other)
    result = run_main(["simultaneous"], process_count=4, simultaneous_run_id="t")
    assert_untouched(other)
    assert result["failedOps"] == {"layout": [DIED] * 2}


@pytest.mark.patches_workers
@pytest.mark.usefixtures("how_a_link_is_looked_at")
def test_leftovers_are_removed_from_the_run_s_own_folders_only(iotest_mod, work_dir, tmp_path, away, somebody_elses_link):
    empty = tmp_path / "empty"
    (empty / "meta").mkdir(parents=True)
    somebody_elses_link(work_dir / "0000", away)
    (work_dir / "0001").mkdir()
    somebody_elses_link(work_dir / "0001" / "meta", away / "meta")
    somebody_elses_link(work_dir / "0002", empty)
    before = contents(away)
    iotest_mod.cleanup_worker_files([str(work_dir)], 3, 2)
    iotest_mod.cleanup_meta_dirs([str(work_dir)], 3)
    assert contents(away) == before
    assert (empty / "meta").is_dir()
    # what is not the run's is not counted as its files either
    assert iotest_mod.leftover_hint([str(work_dir)], 3, 2) is None


def why_refused(iotest_mod, work_dir, link):
    with pytest.raises(OSError) as refused:
        iotest_mod.WorkFolder(str(work_dir), str(link))
    assert refused.value.filename == str(link)
    # the way out that always works
    assert refused.value.strerror.endswith(" Give its target with -d instead")
    return refused.value.strerror


@pytest.mark.patches_workers
@pytest.mark.usefixtures("how_a_link_is_looked_at")
def test_a_refused_link_says_whose_it_is_and_what_to_do(iotest_mod, work_dir, away, somebody_elses_link):
    link = work_dir / "0000"
    somebody_elses_link(link, away)
    said = why_refused(iotest_mod, work_dir, link)
    assert said.startswith(f"0000 is a link that belongs to uid {os.lstat(str(link)).st_uid} and is not followed when "
                           f"uid {iotest_mod.os.geteuid()} runs iotest.")


@pytest.mark.usefixtures("how_a_link_is_looked_at")
def test_a_link_with_a_second_name_is_refused(iotest_mod, work_dir, away):
    # one of the user's own may have got it from anybody
    link = work_dir / "0000"
    (work_dir / "mine").symlink_to(away)
    try:
        os.link(str(work_dir / "mine"), str(link), follow_symlinks=False)
    except OSError as e:
        pytest.skip(f"a link gets no second name here: {e}")
    assert why_refused(iotest_mod, work_dir, link).startswith("0000 is a link with a second name, which is not followed.")


@pytest.mark.usefixtures("how_a_link_is_looked_at")
def test_the_users_own_link_is_followed_and_a_file_is_no_link(iotest_mod, work_dir, away):
    (work_dir / "0000").symlink_to(away)
    with iotest_mod.WorkFolder(str(work_dir), str(work_dir / "0000" / "meta")) as folder:
        assert sorted(folder.names()) == ["meta_1", "meta_2"]
    (work_dir / "0001").write_text("")
    with pytest.raises(NotADirectoryError):
        iotest_mod.WorkFolder(str(work_dir), str(work_dir / "0001"))


@pytest.mark.usefixtures("how_a_link_is_looked_at")
def test_under_sudo_the_link_of_its_caller_is_followed(iotest_mod, work_dir, away, monkeypatch):
    link = work_dir / "0000"
    link.symlink_to(away)
    if os.geteuid() == 0:
        os.lchown(str(link), 65534, 65534)
    owner = os.lstat(str(link)).st_uid

    # as root, and as another user (sudo -u)
    for as_uid in (0, owner + 1):
        monkeypatch.setattr(iotest_mod.os, "geteuid", lambda uid=as_uid: uid)
        monkeypatch.setenv("SUDO_UID", str(owner))
        with iotest_mod.WorkFolder(str(work_dir), str(link)) as folder:
            assert "temp_1.bin" in folder.names()
        # nobody else's, and not when it is no number
        for sudo_uid in (str(owner + 1), "", f"{owner}x", f"-{owner}"):
            monkeypatch.setenv("SUDO_UID", sudo_uid)
            assert f"is not followed when uid {as_uid} runs iotest." in why_refused(iotest_mod, work_dir, link)


@pytest.mark.usefixtures("how_a_link_is_looked_at")
@pytest.mark.skipif(getattr(os, "geteuid", lambda: 0)() != 0, reason="only root makes a link of root's")
def test_a_link_of_roots_is_followed_whoever_runs_iotest(iotest_mod, work_dir, away, monkeypatch):
    (work_dir / "0000").symlink_to(away)
    monkeypatch.setattr(iotest_mod.os, "geteuid", lambda: 65534)
    with iotest_mod.WorkFolder(str(work_dir), str(work_dir / "0000")) as folder:
        assert "temp_1.bin" in folder.names()


@pytest.mark.parametrize("kind", ["symlink", "hard link", "pipe"])
def test_the_result_files_are_files_of_their_own(run_main, work_dir, other, rec_tl, kind):
    run_main(["write"], tl=rec_tl, no_report=False, timeline=True)
    reports = list(work_dir.glob("iotest_*"))
    assert len(reports) == 3
    for path in reports:
        path.unlink()
        put(kind, path, other / "file")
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


@pytest.mark.skipif(not hasattr(os, "O_PATH") and not hasattr(os, "O_SEARCH"), reason="no way to open a folder that cannot be listed")
def test_a_directory_that_may_be_written_but_not_listed_will_do():
    # a shared scratch directory. Root may list any, so there the run is another user's
    def become():
        os.setgid(65534)
        os.setuid(65534)

    def run(args):
        try:
            return subprocess.run([sys.executable, *args], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True,
                                  check=False, preexec_fn=become if os.geteuid() == 0 else None)
        except (OSError, subprocess.SubprocessError) as e:
            pytest.skip(f"no run as another user here: {e}")

    if run([str(MODULE), "-V"]).returncode != 0:
        pytest.skip("another user cannot read iotest.py here")
    # neither pytest's own temporary directories nor a private $TMPDIR let another user in
    shared = Path(tempfile.mkdtemp(dir="/tmp"))
    try:
        shared.chmod(0o333)
        proc = run([str(MODULE), "-fs", "1k", "-fc", "1", "-pc", "2", "-d", str(shared), "-nl", "-nr", "-z", "-bt", "1",
                    "-cl", "write", "read", "s"])
        shared.chmod(0o755)
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert list(shared.iterdir()) == []
    finally:
        shutil.rmtree(str(shared))
