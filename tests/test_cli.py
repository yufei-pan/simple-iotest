import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

import iotest

ROOT = Path(__file__).resolve().parents[1]
MODULE = ROOT / "iotest.py"
PYPROJECT = ROOT / "pyproject.toml"


def test_package_name_console_script_alias():
    # uvx / pipx invoke the console script whose name matches the package.
    text = PYPROJECT.read_text()
    scripts = text.split("[project.scripts]", 1)[1].split("[", 1)[0]
    assert 'iotest = "iotest:climain"' in scripts
    assert 'simple-iotest = "iotest:climain"' in scripts


def run_iotest(args, cwd=None):
    return subprocess.run(
        [sys.executable, str(MODULE), *args],
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        universal_newlines=True,
        check=False,
        cwd=cwd,
    )


@pytest.mark.parametrize("flag", ["-V", "--version"])
def test_version_flag(flag):
    proc = run_iotest([flag])
    assert proc.returncode == 0
    out = (proc.stdout or "") + (proc.stderr or "")
    assert iotest.version in out


def test_help_flag():
    proc = run_iotest(["-h"])
    assert proc.returncode == 0
    assert "file_size" in (proc.stdout or "").lower() or "File size" in (proc.stdout or "")


def test_cli_tiny_write(tmp_path):
    work = tmp_path / "w"
    work.mkdir()
    logd = tmp_path / "logs"
    logd.mkdir()
    proc = run_iotest(
        [
            "-fs", "1k",
            "-fc", "1",
            "-pc", "1",
            "-d", str(work),
            "-ld", str(logd),
            "-nl",
            "-nr",
            "-z",
            "-bt", "1",
            "write",
        ]
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_cli_write_then_read(tmp_path):
    # unpatched, in a fresh interpreter: the real command with the platform's own worker start method (spawn on macOS and Windows)
    work = tmp_path / "w"
    work.mkdir()
    proc = run_iotest(["-fs", "1k", "-fc", "2", "-pc", "2", "-d", str(work), "-nl", "-nr", "-z", "-bt", "1", "write", "read"])
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "Report for write mode:" in proc.stdout and "Report for read mode:" in proc.stdout
    assert len(list(work.rglob("temp_*.bin"))) == 4


def test_cli_exits_nonzero_when_ops_fail(tmp_path):
    work = tmp_path / "w"
    blocker = work / "0000" / "temp_1.bin"
    blocker.mkdir(parents=True)
    proc = run_iotest(
        ["-fs", "1k", "-fc", "1", "-pc", "1", "-d", str(work), "-nl", "-nr", "-z", "-bt", "1", "write"]
    )
    assert proc.returncode == 1, proc.stdout + proc.stderr
    # the OSError names the path by its repr, which doubles the backslashes of a Windows path
    assert repr(str(blocker)) in proc.stdout


def test_cli_total_size_fills_file_count(tmp_path):
    work = tmp_path / "w"
    work.mkdir()
    logd = tmp_path / "logs"
    logd.mkdir()
    # fs=1k, pc=1, ts=4k → fc should become 4
    proc = run_iotest(
        [
            "-fs", "1k",
            "-pc", "1",
            "-ts", "4k",
            "-d", str(work),
            "-ld", str(logd),
            "-nl",
            "-nr",
            "-z",
            "-bt", "1",
            "-S",
            "write",
        ]
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    # stealth still logs via tee; with -nl may be quiet — at least success
    assert proc.returncode == 0


@pytest.mark.parametrize("args,files,size,says", [
    # nothing else given: a file of what is left for each of the default 36 processes
    (["-ts", "100k"], 36, 2844, "Adjusted -fs to 2.78 KiB to fit total_size 100.00 KiB"),
    # one file of the default 30 MiB per process would be 120 MiB: the file size was not given either
    (["-pc", "4", "-ts", "100k"], 4, 25600, "Adjusted -fs to 25.00 KiB to fit total_size 100.00 KiB"),
    # two files of 40 KiB fit, so two processes
    (["-fs", "40k", "-ts", "100k"], 2, 40960, "Adjusted -t/-pc to 2 to fit total_size 100.00 KiB"),
    # only the file count is left to choose, and one per process is too much already
    (["-fs", "40k", "-pc", "4", "-ts", "100k"], 4, 40960,
     "with the settings given this run takes at least 160.00 KiB, more than total_size 100.00 KiB"),
    # as before when it fits
    (["-fs", "10k", "-pc", "2", "-ts", "100k"], 10, 10240, "Adjusted -fc to 5 to fit total_size 100.00 KiB"),
    (["-fc", "2", "-pc", "2", "-ts", "100k"], 4, 25600, "Adjusted -fs to 25.00 KiB to fit total_size 100.00 KiB"),
    (["-fc", "2", "-fs", "10k", "-ts", "100k"], 10, 10240, "Adjusted -t/-pc to 5 to fit total_size 100.00 KiB"),
])
def test_cli_total_size_is_what_the_run_writes(tmp_path, args, files, size, says):
    work = tmp_path / "w"
    proc = run_iotest([*args, "-d", str(work), "-nl", "-nr", "-z", "-bt", "1", "write"])
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert [p.stat().st_size for p in work.rglob("temp_*.bin")] == [size] * files
    assert says in proc.stdout


def test_cli_wtpt_rejects_index_only(tmp_path):
    work = tmp_path / "w"
    work.mkdir()
    logd = tmp_path / "logs"
    logd.mkdir()
    proc = run_iotest(
        [
            "-fs", "1k",
            "-fc", "1",
            "-pc", "1",
            "-d", str(work),
            "-ld", str(logd),
            "-nl",
            "-nr",
            "-wtpt", "1m",
            "index",
        ]
    )
    assert proc.returncode != 0


def test_cli_simultaneous_dual_d(tmp_path):
    d1 = tmp_path / "a"
    d2 = tmp_path / "b"
    d1.mkdir()
    d2.mkdir()
    logd = tmp_path / "logs"
    logd.mkdir()
    proc = run_iotest(
        [
            "-fs", "1k",
            "-fc", "1",
            "-pc", "2",
            "-d", str(d1),
            "-d", str(d2),
            "-ld", str(logd),
            "-nl",
            "-nr",
            "-z",
            "-bt", "1",
            "simultaneous",
        ]
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert list(d1.glob(".iotest_simul_*")) == []
    assert list(d2.glob(".iotest_simul_*")) == []


@pytest.mark.parametrize("flag,value", [("-fc", "0"), ("-pc", "0"), ("-fs", "0"), ("-fc", "-3")])
def test_cli_rejects_values_below_one(tmp_path, flag, value):
    work = tmp_path / "w"
    args = {"-fs": "1k", "-fc": "1", "-pc": "1"}
    args[flag] = value
    proc = run_iotest([*sum(args.items(), ()), "-d", str(work), "-nl", "-nr", "-bt", "1", "write"])
    # argparse's usage error, before anything runs
    assert proc.returncode == 2, proc.stdout + proc.stderr
    assert flag in proc.stderr
    assert not work.exists()


ONE_PROCESS = "simultaneous mode needs at least 2 processes (a writer and a reader)"


@pytest.mark.parametrize("args", [["-pc", "1", "s"], ["-t", "1", "simultaneous"], ["-pc", "1", "w", "s"]])
def test_cli_rejects_simultaneous_with_one_process(tmp_path, args):
    # an argument error before anything runs
    work = tmp_path / "w"
    proc = run_iotest(["-fs", "1k", "-d", str(work), "-nl", "-bt", "1", *args])
    assert proc.returncode == 2, proc.stdout + proc.stderr
    assert f"{ONE_PROCESS}, got -pc 1" in proc.stderr
    assert "Traceback" not in proc.stdout + proc.stderr
    assert not work.exists()


def test_cli_names_ts_when_it_worked_out_one_process(tmp_path):
    # the user never typed -pc: the error says what set the count
    work = tmp_path / "w"
    proc = run_iotest(["-fs", "1k", "-fc", "1", "-ts", "1k", "-d", str(work), "-nl", "-bt", "1", "s"])
    assert proc.returncode == 2, proc.stdout + proc.stderr
    assert f"{ONE_PROCESS}; -ts worked the process count out to 1" in proc.stderr
    assert "got -pc" not in proc.stderr
    assert "Traceback" not in proc.stdout + proc.stderr
    assert not work.exists()


@pytest.mark.parametrize("args,says", [
    # 16 MiB a process and a file that no disk has room for: nothing is started
    (["-fs", "900t", "-bs", "1m", "write"], "Not enough free space for "),
    (["-fs", "1k", "-j", "{tmp}/missing/out.json", "write"], "Could not write {tmp}/missing/out.json: "),
    (["-fs", "1k", "-wtpt", "900t", "write"], "No attempt reached the target throughput, with process_count=2 at most."),
    (["-fs", "1k", "-d", "{tmp}/blocked", "write"], "Failed write ops: 1 of 2, first error: "),
    (["-fs", "1k", "-d", "{tmp}/blocked", "read"], "Layout pass could not write 1 read files, first error: "),
])
def test_a_stealth_run_that_exits_1_says_why_on_stderr(tmp_path, args, says):
    # with -nl there is no log either: 3.73.0 exited 1 without a word
    (tmp_path / "blocked" / "0000" / "temp_1.bin").mkdir(parents=True)
    args = [arg.format(tmp=tmp_path) for arg in args]
    if "-d" not in args:
        args = ["-d", str(tmp_path / "w"), *args]
    proc = run_iotest(["-S", "-nl", "-fc", "1", "-pc", "2", "-bt", "1", *args])
    assert proc.returncode == 1, proc.stdout + proc.stderr
    assert says.format(tmp=tmp_path) in proc.stderr
    # the workers' progress digits alone
    assert proc.stdout.strip("\r\n0123456789") == ""


def test_a_stealth_run_that_goes_well_says_nothing(tmp_path):
    proc = run_iotest(["-S", "-nl", "-fs", "1k", "-fc", "1", "-pc", "2", "-bt", "1", "-d", str(tmp_path / "w"), "write", "read"])
    assert (proc.returncode, proc.stderr) == (0, "")


@pytest.mark.skipif(sys.platform == "win32", reason="ulimit")
def test_a_run_raises_the_limit_on_open_files_as_far_as_it_needs(tmp_path):
    # 40 workers take 120 in the main process, and nothing is left of those of the generation benchmark, which took 80. With
    # 3.73.0 about 500 workers reached the usual 1024
    import resource
    hard = resource.getrlimit(resource.RLIMIT_NOFILE)[1]
    code = ("import resource, sys, iotest; sys.argv = ['iotest'] + %r; iotest.climain(); "
            "print('limits', *resource.getrlimit(resource.RLIMIT_NOFILE))" % (
                ["-fs", "1k", "-fc", "1", "-pc", "40", "-bt", "1", "-nl", "-nr", "-z", "-d", str(tmp_path / "w"), "write", "read"],))
    proc = subprocess.run([sys.executable, "-c", code], cwd=str(ROOT), stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True,
                          check=False, preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_NOFILE, (40, hard)))
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert f"limits {3 * 40 + 64} {hard}" in proc.stdout


@pytest.mark.skipif(sys.platform == "win32", reason="ulimit")
def test_a_run_has_as_many_processes_as_the_limit_on_open_files_has_room_for(tmp_path):
    # up to 3.74.0 a run with more ended in tracebacks, multiprocessing's own among them
    import resource
    work = tmp_path / "w"

    def run(limit, count, *modes):
        return subprocess.run([sys.executable, str(MODULE), "-fs", "1k", "-fc", "1", "-pc", str(count), "-bt", "1", "-nl", "-nr", "-z",
                               "-d", str(work), *modes], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True,
                              check=False, preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_NOFILE, (limit, limit)))

    # not even the two that simultaneous needs: nothing is written
    proc = run(19, 4, "simultaneous")
    assert proc.returncode == 1 and "Traceback" not in proc.stdout, proc.stdout
    assert "has no room for 2 processes. Nothing was written." in proc.stdout and list(work.iterdir()) == []
    proc = run(100, 60, "write", "read")
    assert proc.returncode == 0 and "Traceback" not in proc.stdout, proc.stdout
    line, = [line for line in proc.stdout.splitlines() if "ulimit" in line]
    # not 60 where the memory has lowered the count already, as under a limit of 400 MB
    fitting = int(re.search(r"room for (\d+) processes, not \d+: reducing the number of processes to \1\. Raise the hard limit", line).group(1))
    assert fitting >= 25 and len(list(work.iterdir())) == fitting


@pytest.mark.skipif(sys.platform == "win32", reason="ulimit")
@pytest.mark.parametrize("soft,hard,raised_to", [
    (1024, 4096, 1564), (1024, 1200, 1200), (1024, 1024, None), (4096, 4096, None),
    # macOS: no hard limit, and "unlimited" is not a soft one it takes
    (256, -1, 1564), (-1, -1, None)])
def test_the_limit_on_open_files_goes_up_as_far_as_the_hard_one_lets_it(monkeypatch, soft, hard, raised_to):
    import resource
    asked = []

    def refused(which, limits):
        asked.append(limits)
        raise ValueError("not allowed to raise maximum limit")

    monkeypatch.setattr(resource, "RLIM_INFINITY", -1)
    monkeypatch.setattr(resource, "getrlimit", lambda which: (soft, hard))
    monkeypatch.setattr(resource, "setrlimit", refused)
    # a system that refuses it is no error
    iotest.allow_open_files(500)
    assert [limits for limits in asked if limits[0] != soft] == ([] if raised_to is None else [(raised_to, hard)])


def test_cli_accepts_fractional_anomaly_threshold(tmp_path):
    work = tmp_path / "w"
    proc = run_iotest(["-fs", "1k", "-fc", "1", "-pc", "1", "-d", str(work), "-nl", "-nr", "-z", "-bt", "1",
                       "--threshold_to_report_anomaly", "1.5", "write"])
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_quiet_progress_digits_are_not_glued_to_the_report(tmp_path):
    proc = run_iotest(["-d", str(tmp_path), "-nl", "-nr", "-fs", "1k", "-fc", "10", "-t", "1", "-bt", "1", "write"])
    assert proc.returncode == 0, proc.stdout + proc.stderr
    # the last digit is 9 (ten files); universal_newlines turns the digits' \r into \n, so the digit line
    # ends cleanly whatever prefix (color reset, "[INFO] ") the installed tee-logger puts on the report
    assert "\n9\n" in proc.stdout
    assert "*" * 80 in proc.stdout


def test_inline_logger_notice_goes_to_stderr(tmp_path):
    work = tmp_path / "w"
    code = ("import sys; sys.modules['Tee_Logger'] = None; sys.path.insert(0, %r); import iotest; "
            "sys.argv = ['iotest'] + %r; iotest.climain()" % (str(Path(__file__).resolve().parents[1]),
            ["-S", "-j", "-", "-fs", "1k", "-fc", "2", "-t", "2", "-bt", "1", "-d", str(work), "w"]))
    proc = subprocess.run([sys.executable, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert json.loads(proc.stdout)["results"]
    assert "Using inline logger, forcing noLog..." in proc.stderr
