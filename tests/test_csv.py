import csv
import time

import pytest


def test_csv_keeps_every_sample_when_columns_differ(run_main, work_dir, rec_tl):
    # simultaneous with 3 processes = 1 writer + 2 readers -> 2 write samples, 4 read samples
    run_main(["simultaneous"], process_count=3, file_count=2, tl=rec_tl, no_report=False)
    (csv_path,) = [p for p in work_dir.glob("iotest_*.csv") if not p.name.endswith("_ops.csv")]
    with csv_path.open(newline="") as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["write_time", "read_time"]
    data = rows[1:]
    assert len(data) == 4
    assert [row[1] != "" for row in data] == [True, True, True, True]
    assert [row[0] != "" for row in data] == [True, True, False, False]


@pytest.mark.patches_workers
def test_the_rows_of_the_csv_follow_the_workers_numbers(run_main, iotest_mod, work_dir, monkeypatch):
    # not the order in which they are done: here the last one is first
    def worker(file_count, file_size, directory, mode, counter, *args):
        time.sleep(0.3 * (2 - int(counter)))
        return iotest_mod.results_record([int(counter) + 1.0], ended=1.0), None, None

    monkeypatch.setattr(iotest_mod, "worker", worker)
    run_main(["write"], process_count=3, no_report=False)
    (csv_path,) = work_dir.glob("iotest_*.csv")
    assert csv_path.read_text().splitlines() == ["write_time", "1.0", "2.0", "3.0"]
