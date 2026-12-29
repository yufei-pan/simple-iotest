# Lessons: full entries

Why this project's APIs, formats and agreed behaviours had to change. `lessons.md` has one line per
entry: read that first, and look entries up here by date and name rather than reading this whole. New
entries go last, in the same commit as the change:

```markdown
## YYYY-MM-DD <short name>
- Changed: ...
- Why we had to change: ...
- Original design was wrong because: ...
- Lesson: ...
```

## 2026-12-25 iotest 3.73.0: whoever does the work says when it was done
- Changed: the wall time behind the sync figures (`bytes_per_s_sync`, `iops_sync` and `io_time_pct` in the JSON, `totalTime` in what `run_iotest()` returns) runs to the end of the last worker's last operation, by the workers' own records, and in `simultaneous` each role has its own. A pass whose workers all died has no `totalTime`. The fields are the same.
- Why we had to change: the main process took the time after `join()`. In `simultaneous` it joined the writers first, then the readers, so the readers' figures were over the longer of the two times, and `-rtpt` tuned on them. In every mode the time counted the workers' hand-over to the manager and their exit, which is most of a `meta` pass of 50 files a process.
- Original design was wrong because: "when I have seen them all end" was taken for "when they were done". The two are close for a long pass of one role, which is what it was written for; `simultaneous` (3.66.0) and `meta` (3.70) kept the clock and lost the condition.
- Lesson: whoever does the work says when it was done; the one that waits measures its own waiting.

## 2026-12-25 iotest 3.73.0: a timed pass does only what it is named after
- Changed: files that a `read` or `random` pass would not find are written by an untimed layout pass before it, as `simultaneous` already did; when one cannot be written, the pass is skipped and the failures are under the result key `layout`. Before, the worker wrote them inside the timed pass, and one it could not write was a failed `read` operation.
- Why we had to change: `iotest r` in a new directory, at another `-fs` or at a larger `-pc` than the write before it reported sync figures that counted the writes as reading. The only sign was a log line that the default (`-q`) suppresses.
- Original design was wrong because: it made the read work at any price, inside the thing it measured. Later versions built on it: a prediction of which worker would write in which pass, a second buffer in the memory estimate and content made ahead of the barrier, all of which went with it.
- Lesson: prepare before the clock starts, and do not measure when the preparation failed.

## 2026-12-25 iotest 3.73.0: a search ends on the best it saw, not on its last try
- Changed: `-wtpt` and `-rtpt` end (exit 0) on the setting with the fewest workers that reached the target. Before, an attempt that missed after one that had reached it (in `simultaneous` only when both of two targets missed), or the 20th attempt, ended the run with exit 1.
- Why we had to change: 36 processes moving 36 units, asked for 10.5, went to 10 (rounded down), missed, and exited 1 with "Overshot"; `simultaneous` moved one worker an attempt and from 36 processes ran out of attempts with the target met 20 times.
- Original design was wrong because: each of the three tuners decided on its last measurement alone, and only one of them remembered an earlier one, on one of its ways out. The tests stubbed fixed bandwidths, never one that follows the process count. The first cure rounded up and went down in proportion: right where each worker adds the same, but on storage that a few workers fill it crawled down a tenth at a time and stopped above them. The search now goes at least halfway down to the most workers that missed.
- Lesson: a search carries the best it saw to every way out, and is tested on models of what it searches: one that scales evenly, one that fills up, and noise.

## 2026-12-25 iotest 3.73.0: a check never mends what it finds before it has reported it
- Changed: with `--verify`, a `read` pass that comes first in a run writes nothing: a file that is missing or of another size is a failed read (exit 1). A `random` pass, and a `read` after `random` or `comprehensive`, lay out what they would not find, as without `--verify`: only a `read` that comes before them reports a lost or cut file. `iotest --verify read` in an empty directory now fails every read; it used to write the files and pass.
- Why we had to change: with one file cut to 500,000 bytes, one emptied and one deleted, `--verify r` reported 6 reads, none failed, exit 0, and all files whole again.
- Original design was wrong because: `--verify` (3.70) was added to a read that already wrote what it did not find, and its tests damaged files only in ways that kept their size.
- Lesson: a check does not repair before it reports; test it with the loss of a whole thing, not only with damage inside one.

## 2026-12-25 iotest 3.73.0: one process acts on a stop, and the others need no orderly end
- Changed: on Ctrl+C, SIGTERM and SIGHUP the main process ends its workers with SIGKILL (3.72.0 left them running on a SIGTERM to it) and then removes or counts their files. The workers and the manager process have the system's own action for SIGTERM and SIGHUP, and the main process makes, and so removes, the temporary folder that the manager's socket is in.
- Why we had to change: the first cure for the workers that went on gave every process of the run the same handler, which raised an exception once. Every review then found another stop that was lost, or a message that nobody should see: a signal that came right after a fork, an exception dropped in a hook that runs around a fork, a second signal whose handler had just been taken away, and a signal to the whole group that a worker's second thread took while its main thread slept on (42 of 200 runs hung on it).
- Original design was wrong because: it asked every process to end in order, though only the main process had anything to put in order: it knows every file that a worker can be at. Each mend added state to the workers (a flag, a check at the start, a rule for the second signal) for an order that nobody needed.
- Lesson: ask first who has to clean up. The others can then be ended by what they cannot miss, and the one that cleans up is the only one whose signals need care: a stop waits while it starts a process, and it never waits for a running worker without an end.

## 2026-12-27 iotest 3.74.0: what holds for the whole invocation is asked once, before its first write
- Changed: a tuning (`-wtpt`, `-rtpt`) checks memory and disk space and shows its warnings once, before anything is written, for the most processes that it can come to; its attempts and its final run are not checked again. A run of which even one process (two for `simultaneous`) needs more memory than the whole machine has, or than a container's or batch job's limit leaves, exits 1 instead of warning, waiting 15 seconds and going on.
- Why we had to change: with `simultaneous` a tuning started `-pc` minus 1 writing processes before the first memory check; without a final run (`-nr`, `-S`) it never said that the storage could deduplicate or answer from a cache; and an attempt whose processes had been cut gave the search rules of its own.
- Original design was wrong because: the checks were written into the run, when a run was the whole invocation. The tuners came later as callers of several runs, and what they did between the runs stood outside the run's checks, or needed a check of its own.
- Lesson: a question about the whole is asked where the whole begins, for the most it can come to, and its answer is handed to every part.

## 2026-12-27 iotest 3.74.0: an estimate of what a thing takes is held against the whole of it, measured
- Changed: the memory check counts 8 MiB for a worker beside its test data (24 MiB where Python spawns it, as on macOS), and the test files on a tmpfs; it compares them with what the limits of the control groups leave, and on macOS with what `vm_stat` shows as free, purgeable or file cache (no swap). More runs are cut to fewer processes, or refused. Test data is generated 1 MiB at a time instead of 16.
- Why we had to change: `iotest -fs 3g -pc 36` took a Mac with 16 GB down, because the check read `/proc/meminfo` alone and said nothing where there is none. Under a container's limit workers were killed after the check had passed. Measured, a default run without numpy took 49 MiB a worker beside its file of 30 MiB while it made its data.
- Original design was wrong because: it added up the buffers that the code names. What Python itself takes, and what the making of a buffer takes, no name stood for; and an unknown answer (no `/proc/meminfo`) was treated as "enough".
- Lesson: hold the estimate against the measured growth of the whole, on every platform that starts the thing another way; and take the limit that will be enforced, not the one that is easy to read.

## 2026-12-27 iotest 3.74.0: a result goes from whoever made it to whoever needs it, by a way of its own
- Changed: a worker's results come back through a pipe of its own, as what its function returns: `worker()` returns (its results record, by how much it was late, its timeline), `layout_worker()` the errors, `benchmarkGenSpeed()` the speed, and none of them takes a list to append to. The manager process (Python's `multiprocessing.Manager`) is gone. The CSV's rows and the first error of a report follow the workers' numbers, not the order in which they were done.
- Why we had to change: each cure of 3.73.0 for the manager was a rule more: a longer queue before Python 3.11, its folder made and removed by the main process, its own handling of a parent that dies. On a machine with no thread left the run still hung, as the manager answers each worker in a thread; and on Python 3.6 and 3.7 it stayed for good when the main process was killed.
- Original design was wrong because: a shared list was the shortest way to write "every worker adds its result", and it hid a server: a process, a socket, a protocol and a thread for each client. With 500 workers that was 380 threads and 0.9 seconds more a run.
- Lesson: hand a result over directly, one channel for each that makes one; a helper between them brings its own ways to fail, and its own end.

## 2026-12-27 iotest 3.74.0: asked to be quiet, a program still says why it failed
- Changed: with `-S` errors are printed to stderr: no free space, too little memory, failed operations with the first error, a result file that cannot be written, a target that no attempt reached. They still go to the log. Standard output is as before.
- Why we had to change: `iotest -S -nl` exited 1 without a word, on the console or in a log, and from a job script nobody could tell a full disk from a mistyped path.
- Original design was wrong because: `-S` was meant for the reports and progress of runs that go well, and was built as "print nothing"; the log was to hold the rest, and another option turns the log off.
- Lesson: decide for errors apart from everything else where they go, and let no combination of options close every way out.

## 2026-12-28 iotest 3.76.0: what a later run must know of an earlier one stands in what that one leaves
- Changed: where a run has room for fewer processes than its `-pc`, the tag at the start of each 512-byte block of a `-u` or `--verify` file holds how many have files, in the upper four bytes of its first field, the file's number, which were 0 in every file until then. A `--verify` that reads first takes it from the last worker's first file, looks for the files of that many processes and says so where they are fewer than `-pc`.
- Why we had to change: from 3.76.0 on a run that writes can have room for fewer processes than one that reads the same files. Without knowing how many wrote, the read called files missing that had never been written. Three mends inferred the number, from what a run that writes has room for now and from which files are left: the first left the files of a run with more memory unchecked, the second and the third passed over the last process's files when they were gone (exit 0).
- Original design was wrong because: it took "as many processes as `-pc`, or as fit" to be the same number for the write and the read, and nothing recorded it. A lost last file and one never written leave the same state behind, so no rule on that state can be right for both.
- Lesson: when a check compares two runs, the first one records what the second one needs, with the data itself. Before a new file or format, look for room that every released version wrote as 0 and none reads.
