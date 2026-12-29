# Limitations

Approved known limitations and deferrals. Reviewers: read this first, and don't raise these again.

### On macOS a linked worker directory is looked at and then opened, in two steps
- Kind: known limitation
- What the operator sees: nothing. As on Linux, iotest follows the link when root or the user who runs iotest (or called `sudo`) made it. If the link is changed in the moment between the two steps, iotest works where the new one leads. 3.72.0 followed every link. Several `-d` in place of links avoid it.
- Why: Python on macOS cannot hold a link itself open, as it can on Linux.
- Revisit when: Python can do that on macOS, or somebody needs linked worker directories there in a `-d` that others can write in.
- Approved: 2026-12-25, chief's decisions C1362 and C1363 (not the user's words; the user may reverse them): links are followed on macOS as on Linux, and what is left is a known limitation. Undo: "follow another user's link on macOS too, with one warning line".

### Where the hard limit on open files is 1024, about 330 processes are the most
- Kind: known limitation
- What the operator sees: with a hard limit of 1024 open files (`ulimit -n 1024` in a script sets the soft and the hard one) a run of more than about 330 processes (500 on Python 3.6 and 3.7) runs that many, with one line that says so; 3.73.0 ran about 500 there. With the usual limits (1024 soft, more than that hard) 3.74.0 raises the soft one by itself. Way out: a higher hard limit.
- Why: each process sends its results through a pipe of its own, one open file more than before (3 in place of 2). That took out a helper process on which a run could hang; one pipe for all would need a lock that a killed process keeps.
- Revisit when: somebody runs more than 330 processes under such a limit.
- Approved: 2026-12-27, chief's decision C1626 (not the user's words). The user did not ask for it. Undo: "one pipe for all processes, with its lock, in a later version".

### On Python 3.6 a `-d` whose name is not valid text ends the run in a traceback
- Kind: known limitation
- What the operator sees: in a UTF-8 locale and without `-S`, a traceback and exit 1 before any test file is written. From Python 3.7 the name is printed escaped.
- Why: Python 3.6 cannot change how its stdout treats such text, and another stdout put in its place closes the first one's stream when it goes.
- Revisit when: never by itself: Python 3.6 is past its end.
- Approved: 2026-12-27, chief's decision C1626 (not the user's words). The user did not ask for it. Undo: "leave it a deferral".

### A test file larger than what a memory limit leaves can lose its process
- Kind: known limitation
- What the operator sees: under the memory limit of a container or a batch job, on a Linux with the multi-generational LRU on, a run whose one file is larger than what the limit leaves (`-fs 300m -bs 1m` at 200 MB) can lose its process (exit code -9; 9 of 10 runs with one writer, 6 of 10 with four). From 3.76.0 iotest says so in a line and goes on. Way out: a higher limit, or a smaller `-fs`.
- Why: the kernel kills a process at the limit sooner than it waits for the disk; it does the same to `dd`, and fewer processes do not help. To refuse such a run would refuse those that go through.
- Revisit when: kernels wait for the disk there.
- Approved: 2026-12-28, chief's decision C1767 (not the user's words). The user did not ask for it. Undo: "iotest refuses such a run".

### A `read` that has to write its files runs fewer processes at first
- Kind: deferred
- What the operator sees: under the memory limit of a container or a batch job, on a Linux with the multi-generational LRU on, a `read` whose files are not all there runs fewer processes than it does once they are. In a container of 400 MB, the same command with `-fs 20m -fc 1 -pc 30` ran 7, 10 and 11 processes in a new directory, and 10, 11 and 11 after a `write` with those options, which had run 7. `process_count` in the JSON says how many ran. Way out: `write` first, then give each `read` a `-pc` of that run's `process_count` (7 ran every time).
- Why: the read writes the files that are missing before it reads them, and those count against the limit while they wait for the disk, so each run finds more files there and has fewer to write.
- Revisit when: 3.77.0: lay the files out in turns of as many as fit.

### `--verify random` and then `--verify read` can count files that were never written
- Kind: deferred
- What the operator sees: under a memory limit that has not room for all of `-pc`, `--verify random` and then `--verify read` with the same options ends with files `missing` and exit 1: a process that reads takes less memory than one that writes and reads at random, so more of them run and look for files that the first run had none of (at 400 MB 4 or 5 wrote and 7 read; 3.75.0: 6 and 11). Way out: give the read a `-pc` of the first run's `process_count`.
- Why: nothing on the disk says how many processes wrote. To count such a read as the random run would hide the files of a last worker that are really gone.
- Revisit when: 3.77.0.
