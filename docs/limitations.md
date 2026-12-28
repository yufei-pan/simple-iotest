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

### On ZFS the memory check counts the memory that ZFS keeps as a cache (the ARC) as used
- Kind: deferred
- What the operator sees: where the ARC fills most of the memory, fewer processes than `-pc`, with a message, or the 15-second warning, though they would fit. 3.73.0 does the same. Way out: a smaller ARC for the time of the run (`zfs_arc_max`).
- Why: Linux's MemAvailable leaves the ARC out, and how fast it shrinks under many workers has not been measured.
- Revisit when: the next version: count `size` minus `c_min` of `/proc/spl/kstat/zfs/arcstats`, once it was tried on a machine with a full ARC.

### Where a run just fits a container's memory limit, a process can still be killed
- Kind: deferred
- What the operator sees: in a container of 400 MB without swap `-fs 20m -fc 1 -pc 30 write` runs 11 processes, and in about one run of three one of them is killed (exit 1, `-9`). 3.74.0 does the same.
- Way out: a smaller `-pc`.
- Why: what else fills the memory for a moment there has not been looked at.
- Revisit when: the next version: measure what a process takes at its peak under such a limit.
- Noted: 2026-12-28, found by the last reading of 3.75.0.
