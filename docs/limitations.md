# Limitations

Approved known limitations and deferrals. Reviewers: read this first, and don't raise these again.

### On macOS a linked worker directory is looked at and then opened, in two steps
- Kind: known limitation
- What the operator sees: nothing. As on Linux, iotest follows the link when root or the user who runs iotest (or called `sudo`) made it. If the link is changed in the moment between the two steps, iotest works where the new one leads. 3.72.0 followed every link. Several `-d` in place of links avoid it.
- Why: Python on macOS cannot hold a link itself open, as it can on Linux.
- Revisit when: Python can do that on macOS, or somebody needs linked worker directories there in a `-d` that others can write in.
- Approved: 2026-12-25, chief's decisions C1362 and C1363 (not the user's words; the user may reverse them): links are followed on macOS as on Linux, and what is left is a known limitation. Undo: "follow another user's link on macOS too, with one warning line".

### Where fsync does nothing, figures are those of memory
- Kind: deferred
- What the operator sees: on an overlay mounted `volatile` (the root of some containers), `write` figures, and the `read` figures of `comprehensive`, are far above what the disk does, with no warning.
- Why: the figures rest on fsync, and iotest does not look at mount options. A directory mounted into the container is not affected.
- Revisit when: the next version. Say so, as for a cache that iotest cannot drop.

### A tuned run without a final run shows no cache or dedup warning
- Kind: deferred
- What the operator sees: `-wtpt`/`-rtpt` with `-nr` or `-S`, and none of `-j`, `-tl` and `-addr`, does not say that reads can come from a cache, or that the storage may deduplicate, so that the figures it tuned on may be too good.
- Why: both warnings are left to the final run, and there is none.
- Revisit when: the next version. Print them once, before the first attempt.

### With `-bs`, one missing file counts for every process in the memory check
- Kind: deferred
- What the operator sees: a `read` run with `-bs` that has to write any of its files first is taken to need up to about 20 MiB more for every process. On a host short of memory it may warn and wait 15 seconds, or lower the process count, where the run would have fit.
- Why: the check has one figure for all processes, and only those whose files are missing write.
- Revisit when: the next version. Count the processes of the layout pass by themselves.

### Tuned `simultaneous` writes its read files before the memory check
- Kind: deferred
- What the operator sees: `-wtpt`/`-rtpt` with `simultaneous` and files too large for the memory starts `-pc` minus 1 writing processes with no warning. They may swap, and when one is killed the run exits 1. 3.72.0 does the same.
- Why: the tuner lays the files out before its first attempt, and the memory check is part of an attempt.
- Revisit when: the next version. Check once, before the layout.

### The memory check does not see the limit of a container or a batch job
- Kind: deferred
- What the operator sees: under a memory limit below what the host has free, there is no warning and no lower process count; workers are killed (`worker process exited with code -9`), and the run exits 1. 3.72.0 does the same.
- Why: the check reads `/proc/meminfo` only.
- Revisit when: the next version. Take the cgroup's limit into account.

### About 500 processes and more need a higher `ulimit -n` than 1024
- Kind: deferred
- What the operator sees: `Too many open files` and tracebacks; empty worker directories can be left. `ulimit -n 4096` before the run helps. 3.72.0 does the same.
- Why: every process takes two descriptors in the main one (one before Python 3.8), and iotest does not raise its soft limit.
- Revisit when: the next version. Raise it to the hard limit at the start.

### Text that stdout cannot show ends the run in a traceback
- Kind: deferred
- What the operator sees: `iotest benchmark` where stdout is ASCII or Latin-1 (Python 3.6 with no locale set, as under cron), or a `-d` whose name is not valid text: a traceback and exit 1, for several modes only after the passes, with result files missing. 3.72.0 does the same.
- Why: the text is printed as it is.
- Revisit when: the next version. Print "unlimited" for the sign, and escape what stdout cannot show.

### With `-S -nl` a run can exit 1 without a message
- Kind: deferred
- What the operator sees: a run that fails (no free space, failed operations, a `-j` path that cannot be written, a target that no attempt reached) exits 1 without a word of why, on the console or in a log. 3.72.0 does the same.
- Why: `-S` silences the console and `-nl` the log, errors included.
- Revisit when: the next version. Under `-S`, print errors to stderr.
