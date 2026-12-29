# iotest

Ever feel like fio is too complicated and too optimized? Well, simple-iotest covers this for you!

Using the most simple non-optimized write() or writev() (just like your code!) to test file system io performance.

Warning: a worker that writes or reads holds a whole test file in memory (random and comprehensive workers two of them; index and meta workers none), unless `-bs` is set: then up to 16 MiB of test data and one block. iotest also keeps about 60 to 140 bytes per operation for the results until the run ends (30 to 50 more with `-tl`). Before anything is written, it estimates the memory the run needs, test files on a tmpfs included, and compares it with what is available: on Linux the host's memory and swap, with what ZFS's cache (the ARC) can give back, or less under the memory limit of a container or a batch job; on macOS the memory without swap; Windows is not asked. Under such a limit the files being written count too (not with `--verify`), up to 1.5 GB of them, where Linux kills a process sooner than it waits for the disk (its multi-generational LRU: `cat /sys/kernel/mm/lru_gen/enabled` gives an odd number); where not even one file fits, iotest says that a process may be killed, and goes on. A run that needs more gets fewer processes. Where at least one file fits, a `read` that has to write its files first gets no fewer for that: it writes them in turns of as many processes as fit. It exits 1 when even one (`simultaneous`: two) needs more than the whole machine has, than such a limit leaves or, with test files on a tmpfs, than is left. One that needs more than 90% of the available memory warns and waits 15 seconds before going on.

Note:
	Tee_Logger is a required dependency and is installed automatically. Results are also logged to `/var/log/` by default (change it with `-ld`, or turn it off with `-nl`) for future keeping.

This script tests I/O performance by creating, reading, moving, and indexing files in various modes. It allows you to measure different aspects of disk performance and log the results.

## Installation
```bash
pipx install simple-iotest
```
Optionally install numpy, which speeds up generating the random test data:
```bash
pipx install 'simple-iotest[fast]'
```

## Usage
Run the script with:
```bash
iotest [options] [modes]
simple-iotest [options] [modes]
```

`simple-iotest` is the same command as `iotest` (so `uvx simple-iotest` works).

Default mode is **write** (`w`) when no mode is specified.

### Common Options
- `-fs, --file_size`: Size of the test files (default: 30 MiB; suffix `m`, `g`, etc. supported).  
- `-bs, --block_size`: Writes and reads each file in calls of this size (same units as `-fs`), so large files need little memory and small-I/O patterns can be tested. Each worker reads into a one-block buffer and writes from up to 16 MiB of its test data plus one block, made before the timed pass. Without `-z`, the written data does not repeat within any 16 MiB (ZFS's largest recordsize), so storage compression cannot shrink the file and inflate the write figures (`-z` data still compresses). A short write or read is retried with the rest of its block, and a written file is synced once, after its last block. An operation is still one whole file: its time covers every block, and IOPS count files. With `-u`, each chunk is stamped just before it is written, inside the timed write (without `-bs`, the whole file is stamped before the timer starts). Default: unset, one call per file; a block size at least the file size is the same as unset.  
- `-fc, --file_count`: Number of files to process per worker (default: 50).  
- `-pc, -t, --process_count`: Number of worker processes (default: 36).  
- `-ts, --total_size`: Total size target. The first of `-fc`, `-fs` and `-pc` that is omitted is calculated to fit this total; when 1 of it is already too much, it is 1 and the next omitted one is calculated too. When all three are given `-ts` is ignored, and when those given cannot fit the total the run says what it takes, each with a warning.  
- `-wtpt, --write_target_throughput`: Target sync write throughput (e.g. `500m`, `2g`). Tunes the first write pass: starting from `-pc` (never more), it lowers the process count, and ends on the first setting within 10% above the target, or else on the fewest processes that reached it.  
- `-rtpt, --read_target_throughput`: Target sync read throughput; the same for the first read pass. In simultaneous mode it is the writers and readers that are tuned: with one target the other role gets the other processes.  
- `-d, --directory`: Directory for file operations, made when it is not there. The output says so, and on Linux names the filesystem that it is on.  
- `-ld, --log_directory`: Directory for the log files (default: `/var/log/`).  
- `-q, --quiet`: Kept for compatibility: quiet is the default.  
- `-v, --verbose`: Prints per-file output.  
- `-S, --stealth`: Suppresses the console output and the verbose log file; errors, such as why a run exits 1, go to stderr. It implies `-nr`, so no CSV or report files are written (`-tl` still writes the timeline). Worker progress digits still go to stdout unless `-j -` sends the JSON there (the digits then go to stderr).  
- `-z, --zeros`: Uses zero-filled data instead of random.  
- `-u, --unique_files`: Stamps every 512-byte block with (file, block, worker) so no two blocks of the run are identical, even with `-z`. By default each worker writes the same buffer to all its files, which storage with deduplication (ZFS `dedup=on`, NetApp, Pure, VAST, ...) can store once and report as optimistic. iotest warns when a target directory is on ZFS with dedup enabled or on NFS/SMB. Stamping adds a few ms per 30 MiB file to sync times.  
- `--verify`: Makes every test file self-checking, for storage acceptance tests. Each file ends with the 4-byte CRC-32 (little-endian, as `zlib.crc32` computes it) of the bytes before it, and every read (`read`, `random`, `comprehensive` and the `simultaneous` readers) checks it, in this run or any later one. A mismatch fails that read with `verify failed: <path>: CRC-32 mismatch (stored 0x…, computed 0x…)`, so it counts in the failed ops and iotest exits 1. In a `read` pass that comes first, so does a file that is missing or of another size: `iotest --verify ... read` checks what an earlier run with the same `-d`, `-fs`, `-fc` and `-pc` wrote, and writes no test file. It detects bit flips and torn or misplaced writes (`--verify` implies `-u`, so a block in the wrong place changes the CRC), but not a lost write that left an older, intact file of the same name. Files written without `--verify` fail the check. Needs a file size of at least 28 bytes (exit 2 otherwise). It costs one CRC-32 pass over every byte written and read (about 8 GiB/s per core): without `-bs` it runs outside the op time, so only the sync figures include it; with `-bs` it runs inside it.  
- `-cl, --cleanup`: Deletes the test files when the run ends, also when it fails or is [stopped](#stopping-a-run). By default they are kept so a later `read` run can reuse them (the default settings leave about 53 GiB). Before writing, iotest checks free space per filesystem and refuses to start (exit 1) if the run would not fit; when the filesystem has too few inodes, it warns.  
- `-nl, --no_log`: Disables log file creation.  
- `-addr, --message_end_point_address`: Posts a short report of each result to this URL, as Discord-style JSON (`{"content": "..."}`) with a `POST`. A failure to post is logged and does not change the exit code. The log and the messages name only the URL's host and port.  
- `--threshold_to_report_anomaly`: Adds a warning to the report when a mode's 99th-percentile latency is more than this many times its 1st-percentile latency (default: 0, off).  
- `-bt, --benchmark_time`: Seconds to spend benchmarking test data generation speed before the run (default: 5).  
- `-nr, --no_report`: Disables result report creation.  
- `-tl, --timeline`: Also writes the [per-operation timeline](#per-operation-timeline), `<name>_ops.csv`. Off by default; with `-tl` it is written even with `-nr` or `-S`. Costs memory per operation (see the timeline section).  
- `-j, --json PATH`: Writes a JSON summary of the run to `PATH` after the text report, also with `-nr`. `-` prints it to stdout instead; with `-S`, stdout then carries only the JSON (worker progress digits go to stderr). With throughput tuning it describes the final run. A summary that cannot be written exits 1, like other result files.  

### Modes
- `write` / `w`: Only file writes (default).  
- `read` / `r`: Only file reads. Files that are missing or not `-fs` in size are written first, by a layout pass that is not timed; those that are there are left as they are. If the layout pass cannot write every file, the timed pass is skipped, the failures are reported under the result key `layout` (`Failed layout ops: <failed> of <files>`, an empty `layout_time` column in the CSV), and iotest exits 1. With `--verify` a `read` pass that comes first has no layout pass.  
- `index` / `i`: Create and remove temporary index folders.  
- `meta` / `m`: Metadata rates, like mdtest: three timed passes, each with its own start barrier, that create, stat, then unlink `-fc` empty files per process (`<directory>/0000/meta/meta_<i>`, ...). Results are under the keys `meta_create`, `meta_stat` and `meta_unlink`, with IOPS and latency but no bandwidth; `-fs` and `-bs` do not apply. The files and their meta directories are gone after the unlink pass (leftovers of an interrupted run are removed, untimed, before the create pass), and a file missing in the stat or unlink pass is a failed operation.  
- `benchmark` / `b`: Only measures how fast the test data can be generated; no test files are written.  
- `random`: Random read/write steps, after the same layout pass as `read`. Reads and writes are reported separately, as `random_write` and `random_read` (and as separate CSV columns); both use the whole pass's wall time for the sync figures.  
- `comprehensive` / `c`: write → move → stat → read per file. Each section ends with a note that its sync figures are estimates: the pass time is split across write/move/stat/read by their share of op time.  
- `rw` / `wr`: Run write, then read sequentially in batch mode.  
- `simultaneous` / `s`: Writes the readers' files in a layout pass, as `read` does, then runs half the workers writing and half reading concurrently on separate files. Each role's sync figures are over its own time. Removes all temp files when done. It needs at least 2 processes, a writer and a reader: `-pc 1` exits 2, and the memory check keeps 2.  
- `rwi` / `wri`: Run write, then read, then index sequentially in batch mode.

Example:
```bash
iotest -fs 50m -fc 100 -pc 4 -d /tmp/iotest write read
```
Will launch 4 processes each write same random 50MiB size data to 100 separate files sequentially.
Then will launch another 4 processes reading the same files.

Simultaneous read/write example:
```bash
iotest -fs 50m -fc 20 -pc 8 -d /tmp/iotest simultaneous
```

### Test files
Each worker keeps its files in a directory of its own, named by its number padded to 4 digits whatever the process count: `<directory>/0000/temp_<i>.bin`, `<directory>/0001/temp_<i>.bin`, ... (`<i>` is padded to the width of `-fc`). With several `-d` directories, worker `n` uses directory `n` modulo their count. So runs at different process counts share files: a `-pc 9` read reads the files a `-pc 12` write left in `0000` to `0008`, and `-cl` and the leftover hint cover only the workers the run used. `meta` uses `<directory>/0000/meta/` and so on, and `simultaneous` uses `<directory>/.iotest_simul_<datetime>/worker_0000/` and so on.

On Linux and macOS iotest writes test files and result files as files of their own: where a link or a pipe has the name of one, it puts a new file in its place. There a worker's directory may be a link that root or the user who runs iotest made (under `sudo` also the user who called it), for example to have the workers on several disks (several `-d` do that too). Any other link there is refused: that worker's operations fail, and the message on stderr says what to do. `-d` itself and the `--json` path may be any link. If a sudo rule lets a user run iotest as root or as another user, give it a `-d` in which that user cannot write: iotest follows their links there, and its test files go where the links lead.

Upgrading from 3.69 or earlier: worker directories used to be padded to the width of the process count (`0`, `1`, ... or `00`, `01`, ...). Test files left in those directories are not reused (a `read` run writes its files anew in `0000`, ...) and not removed by `-cl`: delete them by hand.

### Stopping a run
Ctrl+C, SIGTERM (`kill`, `timeout`, a job scheduler) and SIGHUP end a run's processes, remove the files of `simultaneous`, and then delete the test files (`-cl`) or say how many are left (without those of `meta`, which a later `meta` run with the same `-d` and `-pc` removes). Under `nohup` SIGHUP is ignored.

SIGKILL leaves the files where they are. A later `read` or `write` run with the same `-d`, `-fc` and `-pc` counts the test files in the hint at its end, and every run names each `.iotest_simul_<datetime>` directory that it finds in `-d`, which iotest does not delete, as that run may still be going on another host. The killed run's processes end with it, before Python 3.8 only once they have finished their pass.

### Measurement notes
- Call and sync: the `call` figures are over the time spent inside the operations. The `sync` figures are over the wall time from the pass's common start until its last worker (in `simultaneous`, the role's last worker) is done with its last file; what a worker does after that is not counted.
- Page cache: after each write is synced, iotest drops the file's pages (`posix_fadvise(DONTNEED)`) and before each read it does the same, so reads come from the storage. On macOS, which has no `posix_fadvise`, `F_NOCACHE` is set on every test file instead. Reads can still come from a memory that iotest cannot drop: ZFS's own cache (the ARC), the server's on NFS and SMB, the program's behind a FUSE filesystem such as mergerfs (on Linux iotest warns on all of these), and the page cache on Windows, which has neither call. Read more than that memory holds there (`-ts`).
- Start delay: each pass starts at a common time, far enough ahead for the workers to start, make their file content (timed by the generation benchmark) and allocate their read buffers; the `Read buffer alloc time` and `Process start delay` lines show the estimate.
- Late starts: workers wait for a common start time. If some reach it late (for example, a slow start under heavy load), the report adds a line such as `Late starts:  3 of 36 workers, up to 0.0412 s late (sync figures include the delay)` and a warning is logged, even without `-v`. The returned result also carries them as `late_starts`.
- Memory in place of a disk: where `-d` is on a tmpfs, or on an overlay mounted `volatile` (the root of some containers), on which fsync does nothing, the figures are those of memory. On Linux iotest warns; give a directory on the disks, for a container one mounted into it.
- Many processes: each takes 3 of the open files that `ulimit -n` allows (2 before Python 3.8). iotest raises the soft limit as far as the run needs and the hard one lets it. Where that is not far enough, it runs as many processes as fit, as with too little memory, and says so in one line; where not even one fits (`simultaneous`: two), it exits 1 before anything is written.

### Per-operation timeline
With `-tl/--timeline`, iotest also writes `<name>_ops.csv` (next to the other result files, in the first `-d` directory), one row per attempted operation, so you can see SSD cache exhaustion, throttling or stalls over time. It is off by default, and `-tl` writes it even with `-nr` or `-S`. Columns: `pass` (1-based index of the pass in this run; a simultaneous run is one pass), `mode` (the pass's mode; the three passes of a `meta` run all say `meta`), `op` (`write`, `read`, `move`, `stat`, `index`, `create` or `unlink`), `worker` (the worker's name, as used for its directory: `0000`, `0001`, ...), `file_index` (1-based), `start_s` (seconds from the pass's common start time to the operation's start, 6 decimals; for a failed operation, when the attempt began), `duration_s` (6 decimals, empty for a failed operation) and `error` (empty on success, the error text on failure). Rows are sorted by pass, then `start_s`. Workers that died before reporting have no rows. Throughput tuning attempts do not record it; the final tuning run does.

Recording it does no I/O in the timed passes: each worker keeps its operations in compact arrays and hands them over after its last one. It costs about 30 to 50 bytes of memory per operation, on top of the 60 to 140 every run needs for its results, and the memory check counts both: `-pc 64 -fc 100000 meta` (19.2 million operations) is estimated at about 1.2 GB for its results and 0.8 GB more with `-tl`.

### JSON summary
`--json` is meant for collecting runs from many hosts (for example launched with `mssh`). Top level: `tool`, `version`, `host`, `started` (local time with UTC offset), `options` (`file_size`, `file_count`, `process_count` as requested, `directories`, `modes`, `zeros`, `unique` (also `true` with `--verify`), `start_at`, `block_size` as requested or `null`, `verify`, `timeline`), `start_late_s` (seconds the synchronized first pass started after `--start_at`, `0.0` when on time, `null` without `--start_at` or when no timed pass ran, e.g. its layout pass failed), `results`, `failed_ops` and `report_errors`. `results` has one entry per result key (`write`, `read`, `random_write`, ..., and `layout` for a layout pass that failed, with `ops` 0 and `failed` the files it could not write), each with `ops`, `failed`, `first_error`, `process_count` (the count that ran, which too little memory or too few open files can lower), `total_bytes`, `bytes_per_s_call`, `bytes_per_s_sync`, `io_time_pct`, `iops_call`, `iops_sync`, `latency_s` (`avg`, `median`, `p1`, `p99`, `p99_9`, `max`, in seconds; `null` when no op succeeded), `sync_estimated`, `late_workers` and `max_late_s`. Values that do not apply (bytes for `index`, for example) are `null`.

### Multi-host runs
`--start_at EPOCH` makes every host begin its first timed pass at the same wall-clock instant (seconds since the Unix epoch, e.g. `$(date -d '+1 min' +%s)`), so the storage sees the combined load. Compute the time once, locally, and pass it to every host:
```bash
T=$(date -d '+2 min' +%s)
mssh node[1-8] "iotest -d /scratch/\$(hostname) --start_at $T -j /scratch/iotest-\$(hostname).json"
```
- Each host needs its own `-d` directory (as `$(hostname)` above). On a shared directory the hosts' worker files collide, their result files can get identical names (every part of the name, including the datetime to the second, can match across a fan-out) and overwrite each other, and simultaneous mode's `.iotest_simul_<datetime>` trees collide.
- The hosts' clocks must be in sync (NTP/chrony); iotest cannot correct for skew.
- Only the first timed pass is synchronized (a layout pass is not timed and comes before it); later passes start as usual.
- The time must be in the future when iotest parses its arguments, otherwise it exits with `2`. Leave enough time for the file generation benchmark and for the layout pass of `simultaneous`, or of a `read` or `random` whose files are not there; if less than the usual process start delay remains when the pass is scheduled, it starts after that delay instead, a warning says how late, and the report notes it.
- It cannot be combined with `-wtpt`/`-rtpt`.
- iotest prints `Waiting until <local time> for --start_at (<N.N> s)` while it waits. The report starts with `Synchronized start at <local time> (--start_at)`, and the JSON `options` carry `start_at` and the top level `start_late_s`.

### Exit codes
- `0`: the run completed and every operation succeeded.
- `1`: at least one I/O operation failed (the report shows how many and the first error; a `--verify` mismatch counts as a failed read), the target does not have enough free space, or even one process (`simultaneous`: two) needs more memory than the machine or its limit has or more open files than `ulimit -n` allows (nothing is written), throughput tuning could not reach its target, a layout pass could not write every file (the timed pass that reads them does not run; the failures count as failed `layout` ops), or a result file could not be written (the report is still printed).
- `2`: invalid arguments, e.g. `-fc 0` or an unparseable `-fs`.
- `143`, `129`: [stopped](#stopping-a-run) by SIGTERM or SIGHUP.

Check the available arguments with `-h` or `--help` for more details.

```bash
$ iotest -h
usage: iotest [-h] [-fs FILE_SIZE] [-bs BLOCK_SIZE] [-fc FILE_COUNT] [-t PROCESS_COUNT] [-ts TOTAL_SIZE]
              [-d DIRECTORY] [-ld LOG_DIRECTORY] [-q] [-v] [-S] [-nl] [-nr] [-tl] [-z] [-u] [--verify] [-j PATH] [-cl]
              [-addr MESSAGE_END_POINT_ADDRESS] [--threshold_to_report_anomaly THRESHOLD_TO_REPORT_ANOMALY]
              [-bt BENCHMARK_TIME] [-wtpt WRITE_TARGET_THROUGHPUT] [-rtpt READ_TARGET_THROUGHPUT] [--start_at EPOCH]
              [-V]
              [{read,write,random,index,meta,m,benchmark,comprehensive,simultaneous,r,w,rw,wr,i,rwi,wri,c,b,s} ...]

Test total disk bandwidth. Default mode is write (w). Comprehensive mode: write -> move -> stat -> read

positional arguments:
  {read,write,random,index,meta,m,benchmark,comprehensive,simultaneous,r,w,rw,wr,i,rwi,wri,c,b,s}
                        The mode the script will operate in (default: write / w). COMPREHENSIVE: per-thread write ->
                        move -> stat -> read (what your code sees). WRITE: batched all-thread write. READ: batched
                        all-thread read. INDEX: creates --file_count index folders, stat each, then delete. META / M:
                        create, stat, then unlink --file_count empty files per process, each as its own timed pass
                        (keys meta_create, meta_stat, meta_unlink); -fs does not apply. RWI / WRI: run write, then
                        read, then index sequentially in batch mode. SIMULTANEOUS / S: layout write pass for read
                        files, then concurrent write+read on separate files; cleans up afterward.

options:
  -h, --help            show this help message and exit
  -fs, --file_size FILE_SIZE
                        File size (default:30), defaults to mb, can specify in t(b),g(b),m(b),k(b),b
  -bs, --block_size BLOCK_SIZE
                        Write and read each file in calls of this size instead of the whole file in one call
                        (default): each worker reads into one buffer of this size and writes from a pool of 16 MiB of
                        test data and one block (or the file size), so the file does not repeat within any 16 MiB.
                        Same units as -fs
  -fc, --file_count FILE_COUNT
                        Number of files to create and read per process (default:50)
  -t, -pc, --process_count PROCESS_COUNT
                        Number of processes to run concurrently (default:36)
  -ts, --total_size TOTAL_SIZE
                        Total size target. What is omitted of -fc, -fs and -pc is calculated to fit it, in that order
                        and only as far as needed.
  -d, --directory DIRECTORY
                        Directory to put the files in. Repeat -d to round-robin workers across directories
                        (default:<pwd>)
  -ld, --log_directory LOG_DIRECTORY
                        Directory to put the log files in (default:/var/log/)
  -q, --quiet           Kept for compatibility: quiet is the default. Use -v for per-file output
  -v, --verbose         Verbose output
  -S, --stealth         Suppress verbose output and verbose log file; errors go to stderr
  -nl, --no_log         Do not write log files
  -nr, --no_report      Do not write report files
  -tl, --timeline       Also write <report name>_ops.csv, the start time, duration and error of every operation, even
                        with -nr or -S. Costs up to about 50 bytes of memory per operation
  -z, --zeros           Use zeros instead of random numbers. Use this if you are sure no write compression is
                        available. Potentially higher write accuracy.
  -u, --unique_files    Stamp every 512-byte block with (file, block, worker) so no two blocks of the run are
                        identical. Use on storage that deduplicates (iotest warns when it detects some). Adds a few ms
                        per 30 MiB file to sync times.
  --verify              End every file with a CRC-32 of its other bytes and check it on every read, in this run or a
                        later one, to detect bit flips and torn or misplaced writes. Implies -u. Needs a file size of
                        at least 28 bytes; files written without --verify fail the check
  -j, --json PATH       Write a JSON summary of the run to PATH after the text report. Use - for stdout (with -S,
                        stdout then carries only the JSON)
  -cl, --cleanup        Delete the test files when the run ends (default: keep them, so a later read run can reuse
                        them)
  -addr, --message_end_point_address MESSAGE_END_POINT_ADDRESS
                        The end point address of the message
  --threshold_to_report_anomaly THRESHOLD_TO_REPORT_ANOMALY
                        The threshold to report if 1 percent high is higher then 1 percent low *
                        <threshold_to_report_anomaly>
  -bt, --benchmark_time BENCHMARK_TIME
                        The time in seconds to run the benchmark for file generation speed
  -wtpt, --write_target_throughput WRITE_TARGET_THROUGHPUT
                        Target sync write throughput (e.g. 500m, 2g). Auto-tunes the first write pass.
  -rtpt, --read_target_throughput READ_TARGET_THROUGHPUT
                        Target sync read throughput (e.g. 500m, 2g). Auto-tunes the first read pass.
  --start_at EPOCH      Start the first timed pass at this time, in seconds since the Unix epoch (e.g. $(date -d '+1
                        min' +%s)), so several hosts start together. Clocks must be in sync
  -V, --version         show program's version number and exit
```

## Upgrading to 3.77.0 from 3.76.0

The options, test files, CSV columns, JSON fields and timeline are unchanged. Where at least one file fits into the memory limit, a `read` that has to write its files first now runs as many processes as one that finds them there: 3.76.0 ran only as many as had the memory to write at the same time (in a container of 400 MB 7, not 11, with files of 20 MiB, on a Linux with the multi-generational LRU on; on CentOS 7 13, not 30, with `-bs 1m`), and now those take turns, which the line of the layout pass says (`11 workers, 7 at a time`). A `read simultaneous` of large files under such a limit can run fewer at its first run, as many as 3.76.0 ran from its second run on (2, not 3, with files of 170 MiB and `-bs 1m` in a container of 400 MB): 3.76.0 ran them all at first, and said that one may be killed.

## Upgrading to 3.76.0 from 3.75.0

The options, test files, CSV columns, JSON fields and timeline are unchanged. What a script can notice is another number of processes, where too little memory lowers it (`process_count` in the JSON says how many ran), and, as more of a run's memory now counts, the memory warning with its 15-second pause in runs that had none:
- Fewer under the memory limit of a container or a batch job, for runs that write, on a Linux with the multi-generational LRU on (Proxmox and Arch among others): the files being written count, up to 1.5 GB. 11 processes with files of 20 MiB in a container of 400 MB, of which one was killed in some of the runs, are 7 now; 8 with files of 100 MiB and `-bs 1m`, of which most runs lost one, are 2. Without `-bs` a higher limit or a smaller `-fs` gives more; with it, not always. Where not even one file fits into the limit beside its process (large ones), the files are not counted, and a new line says that a process may be killed.
- Not fewer with `--verify`: a `read` that checks looks for the files of as many processes as it has room for, so the run that wrote them has as many as in 3.75.0. Under such a limit it can still lose one (exit 1). A new line says so before it starts, with the `-pc` that avoids it: give that to the write and to each read of its files.
- In an LXC container, a run of which not even one process fits is refused (exit 1), as under other limits since 3.74.0.
- A few fewer on Python 3.14 and newer on Linux, whose fork server takes up to 40 MiB, which now count: a run in a small container could lose processes, or end as a whole, for want of them. What a run takes once counts elsewhere too (8 MiB where Linux forks its workers, 12 MiB on macOS): one process fewer at the most. With `--verify` it does not count.
- More where ZFS's cache fills the memory (not in an LXC container, where its own limit holds, nor in a user namespace, such as a rootless container or Docker inside an unprivileged LXC container): it makes room, and counts as free. A machine of 4 GB with 3.1 GB of it ran 2 processes with files of 100 MiB, and now 26. A `--verify read` there of what 3.75.0 wrote looks for the files of as many too, and counts those never written as missing: write them anew first.

## Upgrading to 3.75.0 from 3.74.0

- A run with more processes than the limit on open files has room for runs as many as fit, with one line that says so (raise `ulimit -Hn` for more). It ended in tracebacks.
- `--verify` with a `read` pass that comes first (not with `-rtpt`, which picks the number of processes itself): where too little memory or too few open files lower the number of processes, the files of those that do not run count as failed (`not checked: ...`), and iotest exits 1. With too little memory it exited 0, whatever was in them.
- On Python 3.6 and 3.7, the processes of a run whose main process was killed (SIGKILL) end without a `BrokenPipeError` each.

## Upgrading to 3.74.0 from 3.73.0

The options, test files, CSV columns, JSON fields and timeline are unchanged. What a script can notice:
- Exit 1 before anything is written: when even one process (`simultaneous`: two) needs more memory than the whole machine has, than the limit of a container or a batch job leaves or, with test files on a tmpfs, than is left, where 3.73.0 went on; and when very many small files would fill the disk, as each now counts for whole blocks of 4 KiB. A nearly full disk is refused as well where the room was to come from larger files of an earlier run: they make room only for the workers that write over them now, so delete them first.
- Fewer processes than `-pc`, with a message, in more cases: on macOS, under the memory limit of a container or a batch job, with test files on a tmpfs, and with very many processes, which now count for 8 MiB each beside their test data (24 MiB on macOS). The JSON's `process_count` of a result says how many ran, as before. A `read` that runs fewer processes reads (with `--verify`: checks) only their files, and can still exit 0. The 15-second warning can come in these cases too.
- Where the hard limit on open files is 1024 as well (`ulimit -n 1024` sets both), about 330 processes fit, where about 500 did: each takes 3 of them, not 2. Give a higher one there.
- `-S` prints errors to stderr: why a run exits 1, or is short of memory. With `-S -nl` 3.73.0 said nothing.
- New lines in the output: the filesystem of each `-d` (on Linux), and whether iotest made the directory, which shows a share that is not mounted; a warning, also in the report, where the files stay in memory (tmpfs, an overlay mounted `volatile`); a warning when the filesystem has too few inodes.
- The rows of the CSV follow the workers' numbers, not the order in which the workers were done.
- Throughput tuning checks memory and space and shows its warnings once, before its first attempt.

What else changes:
- `simultaneous` lays out files for its readers alone: half the time and space of that pass.
- Where workers died (exit 1), the call bandwidth, call IOPS and `IO time %` are those of the workers that came back. With half of them dead the first two were twice too high, and `IO time %` half the true figure.
- `Generation speed` can read higher than 3.73.0's on the same machine (without numpy 1.0 to 1.35 times as high, by the medians on CentOS 7): test data is made faster. Do not compare the two.
- On Linux 4.7 to 4.15 the last part of a file, if it does not fill 4 KiB, was read from memory: all of a smaller file. Now it leaves the page cache like the rest.
- Runs that failed and now go well: about 500 processes and more with the usual soft `ulimit -n` of 1024 and a higher hard one; text that stdout cannot show, which is printed escaped (from Python 3.7); a machine with no thread left, where the run hung. There is no `Manager` process any more.
- For code that imports iotest: `worker()`, `layout_worker()` and `benchmarkGenSpeed()` return their results and take no lists for them. `main()` and `run_iotest()` take and return the same.

## Upgrading to 3.73.0 from 3.72.0

The options, test files, CSV columns, JSON fields and timeline are unchanged; what behaves differently is listed below the table. Some figures of older versions were wrong. Of kept results, throw away:

| Figures | When | How far off | Since |
|---|---|---|---|
| `read` of `simultaneous`: sync bandwidth, IOPS and `IO time %` | its readers were done before its writers | too low by the ratio of the two times, however large: a tenth of the true figure when the writers took ten times as long | 3.66.0 |
| `read`, `random_read` and `random_write` (`random` before 3.70.0): the same three | the run had to write files first: a new directory, another `-fs`, a larger `-pc` or `-fc` than the write before it (or one with another number of digits: `-fc`, and `-pc` before 3.70.0), or `read` or `random` after `comprehensive` | too low, with no limit: the writes counted as part of the pass (4 to 28 times on two disks) | every version |
| every mode's sync figures | passes that take well under a second | too low: the workers' exit counted, on an idle machine about 3 ms a pass with 4 processes and 30 ms with the default 36, more on a busy one. `meta` with the default 50 files came out 3 to 25 times too low | every version (`meta`: 3.70.0) |

Reads can also have come from memory, and still can, on NFS, SMB, ZFS and FUSE filesystems (mergerfs among them): on Linux iotest now says so.

What else changes:
- `read` and `random` write what is missing in a layout pass before the timed one, and skip the timed pass when that fails (result key `layout`, exit 1).
- `--verify` with a `read` pass that comes first reports a file that is missing or of another size as a failed read (exit 1). 3.70.0 to 3.72.0 wrote a new one, read that and exited 0, so their exit 0 does not say that every file was still there.
- `-wtpt`/`-rtpt` end on a setting that reached the target whenever an attempt did. 3.72.0 often exited 1 ("Overshot", "exceeded maximum attempts") where a setting had reached it, took the wrong count for two targets, and failed on two write passes (`w r w`).
- SIGTERM and SIGHUP end the whole run, and `-cl` and the hint about the files left work also when a run fails or is stopped ([Stopping a run](#stopping-a-run)). 3.72.0's workers went on without their main process, and its manager process stayed for good.
- `-ts` below one file per worker makes the files smaller or, with `-fs` given, starts fewer processes (`-ts 100m` wrote 1.05 GiB); with `-fs` and `-pc` both given the run says what it takes. `simultaneous` exits 2 when only one process fits. To read or `--verify` the files of such an older run, give the `-fs`, `-fc` and `-pc` that it printed.
- On Linux and macOS a worker's directory that is a link is refused unless root or the user who runs iotest (or called `sudo`) made it ([Test files](#test-files)).
- There a test or result file that is a link, or that has a second name, is replaced by a new file, where 3.72.0 wrote through it.
- The log and the messages name only the host and port of `-addr`.
- On macOS with Python before 3.11 (Apple's `/usr/bin/python3` is 3.9), up to 128 workers may be done at the same moment. In 3.72.0 the queue for them held 16, so that of many some could be refused, and their results lost (`ConnectionRefusedError`, exit 1).
- For code that imports iotest: the worker, layout and tuner functions changed (`worker()` no longer writes files it does not find), and `totalTime` has no entry for a pass whose workers all died.

## Upgrading to 3.72.0 from 3.71.0

- Nothing needs doing. The options, test files, reports, CSV, JSON and timeline are unchanged.
- `simultaneous` with one process (`-pc 1`, or a `-ts` that works out to one) is an invalid argument: iotest exits 2 before anything runs. 3.71.0 ran the passes before it, then ended in a traceback (exit 1). The memory check no longer cuts a simultaneous run below 2 processes, and says "Reducing the number of processes" only when the count drops; throughput tuning (`-wtpt`, `-rtpt`) of a simultaneous run goes on from the split the run used after a cut. The error names `-ts` when `-ts` worked the count out.
- On macOS with Python 3.8 or 3.9 (Apple's `/usr/bin/python3` is 3.9), each pass starts after the usual short delay. 3.71.0 waited before each pass about as long as the run had lasted, and its sync bandwidth and IOPS counted that wait. By CPython's source, Windows before Python 3.10 did the same, and is fixed the same way (not run there); only the start is handed on a clock that ticks every 15.6 ms there, so workers may start up to that far apart and a pass's sync time may be off by that much.
- The memory warning waits the 15 seconds it says (it waited 16).
- For code that imports iotest: `worker()` takes its start time on `shared_clock()`, which is `time.perf_counter()` from Python 3.10, as before, and `run_iotest()` raises its `ValueError` for simultaneous with one process before any pass runs.

## Upgrading to 3.71.0 from 3.70.1

- Nothing needs doing. The options, test files, reports, CSV, JSON and timeline are unchanged.
- Changed: a write or read the OS refuses fails on its first error, with that error's text. 3.70.1 retried it once through Python's `f.write()` / `f.readinto()`, which made the same call again (and printed `Failed to write using os.writev, trying f.write` with `-v`).
- With `-v`, a simultaneous worker prints the same lines as any other worker: its start line ends `in write mode.` or `in read mode.`, its end line no longer names the role, and a late worker logs that it started late.
- For code that imports iotest: `format_bytes()` only formats a number (`parse_size_arg()` parses sizes), and `simultaneous_role_worker()` is gone: `worker(..., simultaneous_run_id=...)` runs a simultaneous writer or reader. `main()` and `run_iotest()` take and return the same as in 3.70.1.
