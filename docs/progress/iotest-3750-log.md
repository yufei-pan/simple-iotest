# simple-iotest 3.75.0: its row as it stood

Moved here word for word from docs/progress.md on 2026-12-28, the day of the release.

- **What the runs of 3.74.0 on CentOS 7 showed** (2026-12-27, not asked): under a hard limit of 1024 open files a run of more than about 330 processes ends in a traceback that names the limit: one line in its place. On Python 3.6 the processes of a run whose main process was killed (SIGKILL) print a `BrokenPipeError` each as they end; 3.73.0 printed nothing and left a process running for good. And README says that `Generation speed` reads about 1.5 times higher without numpy: there it was 1.0 to 1.35 times (medians). State: begun on feat/375 (2026-12-27); it goes on once tee-logger 6.61 is built (2026-12-28).
