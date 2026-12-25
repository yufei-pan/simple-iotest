# Lessons

What this project's past changes taught us. Read all of this before changing an API, a format or an
agreed behaviour here. For the full story of a line, find the entry with the same date and name in
`lessons-full.md`.

When one has to change, add the full entry to `lessons-full.md` and one line here, newest last, in the
same commit as the change. Never merge lines to save space; before this file passes 80 KB (what one
Claude Code read returns, measured 2026-11-15), ask the user.

- **2026-12-25 iotest 3.73.0: whoever does the work says when it was done**: take the time of a group's work from the workers' own records (each: when its last operation ended, from the common start), not from the process that waits for them. Its clock also counts what it waited for first (in `simultaneous` it joined the writers before the readers, so readers done in 5 s were timed at the writers' 50), the hand-over and the exit.
- **2026-12-25 iotest 3.73.0: a timed pass does only what it is named after**: what it needs (files to read) is made before its clock starts, and when that fails the pass does not run. A repair inside the measurement ("the file is missing, write it") is counted as the thing measured, and a log line that is off by default tells nobody.
- **2026-12-25 iotest 3.73.0: a search ends on the best it saw, not on its last try**: keep the best setting that met the target through every way out, the attempt limit included, and round toward the side that meets it. One search for every tuner: three had three different ends, two of them exit 1 with the target met. Test it on models of what it searches, one that fills up among them: a step in proportion stopped far above the fewest workers there.
- **2026-12-25 iotest 3.73.0: a check never mends what it finds before it has reported it**: `--verify read` wrote a lost file anew, read that and passed. Where one step prepares and the next one checks, the preparation leaves alone everything the check is there to find; "missing" is a finding wherever somebody else was to have made it.
