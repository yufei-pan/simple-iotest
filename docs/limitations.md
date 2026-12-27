# Limitations

Approved known limitations and deferrals. Reviewers: read this first, and don't raise these again.

### On macOS a linked worker directory is looked at and then opened, in two steps
- Kind: known limitation
- What the operator sees: nothing. As on Linux, iotest follows the link when root or the user who runs iotest (or called `sudo`) made it. If the link is changed in the moment between the two steps, iotest works where the new one leads. 3.72.0 followed every link. Several `-d` in place of links avoid it.
- Why: Python on macOS cannot hold a link itself open, as it can on Linux.
- Revisit when: Python can do that on macOS, or somebody needs linked worker directories there in a `-d` that others can write in.
- Approved: 2026-12-25, chief's decisions C1362 and C1363 (not the user's words; the user may reverse them): links are followed on macOS as on Linux, and what is left is a known limitation. Undo: "follow another user's link on macOS too, with one warning line".

### On Python 3.6 a `-d` whose name is not valid text ends the run in a traceback
- Kind: deferred
- What the operator sees: in a UTF-8 locale, a traceback and exit 1, for several modes only after the passes, with result files missing. From Python 3.7 the name is printed escaped.
- Why: Python 3.6 cannot change how its stdout treats such text, and another stdout put in its place closes the first one's stream when it goes.
- Revisit when: the next version, unless it becomes a known limitation.
