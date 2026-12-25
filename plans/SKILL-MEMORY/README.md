# Performance Coach memory

This folder is the memory of the `performance-coach` skill (`.claude/skills/performance-coach/`).
The coach reads it at the start of every weekly session and writes it at the end. You can read and edit
anything here, and if you correct something the coach will follow your correction next time.

| File | What it holds | How it changes |
|---|---|---|
| `state.md` | Current experiment, leverage objective, capacity, stable-week streak, rollout phase, open threads | Overwritten each session |
| `profile.md` | Durable knowledge about you: patterns, triggers, what works, preferences, decisions | Curated: added to, revised, pruned |
| `scorecard.md` | One row per week of the five leading indicators and more | Append-only |
| `sessions/YYYY-MM-DD.md` | Full note of each session | One new file per session |
