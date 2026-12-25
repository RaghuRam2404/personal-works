---
name: monthly-session-splitter
description: Split one month's curriculum file (Curriculum/Monthly Curriculum/MonthN.md) into an overview plus one file per session (Month N/MonthNCurrSessionK.md), then run session-explainer on the one session the user is about to start. Use whenever the user asks to split a month, break MonthN.md into sessions, set up or start a new month's folder, or prepare the next session of a split month, even if they don't name this skill.
---

# Monthly session splitter

`MonthN.md` arrives as one long file with every session inside it. This skill moves each session into its own file, leaves `MonthN.md` as the month overview, and gets the next session ready to work on.

Two rules shape everything here:

- **Move text, don't rewrite it.** The script does the split, so no step, number or link is lost. Never split by hand or retype a session.
- **Explain one session at a time.** An explainer run just before a session can use what the user has built and measured by then. Explain all the sessions only if the user asks for that.

## Which steps to run

| Situation | Do |
|---|---|
| `MonthN.md` still contains its sessions | Steps 1-5 |
| Already split, and the user wants the next session ready | Step 5 only |

If the user names no month, use the `MonthN.md` open in the IDE, or else the newest one that still contains sessions. Say which one you picked.

## 1. Dry run

```bash
python3 .claude/skills/monthly-session-splitter/scripts/split_month.py "Curriculum/Monthly Curriculum/MonthN.md"
```

This writes nothing. It accepts `## Session K` and `### Session K` headings, and checks that every original line lands in exactly one place.

Act on what it prints:

- **`STOP`**: nothing can be split. Tell the user the reason. Don't work around it.
- **`BLOCKER: ... not committed` or `uncommitted changes`**: git is the only backup of the original, because the split leaves no `.bak` file. Ask the user whether to commit that one file. Don't commit without a yes.
- **`BLOCKER: ... already exist`**: those files may hold the user's own edits. Ask what to do. Never delete or overwrite them on your own.
- **`THIN`**: read that session. If it's only an outline, stop and ask the user. Don't invent curriculum content to fill it. If it's short but complete, carry on.
- **`WARNING`**: read it. Fix the ones the split caused after step 2, and report links that were already broken without changing them.

## 2. Apply

Run the same command with `--apply`. It writes the session files with their nav lines, links the session map, fixes relative links and cuts `MonthN.md` down to the overview.

## 3. Add "What Month N achieves" to the overview

This is the only new writing in the split. Put `## What Month N achieves` after the session map section, or directly under the pointer line if the file has an emptied "Sessions" heading. Use `Month4.md` and `Month5.md` as the model:

- A `### Stage X — Name (Sessions a–b)` heading per group of related sessions. Use the month's own stages if it names them.
- One line per session: `- **[Session K](<Month N/MonthNCurrSessionK.md>):**` and what it achieves, taken from that session's objective and exit criteria.
- `### End-of-month outcome`: one short paragraph.

Every claim must come from the month's files. If the overview already has this section, leave it.

If there is no session map table, add `| Session | Main work | Required result |` with a linked row per session.

## 4. Check the result

- Open the overview, the first session and the last session, and read them through.
- Compare each session's time budget, where the month gives one, with the 3-5 hours `session-explainer` aims for. List the sessions that go over, so the user knows early. Don't re-cut the sessions: other files refer to their numbers.

## 5. Explain the next session

Find the session the user is about to start: the one they named, or the first one the latest entries in `Daily Logs/daily logs.md` don't show as done. For a month that was just split, that's normally its first session. If the log is unclear, ask.

Then invoke the `session-explainer` skill with the Skill tool, passing that one file's path. Don't copy its rules here or imitate its output yourself. Skip this step if the file already has a "The story of this session" section, unless the user wants it redone.

Don't create `.min.md` files. The user asks for those when they want one.

## Report back

Keep it short: how many session files were created, anything the script warned about, sessions over 5 hours, which session was explained with its two sitting times, and that nothing was committed (unless the user asked for it).
