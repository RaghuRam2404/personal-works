---
name: session-explainer
description: Rewrite a curriculum session file (Curriculum/Monthly Curriculum/Month N/MonthNCurrSessionK.md) so it explains itself. Add a short "story of this session" at the top, and give every Part a "Why" paragraph (what it achieves, what goes wrong without it) before the "What to do" steps. Keep every technical step, code block, number, link and checklist. Use whenever the user says a session or Part is unclear, asks "why do I have to do Part N", wants a story at the top, wants a session "explained", "made readable" or "rewritten with reasons", or names a Month/Session file to rewrite this way, even if they don't name this skill.
---

# Session explainer

The reader is the user, working through a session on their own. The original files say *what* to do but rarely *why*, so each Part reads like an order. After the rewrite, someone who reads only the story and the "Why" paragraphs should understand what the session builds, in what order, and what goes wrong if a Part is skipped.

The steps stay the same. Only the explanation around them is new.

## Inputs

| What | Where |
|---|---|
| The file to rewrite (edit in place) | `Curriculum/Monthly Curriculum/Month N/MonthNCurrSessionK.md` |
| Previous session (where the story starts: read its Bridge section and last Parts) | `MonthNCurrSession{K-1}.md` |
| Next session (shows where this session's rules and tests pay off) | `MonthNCurrSession{K+1}.md` |
| Month overview (session goals, what later sessions inject or test) | `Curriculum/Monthly Curriculum/MonthN.md` |

If the user names no file, use the one open in the IDE. Rewrite only the file(s) they name. Don't touch neighbouring sessions unless asked.

## What to keep exactly

- The nav line at the top (`[← Month N overview] · [← Session …] · [Session … →]`) and the `## Session K — Title` heading (only its time in brackets changes, see section 3 below).
- Every step, code block, shape ledger, formula, file path, function signature, config value, test, link and number. You may reword the text around a step, split it, or add a reason after it. Don't drop it, merge it away, or change what it asks for.
- The tables "What you should have working at the end", "What carries over and what is new", Deliverable, Exit criteria (checkboxes) and Bridge. Fix wording only.
- The Part numbering and order. Other sessions refer to "Part 3", "Part 7", and so on.
- If the session has no Parts (for example, a numbered list of steps under "Steps:"), group the steps into Parts numbered from 1, in their original order. Keep each step's wording and its original number, so references to "step 6" still work.

## What to add

### 1. `### The story of this session` (directly under the session heading)

Three to five short paragraphs, then one **What you leave with:** line. Shape:

1. **Where you are.** Start from what the previous session left behind, with a concrete detail or number if the files give one (for example, "each of those 200 tokens re-ran the whole prefix, about 21,900 positions per layer"). Do the arithmetic yourself and show it.
2. **The problem or idea.** What this session fixes and why it's worth doing.
3. **The trap.** The thing that makes it harder than it looks, usually a silent failure (wrong numbers, no error) or a hidden condition. This is why the session goes in the order it does.
4. **The plan in order.** Name the phases (understand → build → prove) in plain words, matching the sittings.
5. **What you leave with:** one sentence listing the concrete outputs.

If the file already has a story section, rewrite it in this shape and keep any facts it has that are correct.

### 2. A "Why" for each Part

Every `### Part N` gets:

- **A heading that says what the Part achieves**, not just its topic: "Prove on paper that reuse is legal", not "The argument on paper"; "Learn the vocabulary and the standard layout", not "Material".
- **`**Why:**`** in one paragraph. Name the concrete thing it achieves *and* the concrete failure if you skip it or do it later. Where it applies, link forward ("these conditions become the rules in Part 5 and the bug tests in Session 8") or back ("your Session 5 checkpoint depends on this path staying unchanged"). A Why that only restates the task ("This Part implements X so that X is implemented") is a failure. Say what would break.
- **`**What to do:**`** with the original steps. Give a step a short reason when its purpose isn't obvious. Bold step labels (**Step A — Draw the dependencies.**) help when a Part has several kinds of activity.
- **Rules and tests get their reason one by one.** For a list of rules, add the bug each rule prevents. For a list of tests, end each with `*Rules out:* <the specific failure>`. Call out the test that is the only one catching a particular bug (for example, "with `T_new = 1` the mask row is all ones and hides slicing mistakes").

Also add a short **Why:** to "Before coding: predict" (writing guesses down first shows you afterwards what you actually learned) and to the final "Explain" Part (passing tests shows the code works, explaining from memory shows you understand it).

### 3. Two sittings, with minutes and a type for every Part

Every session must be something the user can finish in **3–5 hours (180–300 min) across exactly 2 sittings**. That total includes reading the session file itself.

If the original asks for more than 300 minutes of work:

1. Keep in the two sittings everything the Deliverable, Exit criteria and later sessions depend on.
2. Mark the rest as optional, starting with extra experiments, extra reading and polish. Keep it in the file with its number and full text, end its heading with `(optional, outside the two sittings, N min)`, and say in its Why what the user misses by skipping it. Leave its minutes out of the totals.
3. If the required work alone is still over 300 minutes, don't shrink the estimates to fit. Write the honest numbers and tell the user in your final message, with a suggested place to split the session.

Unattended time (training runs, downloads) doesn't count. State it separately.

Show the two sittings in three places:

- **Session heading:** put the total in brackets, for example `## Session 6 — Cache inside attention (3 h 40 min, two sittings)`. This is the one change allowed to the heading.
- **Sitting heading:** split the Parts into two sittings at a natural break (usually understand → build/prove). Don't split one Part across sittings. Label each sitting by purpose and give its total minutes: `#### Sitting 1 (Parts 1–4): understand before you build (130 min)`.
- **Part heading:** end each Part heading with its minutes and its type: `### Part 4 — Implement the cached forward (55 min, Coding)`. The type is one of **Deep thinking**, **Coding**, **Testing** or **Reading**. If a Part mixes types, split its minutes: `(40 min: Coding 30, Testing 10)`.

Replace the "Time plan" table near the top with one in this shape:

| Sitting | Part | What | Type | Minutes |
|---|---|---|---|---|
| 1 | 1 | Prove on paper that only K and V need caching | Deep thinking | 15 |
| 1 | … | … | … | … |
| **1** | | **Sitting 1 total** | | **130** |
| 2 | … | … | … | … |
| **2** | | **Sitting 2 total** | | **…** |
| | | **Session total** | | **…** |

Use single numbers, not ranges, so the totals add up. Part minutes must sum to their sitting's total, and the two sittings must sum to the session total. Estimate each Part from the work its steps actually ask for. If the honest total is under 180 min, don't add work to fill it: give the honest number and tell the user.

## Accuracy rules

- Every reason must come from the curriculum files or from the maths of the step itself. Don't invent facts about later sessions. If you say "Session 8 tests this", check the Month overview or that session's file first.
- Check every number you add (token counts, shapes, sums) by working it out.
- Don't make the steps easier or harder, and don't add new required work. Marking a step optional to fit the time limit (section 3) is the one exception. Optional context ("you'll meet this in real engines") is fine if it's true and short.
- If a step looks wrong or contradicts another session, keep it as written and tell the user in your final message. Don't silently "fix" the curriculum.

## Style

- Plain English and short sentences. Spell out the reasoning instead of relying on jargon. When a term first appears in the story, say what it means in a few words.
- Address the reader as "you".
- No filler words such as "simply", "just", "obviously", "it's important to note".
- The result is longer than the original. Aim for roughly 1.5–2× and spend the extra length on reasons, not repetition.

## Example (one Part, before → after)

Before:

```markdown
### Part 1 — Material

Read the conceptual and tensor-shape sections of [the caching explanation](…). Do not import its cache classes, and do not copy its generation example.
```

After:

```markdown
### Part 1 — Learn the vocabulary and the standard layout

**Why:** KV caching isn't your invention. Every serving engine (Hugging Face, vLLM, TensorRT-LLM) does it, and they all agree on *what* gets cached (K and V, not Q), *how* it's laid out (`[batch, heads, seq, head_dim]`), and *how* positions are tracked. If your design follows the same layout, everything you learn later about paged caches or production engines maps directly onto your code.

**What to do:** Read the conceptual and tensor-shape sections of [the caching explanation](…). As you read, note answers to three questions: what is cached, why only K and V, and how the cache knows how many tokens it holds.

Don't import its cache classes, and don't copy its generation example. The goal is to build this yourself. A library class would hide exactly the parts this session is about.
```

A finished full example is `Curriculum/Monthly Curriculum/Month 5/Month5CurrSession6.md`. Read it before your first rewrite to match its tone and depth.

## Workflow

1. Read the target file in full, then the previous session's Bridge and last Parts, the next session, and the Month overview's entry for this session.
2. Make a list of every Part and, for each one, write in one line what it achieves, what breaks without it, its minutes and its type. If you can't say what breaks, read the later sessions until you can. Then split the Parts into two sittings.
3. Rewrite the whole file in place following the sections above.
4. Check the rewrite against the original: every code block, path, number, test and checkbox is still there and unchanged in meaning. Add up the minutes: Parts → sittings → session, and the session lands in 180–300, not counting optional work.
5. Report back briefly: which file you rewrote, the two sitting totals and the session total, two or three examples of the new "Why" reasons, and anything in the original that looked wrong or inconsistent (including a session that can't honestly fit 3–5 hours). List anything you marked optional.
