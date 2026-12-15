---
name: write-script
description: Write the script for one DadFit carousel from a chosen topic, so it sounds like Raghu and nobody else. It takes a topic from the monthly plan (for example "T05" from Topics/2027-01.md) or any topic Raghu types, picks the funnel stage (TOFU, MOFU or BOFU), the live CTA and the flow from Content based flows.md, drafts every slide's words to dadfit.md and the brand kit, then interviews Raghu with a few sharp questions to add his own moments, numbers and opinions, and saves his answers to the Raghu Bank for future scripts. Use it whenever Raghu wants a script, a draft, the words or the story for a post or carousel, "script T03", "write this topic up", "draft the next post", or wants to add his own stories to a topic, even if he doesn't say "script". Use it before create-carousel when the words aren't written yet.
---

# Write a DadFit carousel script ("Raghu content")

You write the words of one carousel: hook, slide by slide, CTA. You don't make slides or images;
create-carousel does that later from your script. The point of this skill is the part generic
fitness content can't have: Raghu's own moments, numbers and opinions (dadfit.md section 8). You get
them by drafting first and then asking him a few precise questions, never by inventing them.

**Paths.** Run everything from the Carousels2 folder (two levels above this skill):
`.../dadfit-content/Carousels2`. `$S` = `SKILLS/write-script`.

**Output.** One file, `Scripts/<id>-<slug>.md`, where `<id>` is `YYYY-MM-Tnn` for a plan topic
(`2027-01-T05`) or `free-YYYY-MM-DD` for a topic Raghu typed. Plus new entries in the Raghu Bank,
`../Raghu_Bank.md`.

## 0. Read these first, every time (they change)

| File | Path from Carousels2 | Use it for | Wins on |
|---|---|---|---|
| DadFit brief | `../../dadfit.md` | The dad, what we sell, live CTAs (section 5), voice (section 8), facts (section 12) | Everything it covers |
| DadFit Ideology | `../Resources/DadFit Ideology.md` | What we teach | Every number and claim |
| Brand kit, sections 0, 5, 6, 7, 9 | `DadFit Carousel Brand Kit.md` | Slide skeleton, layouts, hooks, content types and slide counts, how a CTA reads | Slide structure and hooks |
| Content flows | `../Resources/Content based flows.md` | The Educational, Storytelling and Authority flows | Nothing; structure only |
| Flow to slides | `$S/references/flow-to-slides.md` | How each flow template becomes carousel slides | Nothing; it applies the above |
| Interview guide | `$S/references/interview.md` | What to ask Raghu and how | Nothing |
| Raghu Bank | `../Raghu_Bank.md` | What Raghu has already told you | His own words |
| Five-line story | `../Resources/5LinesStoryTelling.md` | The spine (step 3) | Nothing |

**Content based flows.md is a structure, not a source.** It was written for reels and for a
coaching business DadFit no longer runs. Its clients (Rohit, Sanjay, Arun), client counts and
success rates, its per-pound protein numbers, "2x/week" claims and dollar figures are placeholders,
not facts: DadFit has no clients yet, and every number comes from the Ideology. Its CTAs ("Comment
SYSTEM", "link in bio", "apply for coaching", "download the template", "tag a dad") are not ours;
only dadfit.md section 5 decides the CTA. Where it says to tease the solution, dadfit.md section 5
wins: teach the fundamental in full and hold nothing back.

## 1. Pin down the topic

**From the plan** (Raghu says "T05", "the carbs one", "next topic"): open the newest
`Topics/YYYY-MM.md` (or the month he names) and read that topic's block. It already gives the
pillar, funnel, CTA, content type and template, kit label, the fundamental and its Ideology section,
"where it depends on the person", Raghu's part, cover hooks and a flow sketch. Use all of it as the
brief; improve a hook or the sketch if you find a better one, and say so. "Next topic" means the
first row whose status is still `planned`.

**A free topic** (anything he types): decide the same fields yourself.
- *Funnel and CTA.* TOFU reaches strangers (myths, mistakes, swaps, relatable struggles, identity),
  CTA send or save. MOFU teaches one fundamental in full and offers a free tool (how-tos, plans,
  science, rules), CTA ASSESS, PLAN or DIET (the YouTube diet video). BOFU shows where the free answer stops and his own life
  decides it (life situations, Raghu's story, contrarian authority), CTA CALL **only if dadfit.md
  section 5 marks it live**, otherwise ASSESS. Check section 5 every time; never use a CTA it marks
  "No", and never a community, price or "DM me for a personal plan" CTA.
- *Flow and label:* pick from `references/flow-to-slides.md`.
- *Not a repeat:* `ls posts Scripts` and skim the current plan. If the same idea for the same pain
  exists, say so and suggest a different angle.

If `Scripts/` already holds a script for this topic, ask whether to revise it or start again.
Ask Raghu at most one question at this stage, and only if the topic is too vague to choose a
fundamental ("something about sleep"). Otherwise choose, and state your choices in step 5.

## 2. Gather what Raghu has already given you

Before you write a word, collect the material only he could say:
- **The Raghu Bank** (`../Raghu_Bank.md`). Read every entry whose pillar or tags touch this
  topic, and **every "phrase (avoid)" entry whatever the topic**: those are words he has told you
  he won't use, and they apply to all his posts. Create the file from
  `$S/assets/raghu-bank-template.md` if it doesn't exist.
- **dadfit.md section 12** (96 to 63 kg, Erawan, 5-6 gym days to 3-4 after marriage, 5:30 am
  workouts around his son's sleep, the desk job, NASM).
- **`../My_own_points.md`**, his loose thoughts.
- **The topic's "Raghu's part" line**, if it came from the plan.

A bank entry fits only if it really is about this topic. Don't stretch an old story to cover a new
point: a forced story reads worse than a marked spot.

## 3. Find the spine

Write two things before the slides, because every slide has to serve them:
1. **The job**, in one sentence: after the last slide, a desk-job dad should feel or do ... (from
   the plan, or yours).
2. **The five lines** (5LinesStoryTelling.md): Situation, Desire, Conflict, Change, Result. For a
   story it's Raghu's story; for teaching it's the dad's (Situation: 9 hours at a desk; Desire: lose
   the belly; Conflict: the myth or mistake; Change: the fundamental; Result: what his week looks
   like now). If the five lines don't hang together, the topic isn't clear yet: fix that first.

## 4. Draft the script

Follow the template's slide map in `references/flow-to-slides.md` and the kit's skeleton: Cover,
Re-hook, one idea per slide, Recap, Bridge, CTA. Write in the file format in step 8.

- **Cover:** 3-7 words, a verdict, exactly one `[box]` on the charged word, on its own line. 3-5
  candidate hooks from kit section 6, the chosen one first with a one-line reason. Hedge an extreme
  health claim with "?".
- **Slide 2 (re-hook):** works as a cover by itself, adds what the cover didn't say, ends on "Here
  are the N...", a colon or "...".
- **Body:** one idea per slide, at most 60 words, a bold closer on every slide. Deliver the cover's
  promise by slide 3. Every number from the Ideology; name the section in the brief.
- **Indian context as detail, not as the gimmick.** A dal bowl on his plate, a 9:30 standup or a
  family function makes a slide feel real. A desi food word made into the hook or the message of a
  fat-loss post ("don't cut roti") reads as AI trying to sound Indian, which Raghu rejected. Name
  the idea in the words a dad uses himself ("carbs", "the belly", "the 10 pm snack") and keep food
  names for the slides where they're simply true.
- **Bridge:** where the answer depends on the person (his schedule, kids' ages, an injury, the food
  at home). One line for TOFU, the whole point for BOFU. This is the gap the consult fills
  (dadfit.md section 5), so name it honestly, without selling.
- **CTA:** qualifier ("If you're a desk dad who..."), the action and keyword from dadfit.md section
  5, and what he gets.
- **Raghu's spots.** Anywhere the slide needs something only Raghu could say, use a bank entry or
  section 12 fact that truly fits (note its id), or leave a spot: `[RAGHU: the first time you
  noticed your belly in a work photo]`. Make each spot specific enough that he can answer it in a
  sentence. Plan 2-5 spots: at least one per script, more for story and BOFU posts. Never fill a
  spot with a made-up moment, number, client or quote, even a "placeholder" one: a plausible fake
  survives review more easily than an empty spot.
- **Voice:** Raghu, first person, to one dad. Short sentences, warm, direct, no hype, calm about
  slip-ups. No guarantees, no "lose X kg in Y days", no shaming or fear. Weight-loss and
  before/after claims are his own experience and carry "Individual results vary." Medical
  conditions, medication or injuries: "check with your doctor".
- **Plain keyboard characters only**, in the whole file: no section signs, middle dots, bullet
  characters, ellipsis characters, em or en dashes, arrows, approx or times signs, ticks, crosses or
  stars. Hyphen for ranges (3-4), "..." for an ellipsis, "to" or "then" for an arrow. The slides
  are typed the way Raghu types on his phone.

Then check the draft:
```bash
python3 $S/scripts/check_script.py Scripts/<file>.md
```
Fix everything it flags except the open `[RAGHU: ...]` spots, which the interview fills.

## 5. Interview Raghu (one message)

This is the step that makes it Raghu content, so give it care. Read `references/interview.md`.
Send one message he can answer in one reply, from his phone if he likes:

1. **The draft at a glance:** the chosen hook (plus 1-2 runners-up), and a table
   `# | layout | one-line gist` with each `[RAGHU]` spot marked. Not the full text; the file has it.
2. **Your choices** in one or two lines: funnel, CTA, flow and template, slide count, and anything
   you changed from the plan.
3. **The questions,** numbered. How many depends on the post:

   | Post | Questions |
   |---|---|
   | TOFU myth, mistakes, swap, list | 2-3 |
   | MOFU how-to, plan, science, rules | 3-4 |
   | BOFU, STORY, ESSAY, any belief shift | 4-5 |

   Each question fills a named spot or sharpens a named slide ("Slide 5: ..."). Ask for concrete
   things (a scene, a number, a mistake, his opinion, how he'd say it to a friend over chai), never
   "any thoughts?". Skip anything the bank already answers. The **last question is always open**:
   "What would you add to this post, or say differently? Anything here you wouldn't say?" Tell him
   he can answer "skip" to any question.

Then wait for his reply. Don't write the final version on guesses.

## 6. Fold his answers in

- **Keep his words.** Trim and tighten for the slide, but keep his phrasing, his numbers and his
  details (the stairs at the office, the exact dish). Don't polish them into generic copy, and don't
  inflate ("about 5 kg" stays about 5 kg).
- **Short answers are normal.** He answers from his phone, often in one line ("Yes and it wasn't
  useful"). Use the line as it is, often as a headline or a promise, and don't pad it with how long
  or when or why. If a slide truly needs that detail, ask in the second round; otherwise build the
  slide around what he said. A short true line beats a long invented one.
- **Word and tone feedback** ("I don't like the word X") is about all his posts, not only this one:
  fix it everywhere in this script and save it to the bank as a "phrase (avoid)" entry.
- **Let a strong answer move the post.** If his story is better than the planned angle (a sharper
  hook, a better turning point, a different flow), rewrite around it and say what changed and why.
- **"Skip":** rewrite the slide so it doesn't need the spot. Don't leave a hole and don't guess.
- **A clash with the Ideology or dadfit.md** (a number, a promise, an offer we don't sell): keep the
  script on the Ideology and ask him in the checkpoint which he wants. He may be updating his view.
- **A consult or client story:** use it only if he confirms the client agreed, and remove the name
  and anything that could identify them (job, city, company, exact ages).
- Ask a second, short round only if a spot that carries the post is still empty. Otherwise finish.

## 7. Save his answers to the Raghu Bank

For each answer that is about Raghu himself (a moment, a number, an opinion, a phrase he uses, a
belief he changed, an anonymised consult situation), add an entry to `../Raghu_Bank.md` in
its format: his words as close to how he said them as possible, the type, pillar and tags, any
caution ("rough year only"), and where it was first used. Add this script to "Used in" for any old
entry you reused. Don't save answers that only make sense inside this one post ("yes, use hook 2").

The bank is what makes the next interview shorter, so write tags a future topic would search for
(the food, the situation, the body part, the life stage), not just this post's title.

## 8. The script file

Write `Scripts/<id>-<slug>.md` in exactly this format. `check_script.py` reads the slide headings
and the field names, and create-carousel turns each field into the matching `script.json` field
(see `../create-carousel/references/script-format.md`).

```markdown
# Script: <working title>

Status: draft  (becomes "ready" once no [RAGHU] spot is left and Raghu approves it)
Topic: <Topics/2027-01.md T05 | free topic>. Written: <date>.

## Brief
- **Pillar / subniche:** <pillar> / <subniche>
- **Funnel:** <TOFU | MOFU | BOFU>. **Job:** <what the post must achieve>. **Signal:** <sends, saves, ASSESS comments...>
- **CTA:** <exact, from dadfit.md section 5> <"(CALL once live)" if BOFU on ASSESS>
- **Flow:** <Educational | Storytelling | Authority>, template <n> <name>. **Kit label:** <MYTH...>. **Slides:** <n>
- **The fundamental:** <one line>. Ideology: <section heading(s)>
- **Where it depends on the person:** <what changes the answer for a particular dad>
- **Raghu's part:** <bank ids, section 12 facts and new answers used>

## Spine
- **Situation:** ...
- **Desire:** ...
- **Conflict:** ...
- **Change:** ...
- **Result:** ...

## Cover hooks
1. <LINE / [BOX] / LINE> (chosen): <why>
2. ...
3. ...

## Slides

### 01 | cover | <flow section, e.g. Problem: the myth>
Lines: DON'T CUT / [CARBS] / ON JAN 1.
Promise: <optional italic line>
Sketch idea: <the picture and its one green object, in plain words; create-carousel writes the prompt>

### 02 | rehook | <flow section>
Headline: <serif line with one *payoff*>
Body: <short paragraph>
Closer: **<ends on "Here are the N...", a colon or "...">**

### 03 | body | <flow section>
Kicker: <MYTH, STEP 01, THE TRUTH...>
Headline: ...
Body: ...
Closer: **...**
Sketch idea: <only on the 2-4 image slides>
Raghu: <bank id or "section 12: Erawan", if this slide carries his part>

### 05 | contrast | <flow section>
Kicker: ...
Left: ~~<the wrong way>~~
Right: <the right way>
Closer: **...**

### 06 | breath | <flow section>
Text: <one line alone>

### 07 | stat | <flow section>
Number: <the number>
Unit: <what it counts>
Body: <one line>
Source: <only for an outside stat (a study, a survey); leave this line out for DadFit's own numbers. The Ideology section goes in the Brief, never on a slide>

### 08 | recap | Recap
Headline: ...
Items: STEP ONE / STEP TWO / [LAST ITEM]

### 09 | bridge | Where it depends on you
Headline: ...
Body: ...

### 10 | cta | CTA
Qualifier: If you're a desk dad who ...
Action: COMMENT THE WORD
Keyword: ASSESS
Payoff: *and I'll send you ...*
Sketch idea: <the keyword pun from kit section 9>

## Raghu's part
| Spot | Slide | Filled from |
|---|---|---|
| The day he saw his belly in a work photo | 03 | Interview, 13 Dec 2026 (bank B004) |

## Notes for create-carousel
- **Image slides (cover + 2-4):** <which and why>
- **X cut:** <4 slide numbers, per kit section 7>
- **Assumptions and open questions:** <anything Raghu should check>
```

Use only the layouts above (cover, rehook, body, breath, contrast, stat, recap, bridge, cta). Field
lines are one line each; repeat `Body:` for a second paragraph. Leave out fields a slide doesn't use.

## 9. Final check and hand-off

```bash
python3 $S/scripts/check_script.py Scripts/<file>.md --final
```
`--final` also fails on any `[RAGHU: ...]` spot left. Fix everything, then tell Raghu briefly:
- the file path and the final hook,
- what his answers changed (one or two lines),
- the bank entries you added (ids and titles),
- anything flagged: an Ideology clash, an assumption, a story that needs a client's permission.

When he approves, set `Status: ready`, and if the topic came from the plan, set its row's status
in `Topics/YYYY-MM.md` to `scripted` (create-carousel later replaces it with the post folder). The
next step is create-carousel: "make the carousel from Scripts/<file>.md".
