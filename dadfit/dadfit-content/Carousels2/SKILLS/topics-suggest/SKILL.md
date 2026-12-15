---
name: topics-suggest
description: Suggest a month of DadFit Instagram carousel topics (15 by default) and save them as a plan in Carousels2/Topics. Each topic gets a funnel stage (TOFU, MOFU or BOFU), a live CTA, a content type and flow, the keyword and traits it targets, and a clear "what this post must achieve". It draws on the fitness subniches, keywords and traits, Raghu's own points, and the last 50 topics so nothing repeats. Use it whenever Raghu asks what to post, wants topic ideas, a content calendar, next month's carousels, a monthly topic plan, or "give me 15 topics", even if he doesn't say "month".
---

# Suggest a month of DadFit carousel topics

You plan the month; you don't make the carousels. The output is one file,
`Topics/YYYY-MM.md`, holding 15 topics in posting order. Raghu reviews it once, and later each
topic goes to the create-carousel skill as its starting brief.

**Paths.** Run everything from the Carousels2 folder (two levels above this skill):
`.../dadfit-content/Carousels2`.

## 0. Read these first, every time (they change)

| File | Path from Carousels2 | Use it for | Wins on |
|---|---|---|---|
| DadFit brief | `../../dadfit.md` | Who the dad is, what we sell, which CTAs are live, pillars (section 7), voice, facts (section 12) | Everything it covers |
| DadFit Ideology | `../Resources/DadFit Ideology.md` | What we teach: every concept and number | Every number and claim |
| Subniches, keywords, traits | `../Resources/SubNiche-Keyword-Traits.md` | The dad's pains, search phrases and traits | Nothing; it's raw material |
| Content flows | `../Resources/Content based flows.md` | Educational, Storytelling and Authority flows and their templates | Nothing; structure only |
| Raghu's own points | `../My_own_points.md` | His random thoughts he wants to get across | Topic priority (step 3) |
| Brand kit, section 6 and 7 | `DadFit Carousel Brand Kit.md` | Hook formulas and the content-type labels (MYTH, STORY, ...) | Labels and hooks |

**Fitness only.** Use only the physical and mental fitness parts of the SubNiche file. Ignore the
whole "Financial Fitness" pillar, its two subniches, the "Financial Planning & Security" keywords,
the "Financial Traits", and the "EMI-Trapped Dad" persona. dadfit.md section 6: no finance or
general life advice.

**Mental topics only when they're about fitness.** A mental topic is in when its lesson is about the
body: sleep, stress or energy as they affect training, eating, recovery, cravings or consistency
(for example "how stress drives the 10 pm snacking", "training on 5 hours of sleep"). It's out when
its lesson is about family: work-life balance, juggling job and family, parenting, being present at
home, dad guilt, relationships or pleasing the extended family. Don't build a topic on the family
traits ("Plagued by Dad Guilt", "Prone to people-pleasing extended family", "Unintentionally
distant", "Emotionally nurturing"). Kids and family can still appear as the setting of a fitness
topic (a 5:30 am workout before the baby wakes, stamina to carry a toddler, eating at a wedding),
as long as what it teaches is fitness.

**Don't copy the examples in Content based flows.md.** Use its flows and templates for structure
only. Its example clients (Rohit, Sanjay, Arun), client counts ("47 dads", "200+ clients"), success
rates and numbers (protein per pound, "2x/week", "$400 a month") are placeholders, not facts. DadFit
has no clients yet (dadfit.md section 13), and every number comes from the Ideology.

## 1. Pick the month

Default: next calendar month (today in mid-December means January). If Raghu names a month, use
that. If `Topics/YYYY-MM.md` already exists, ask whether to replace it or add to it, and don't
overwrite it without his answer.

Note what the month brings for a desk-job dad in India: festivals, wedding season, school exams or
holidays, New Year resolutions, monsoon, appraisal season, year-end work crunch. One or two topics
should meet the month where the dad is (the "Life situations" pillar). Name festivals, but don't
state exact dates you aren't sure of.

## 2. Gather the last 50 topics

```bash
mkdir -p Topics
ls -d posts/N[0-9][0-9][0-9]-* 2>/dev/null | grep -v '/N000-' | sort -r | head -50   # carousels made (N000 is a render test)
for f in posts/N*/brief.md; do head -1 "$f"; done 2>/dev/null                          # their titles
ls Topics/*.md 2>/dev/null | sort -r                                                    # past monthly plans
```

Read the past plans, newest first, and the briefs of the made carousels. Together, newest first,
they make the topic history. Take the 50 most recent (a planned topic that was never made still
counts, because it's in the queue). For each, note the idea, the pillar, the funnel stage and
the content type.

From this history:
- **No repeats.** A new topic can't teach the same idea to the same pain as any of the last 50.
  The same theme from a clearly new angle is fine (another pain, another flow, a different life
  situation), but write the nearest old topic and the difference in the topic's "Not a repeat" line.
- **Rebalance.** If the history leans heavily on one pillar, funnel stage or content type, tilt
  this month the other way.
- **Follow-ups.** If Raghu tells you which past posts did well (saves, sends, keyword comments),
  plan a deeper or next-step topic on that theme. Don't guess engagement numbers.

## 3. Collect candidates (about 30, then cut to 15)

Draw from three sources, in this order of priority.

**A. Raghu's own points** (`../My_own_points.md`). These are what only he would say (dadfit.md
section 8), so they come first. Turn each point that isn't already covered in the last 50 into a
candidate, and quote the point in the topic's "Source" line. If the file is empty or every point is
used, say so in the summary and carry on. Never invent a point for him. When a point disagrees with
the Ideology, don't drop it: flag it in the summary for him to decide.

**B. Keyword and trait pairs** from the SubNiche file. A keyword is the phrase a dad types or
thinks; its traits are why it hurts. Build each candidate from one keyword, one negative trait (the
pain the cover names) and one positive trait (the lever the post pulls, such as "Responsive to
structure" or "Motivated by role-modeling"). Prefer HIGH keywords for TOFU, MEDIUM for MOFU, and use
LOW ones only for a MOFU science post.

The file files some keywords under the wrong subniche, so map them by meaning, using this
corrected fitness-only map:

| Pillar (share) | Subniche | Keywords |
|---|---|---|
| Workout (about 5 a month) | Skinny-fat recomposition | Lose dad bod; Belly fat loss for Indian men; Desk worker fitness transformation; How to lose love handles for men; Sedentary job health risks |
| | Time-crunched strength | 20-minute home workouts for dads; Minimum effective dose training; Making time for exercise with kids; Playing with kids without getting tired; 5 AM morning routine for dads; Fitness systems for busy professionals; Corporate employee fitness routine; How to workout with little sleep; Low-impact strength training (for men) |
| | Desk-worker posture and mobility | Desk job posture correction; Fixing lower back pain from sitting; Mobility exercises for desk workers; Picking up toddlers without back pain; Sedentary lifestyle exercises |
| Diet (about 5 a month) | Desi diet protein | Indian diet plan for weight loss; High-protein Indian vegetarian meals; Indian meal prep for busy parents; Quick office lunch ideas; Healthy snacks for desk jobs; Automating meal prep |
| | Skinny-fat recomposition (diet) | Skinny fat Indian diet; Low-carb diet for men; Managing weekend binge eating; Insulin resistance diet Indian; Reversing pre-diabetes naturally; High cholesterol diet plan Indian |
| Mental, fitness angle only (about 4 a month) | Stress and cortisol | Stress management for working men; Desk job stress relief; Corporate burnout recovery; Nervous system regulation for men; Men's mental health and fitness |
| | Sleep and recovery | Sleep quality tips for parents; Overcoming daily fatigue and low energy; Deep sleep optimization hacks; Energy management for parents |
| | Habit systems | Atomic habits for fitness; Data-driven fitness tracking; Sustainable fitness routines; Sustainable weight loss systems; Realistic dad fitness journey; Fitness mistakes busy dads make; Longevity training for dads |

Left out on purpose (family, not fitness): Work-life balance for Indian fathers; Juggling corporate
jobs and family; Time management for working parents; Active weekend hobbies with family; Leading by
example for kids.

The last slot of the 15 is a flex slot: give it to whichever pillar the last 50 topics short-changed,
or to one of Raghu's points.

Keyword guardrails:
- The keyword is the dad's question; the Ideology is the answer. When a keyword's usual answer
  goes against the Ideology ("Low-carb diet for men", "fat-loss foods", spot reduction), make it a
  myth-bust instead of endorsing it.
- Medical keywords (pre-diabetes, insulin resistance, cholesterol, back pain) stay at the level of
  fundamentals and say "check with your doctor". No "reverse", "cure" or "fix" promises (dadfit.md
  section 8).

**C. Gaps and the month.** Pillars from dadfit.md section 7 missing from the last 50, plus the
month's life situation from step 1.

## 4. Choose the 15 and give each a job

### The month's mix

| Axis | Target for 15 topics | Why |
|---|---|---|
| Pillar (SubNiche, finance removed) | About 5 workout, 5 diet, 4 mental (fitness angle only), 1 flex | The SubNiche split 35/35/25 rescaled without the 5% finance |
| dadfit.md section 7 angles (overlap the above) | At least 1 Raghu's story, 1 life situation, 3 myths | Story builds trust from strangers; life situations show where the consult helps; myths travel |
| Content type (Content based flows.md) | About 7 Educational, 4 Storytelling, 4 Authority | Teach most posts; story holds attention best; authority shows he knows what he's doing |
| Funnel | About 6 TOFU, 6 MOFU, 3 BOFU | Cold start: reach strangers first (dadfit.md section 11), but give each month a path to the paid side |

Treat the targets as a guide, not a quota: move one or two if the history or Raghu's points call
for it, and say why in the summary.

### Funnel stages: what each one must achieve

Check dadfit.md section 5 for which CTAs are live **today**. Never use one it marks "No".

| Stage | The job | A dad should... | Signal it worked | CTA (if live in dadfit.md) | Fits best |
|---|---|---|---|---|---|
| **TOFU** | Reach desk dads who don't follow DadFit | think "this is me" within a second, and send it to a friend or save it | Sends, saves, reach outside followers, profile visits | "Send this to a dad who..." or "Save this for..." | Myths, mistakes, swaps, quick lists, relatable struggles, identity essays |
| **MOFU** | Turn a viewer into someone who acts on a free DadFit tool | learn one fundamental in full and want to apply it to himself | Keyword comments (ASSESS, PLAN or DIET), later newsletter sign-ups | Comment ASSESS, PLAN or DIET (DIET shares the YouTube diet video); the newsletter once it's live | How-tos, plans, science explainers, rules, principles |
| **BOFU** | Show where the free answer stops and his own life decides it | see that his schedule, kids, injury or food at home change the answer, and that DadFit helps with exactly that | CALL comments and DMs asking for help | Comment CALL, **only once dadfit.md marks it live**. Until then use ASSESS and write "CALL once live" next to it | Life situations, Raghu's story with "what would change for you", contrarian authority |

Never a CTA: the community, prices, "DM me for a personal plan" (dadfit.md section 5).

**Build ladders.** Make 3 of the month's themes into a ladder: a TOFU post opens the theme, a MOFU
post a few days later teaches it, and where it fits a BOFU post shows how it plays out in a real
dad's life. The other topics stand alone. Ladders make the funnel work; standalone posts keep
variety.

### Content type, flow and label

For each topic pick the flow from Content based flows.md, and the kit label create-carousel will
use (kit section 7):

| Flow (Content based flows.md) | Template | Kit label |
|---|---|---|
| Educational: Problem, Solution, CTA | 1 Myth-busting | MYTH |
| | 2 Step-by-step | HOW-TO or PLAN |
| | 3 Problem, agitation, solution | HOW-TO or SCIENCE |
| | 4 Do's and don'ts | MISTAKES or SWAP |
| | 5 Principle as authority | RULES or SCIENCE |
| Storytelling: Exposition, Rising action, Climax, Resolution | 1 Hero's journey | STORY |
| | 2 Win, loss, lesson | STORY |
| | 3 Belief shift ("I used to believe") | ESSAY or STORY |
| | 4 Man in a hole | ESSAY |
| Authority: Before, After, Process, CTA | 2 Personal before and after (Raghu's own) | STORY |
| | 4 Contrarian authority | TRUTH or ALERT |
| | 1 Case study, 3 Pattern across clients | **Locked.** Only with a real consult story, the client's permission and no identifying details (dadfit.md section 7). Never invent one |

Content based flows.md times its sections in seconds because it was written for reels. On a
carousel each section becomes a run of slides; create-carousel handles that.

### Every topic must pass

1. A desk-job dad 30-45 thinks "this is me" in under a second (dadfit.md section 7).
2. It teaches one fundamental that the Ideology covers, and you can name the Ideology section.
3. It names where the answer depends on the person (his schedule, his kids' ages, an injury, the
   food at home). For TOFU this can be a single line; for BOFU it's the whole point.
4. It has Raghu's part: a fact from dadfit.md section 12 (96 to 63 kg, the Erawan hike, 5-6 gym days
   down to 3-4 after marriage, 5:30 am workouts around his son's sleep, the desk job, NASM), one of
   his own points, or a marked spot like `[RAGHU: a wedding where this happened to you]`. Never
   make up a story, number or client for him.
5. It sells nothing that isn't in dadfit.md section 4: no programs, challenges, e-books or
   "transformation in 30 days".
6. It isn't a repeat of the last 50 (step 2).
7. If it's a mental topic, its lesson is about fitness, not family (step 0).

## 5. Order the month

- Spread the 15 evenly, one every 2 days (dadfit.md section 6), so most months end with a free day or two. Give each a suggested date and weekday; Raghu
  moves them as he likes.
- Open the month with a strong TOFU. Put the seasonal topic a few days before the season or festival.
- Avoid two posts in a row from the same pillar or the same funnel stage where you can.
- In a ladder, keep the steps 2-6 days apart, in order TOFU, MOFU, BOFU.
- Put Raghu's story post mid-month, not first: strangers trust a story more once they've seen a few
  useful posts.

## 6. Write `Topics/YYYY-MM.md`

Write everything in plain keyboard characters, because the hooks go straight onto slides
(dadfit.md section 8): no section signs, middle dots, bullet characters, ellipsis characters,
em or en dashes, arrows, approx or times signs, ticks or stars. Use the format below exactly, so
create-carousel and next month's run can read it.

```markdown
# DadFit carousel topics: <Month YYYY>

Status: draft  (becomes "approved" after Raghu's review)
Planned on: <date>. Posts: 15. Live CTAs used: <from dadfit.md section 5>.

## Month at a glance

| # | Date | Topic | Pillar | Funnel | Flow / label | CTA | Status |
|---|---|---|---|---|---|---|---|
| T01 | Fri 1 Jan | ... | Diet | TOFU | Educational 1 / MYTH | Send | planned |

**Mix:** pillars 5 workout, 5 diet, 4 mental, 1 flex (<which>). Funnel 6 TOFU, 6 MOFU, 3 BOFU.
Types 7 educational, 4 story, 4 authority. Ladders: <theme A: T01 to T03 to T06>, <theme B: ...>, <theme C: ...>.
**This month:** <the season or festival and how the plan meets it>.
**Own points used:** <which, or "file empty">. **Left out on purpose:** <any target you moved, and why>.

## T01: <working title>

- **Date:** <weekday, date>
- **Pillar / subniche:** <pillar> / <subniche>
- **Persona:** <Overworked Desk Dad | Systems-Nerd Dad | Family-First Guilt-Driven Dad>
- **Keyword:** <keyword>. **Pain trait:** <negative trait>. **Lever trait:** <positive trait>
- **Content type:** <Educational | Storytelling | Authority>, template <n> <name>. **Kit label:** <MYTH ...>
- **Funnel:** <TOFU | MOFU | BOFU>. **CTA:** <exact CTA from dadfit.md section 5> <"(CALL once live)" if BOFU>
- **What this post must achieve:** <one sentence: after the last slide, a desk-job dad should feel or do ...>
  **Signal:** <sends / saves / ASSESS comments / ...>
- **The fundamental:** <the one idea, in a line>. Ideology: <section heading>
- **Where it depends on the person:** <what would change the answer for a particular dad>
- **Raghu's part:** <a dadfit.md section 12 fact, his own point, or [RAGHU: ...]>
- **Cover hooks (pick one later):** 1. <hook> 2. <hook> 3. <hook>  (kit section 6 formulas, 3-7 words, one charged word to box)
- **Flow sketch:** <3-5 beats in the template's order, one line each>
- **Source:** <own point "quoted" | keyword and trait | gap: pillar | season>
- **Not a repeat:** <nearest of the last 50 and how this differs, or "nothing close">
- **Ladder:** <theme and position, or "standalone">

## T02: ...
```

## 7. Checkpoint with Raghu (one review for the whole month)

Tell him briefly:
- the file path,
- the "Month at a glance" table,
- the ladders and the seasonal topic,
- which of his points you used, and any you flagged as clashing with the Ideology,
- every `[RAGHU: ...]` spot he'll need to fill (so he can start thinking),
- anything you couldn't follow (a mix target moved, BOFU running on ASSESS because CALL isn't live).

Then wait for his swaps. Apply them, re-run the checks in step 4 for the changed topics, and set
`Status: approved`. When a topic is later made into a carousel, set its row's status to the post
folder (for example `N007`), so the next month's history sees it.
