# DadFit Carousel Brand Kit

> **What this is.** The DadFit version of [Carousel Hook & Story Research.md](Carousel%20Hook%20%26%20Story%20Research.md). The research says *how* a carousel works: hook, cover, story flow, images. This file says *what that looks like for DadFit*: colours, type, layout, image style, cast, hooks, flows and CTAs.
>
> **Use both files together.** When making a carousel, follow the research for the method and this kit for every brand value. If they disagree, this kit wins.
>
> **What DadFit sells, which CTAs are live, voice and facts** come from [`dadfit.md`](../../dadfit.md), two folders up. It wins on those; this kit wins on everything visual.
>
> **Posted on:** Instagram (full carousel) and X (a 4-image cut). See §10.
>
> **Audience:** salaried Indian dads, 30–45, desk jobs, young kids (see `../Resources/SubNiche-Keyword-Traits.md`).

---

## 0. How to make one carousel (the order of work)

1. **Pick the content type** → it gives the blueprint, slide count, image plan and X cut (§7).
2. **Write the cover hook** with the research's rules (§1) and the DadFit hook bank (§6). Choose the **one** word or phrase that gets the green box.
3. **Write slide 2** (the re-hook). It must work as a cover by itself and end on "Here are the N…", a colon or an ellipsis.
4. **Write the body.** One idea per slide, **50–60 words max**, a bold last line on every slide, and never finish a thought on the slide you start it.
5. **Pick the CTA** by funnel stage: which one comes from `../../dadfit.md` section 5, how it looks from §9.
6. **Plan the images.** The cover plus **2–4 inner images**, no more (§1, §7). Cover first, then one concept → object per image slide (§8). Generate them, then do the re-colour pass.
7. **Set the type** in the layout (§4, §5).
8. **Run the QA checklist** (§11).
9. **Export:** the Instagram set (all slides), the X cut (4 images), the tweet text and alt text (§10).

---

## 1. Locked decisions

| Decision | Choice | Why |
|---|---|---|
| Background | **All light.** Warm off-white paper on every slide. No dark slides. | Research §0: a calm, magazine-style cover breaks the pattern in a busy feed, and a light post stands out in dark mode. |
| Accent | **One accent: DadFit Green `#34C363`** (the site green). It plays the role the red plays in the research. | One colour reserved for the single most charged word and the matching object in the image. |
| Image style | **Pencil/charcoal sketch**, monochrome with **one green object**, a recurring DadFit dad. | Research §2.2 Preset 1 and §2.4 recurring cast. |
| Real photos | **Only when Raghu asks for them** on a given carousel (§8.6). | Keeps the feed consistent, and keeps proof photos special. |
| Image budget | **The cover + 2–4 inner images per carousel.** Every other slide is text-only. | Cost: about $1–1.50 of image generation per carousel instead of $2–3. The text-only layouts (§5.2, §5.4–§5.8) are built to stand without a picture. |
| Canvas | **4:5, 1080 × 1350**, one file set for both platforms. | Works in the Instagram feed and on X. The Instagram grid crops it to 3:4 (§3). |
| X | **4-image cut** per carousel, with the rest of the story in the tweet text (§10). | X allows at most 4 images per post. |

---

## 2. Colour

### 2.1 Tokens

| Token | Hex | Role | Contrast on Paper |
|---|---|---|---|
| **Paper** | `#F2EFE8` | Background of every slide. Flat, no gradient. | — |
| **Paper Deep** | `#E7E2D8` | Inset cards, recap tables, and "breath" slides that alternate with Paper | — |
| **Ink** | `#141414` | Headlines, body text, sketch linework | 16.0 : 1 |
| **Graphite** | `#5E5B55` | Page counter, byline, captions, struck-through "wrong" text | 5.9 : 1 |
| **Rule** | `#CFC9BD` | Hairlines, table lines, card borders (decorative only) | — |
| **DadFit Green** | `#34C363` | **Fill only:** the highlighter box behind the charged word, the green object in the image, hand-drawn arrows and circles, the progress bar | 2.0 : 1 (**never use it for text**) |
| **Green Ink** | `#1E7A3C` | **Text only:** the italic serif payoff in a body headline, "✓" marks, big numbers. Use only at **28 px or larger**. | 4.7 : 1 |

**Text on the green box is always Ink** (8.0 : 1). White on green is 2.3 : 1 and is not allowed.

### 2.2 How the research's colour system maps to DadFit

| Research (Rishi / ThinkSchool) | DadFit |
|---|---|
| Cream ground `#ECE6D8` | Paper `#F2EFE8` (slightly cooler, so the green stays clean, not muddy) |
| Black type | Ink `#141414` |
| Red box behind the charged word (white or cream text) | Green box `#34C363` with **Ink** text |
| Red italic payoff in body headlines | Green Ink `#1E7A3C` italic |
| One red object per sketch | One green object per sketch |
| Hand-drawn red arrows and ovals | Hand-drawn green arrows and ovals |

### 2.3 Rules

- **One charged word per cover.** Exactly one green box. The green object in the image echoes it, so the eye goes from the green word to the green object to the rest.
- **At most two green moments per slide:** one in the type (box *or* Green Ink payoff) and one in the image.
- **Green means "look here", not "good".** The boxed word can be the pain ("DON'T LOSE WEIGHT"), the villain ("BISCUITS"), the number ("8,000") or the verdict. Pick the word that carries the charge, never a filler word.
- **No other colours.** No red for warnings, no gradients, no emoji, no stock icons in colour. A "wrong" item is shown with Graphite plus a strikethrough, not with red.
- The **logo** (`../Site/images/logo.svg`) appears **only on the CTA slide** as a sign-off (§4.4), with no tile or box. Its "DAD" is white in the source, so it is recoloured to Ink for the paper; "FIT" stays `#34C363`. It doesn't count as a green moment and never sets the palette.

---

## 3. Canvas and safe zones

```
1080 × 1350 (4:5)
┌──────────────────────────────────────┐  y=0
│  margin 80 px left/right             │
│  ── page counter (right) at y≈88 ──  │
│ ┌──────────────────────────────────┐ │  y=135  ← X / centre-square safe zone starts
│ │                                  │ │
│ │  headline starts at y ≥ 160      │ │
│ │                                  │ │
│ │                                  │ │
│ └──────────────────────────────────┘ │  y=1215 ← centre-square safe zone ends
│  footer row at y≈1270                │
└──────────────────────────────────────┘  y=1350
```

- **Instagram grid:** the profile grid shows posts at 3:4, so a 4:5 post loses about 34 px from each side. The 80 px side margin covers that.
- **X timeline:** multi-image posts appear as cropped tiles; the full image opens on tap. Keep the **cover hook and the green box inside the centre square (y 135–1215)**. The page counter and footer may be cropped; that's fine.
- **Squint test** (research §1.4): shrink the cover to about 120 px wide. It should read as 1 object + 1 green word + 1 block of black type. If it doesn't, cut elements.

---

## 4. Typography

Three families, all free on Google Fonts.

| Family | Job | Matches in research |
|---|---|---|
| **Anton** | Cover headlines, big numbers. Condensed caps. | Rishi's "Anton-style condensed caps" |
| **Instrument Serif** (regular + italic) | Body-slide headlines, italic promise lines, italic payoffs, pull quotes | Rishi's serif headline and italic promise line |
| **Inter** (400 / 600 / 700) | Body copy, kickers, byline, counter, tables. Also the website's font. | Rishi's tracked small caps and sans body |

### 4.1 Sizes at 1080 × 1350

| Element | Font | Size | Style | Colour |
|---|---|---|---|---|
| Page counter (right) | Inter 600 | 22 px | `03 / 09`, tabular numbers | Graphite |
| Cover headline | Anton | 120–140 px | ALL CAPS, line-height 1.0, 3–7 words, max 4 lines | Ink |
| Green box (cover) | — | The boxed phrase sits on **its own line** as an inline block (line-height 1.0, 0.06 em space above and below, padding 0.12 em left/right, no radius), so the box never covers the lines next to it | — | Fill `#34C363`, text Ink |
| Cover promise line (optional) | Instrument Serif *italic* | 46–54 px | Sentence case, 1 line | Ink |
| Byline | Inter 600 | 20 px | `BY RAGHU AT DADFIT`, tracking 0.18 em | Graphite |
| Kicker (body) | Inter 600 | 22 px | `STEP 02`, `MYTH`, `FOR EXAMPLE`; plain words, no symbol in front | Graphite |
| Body headline | Instrument Serif | 64–78 px | Sentence case; the payoff phrase in *italic* Green Ink | Ink |
| Short rule under headline | — | 64 × 3 px | — | Ink |
| Body copy | Inter 400 | 32–36 px | line-height 1.35, 1–3 short lines | Ink |
| Bold closer | Inter 700 | 34–38 px | last line of the slide | Ink |
| Big stat | Anton | 180–260 px | one number per slide | Ink, or Green Ink for the "after" number |
| Footer (body slides) | Inter 600 | 18 px | `dadfit.in` bottom-left | Graphite |

### 4.2 Two-tier headline (from ThinkSchool, optional on covers)

A small Ink setup line in Inter 700 at 40 px ("THE ₹40 HABIT"), then a big Anton payload line inside the green box ("KILLING YOUR KNEES").

### 4.3 Text rules

- Cover: **3–7 words**. Slide 2: one or two sentences. Body: **50–60 words max**.
- Use Indian context in words and numbers: ₹, kg, roti, dal, idli, chai, biscuits, Saturday biryani, two-wheeler, standup at 9:30.
- Numbers are specific (research rule 7): "8,000 steps", "96 kg to 63 kg", "3 days a week", "₹99". Never "lots" or "some".
- **Plain keyboard characters only** in anything that gets published (slides, caption, tweet, alt text). No §, ·, •, …, em or en dashes, arrows (→), ≈, ×, ✓ or ★ typed into the copy: they read as machine-written. Use a hyphen for ranges ("3-4 days"), a comma, colon or full stop instead of a dash, "..." instead of "…", "to" or "then" instead of an arrow, "about" instead of ≈, and "-" for a list in the tweet. The green tick and chain arrow that a layout draws (§5.7) are design marks, not typed text.
- Never set text inside generated images. All type is set in the template.

### 4.4 Brand marks

| Mark | Where | How |
|---|---|---|
| **Logo** | CTA slide only (bottom-right) | `../Site/images/logo.svg` at 176 px wide, no tile, no box. Recolour "DAD" from white to Ink `#141414` for the paper; keep "FIT" `#34C363`. Not on the cover: the byline carries the brand there, and the green box keeps all the attention. |
| **Byline** | Cover, under the headline | `BY RAGHU AT DADFIT` |
| **Page counter** | Every slide | Top-right only: `03 / 09`. **Nothing at the top-left**: no issue number, no content-type label (Rishi's "N° 14 — ESSAY" means nothing to a desk dad). The running number and the §7 label live in the folder name and `script.json`. |
| **Footer** | Body slides | `dadfit.in` bottom-left |
| **Progress bar** (optional, for long essays) | Every slide | 4 px Green bar at the very top, its width = slide / total |

---

## 5. Slide layouts

Every slide uses the same 80 px margins and the same page counter. **Alternate something on every swipe** (research §3.5): Paper ↔ Paper Deep, sketch slide ↔ text-only slide, text-top ↔ image-top.

### 5.1 Cover (template A)

```
                                                01 / 09
                                                            ← y≈160
DESK DADS
[■ DON'T LOSE ■]                                ← green box, Ink text
WEIGHT FROM GYM.
*It's the 10 hours in the chair.*               ← optional italic promise
BY RAGHU AT DADFIT

        [ sketch: mono + ONE green object ]     ← lower 40–55%, may overlap
                                                   the last headline line
```

- About half the canvas stays empty.
- **Vertical budget:** the headline, promise line and byline must end by **y ≈ 760**. The sketch fills y 760–1240. If the headline runs to 4 lines, drop the promise line (move it to slide 2) or set the headline at 120 px.
- **Overlap trick** (research §2.1 step 5): cut out the top of the subject and layer it over the last headline line.
- No "swipe →", no arrows, no emoji. The page counter is the only swipe cue.

### 5.2 Re-hook (slide 2)

Text only or proof only (a screenshot, a number, a before/after). Instrument Serif headline at 72–84 px with the italic Green Ink payoff, plus 1–2 Inter lines. It ends on "**Here are the 5…**", a colon or an ellipsis. Use Paper Deep so it reads as a new beat after the cover.

### 5.3 Body (sketch slide)

```
STEP 02                                         03 / 09
Walk after *every meal.*                        ← serif + Green Ink italic
───
10 minutes after lunch flattens the sugar spike
that makes you sleepy at 3 pm.
**You don't need a gym for this one.**           ← bold closer

        [ sketch, lower 45–60% ]
dadfit.in
```

### 5.4 Body (text-only "breath" slide)

Paper Deep background. One line, alone, in Instrument Serif at 84–110 px, centred vertically. Use it for the beat in setup → beat → payoff (research §3.4).

### 5.5 Contrast slide (myth vs truth, before vs after)

Two columns or two rows on one Paper Deep card. The losing side is in Graphite with a strikethrough and "✕". The winning side is in Ink with a "✓" in Green Ink. Only the winning side may carry the green.

### 5.6 Stat slide

One big Anton number (Ink), one Inter line under it, and a hand-drawn green circle or arrow on the number that matters. If the number comes from outside DadFit (a study, a survey), put the source in Graphite at 18 px. DadFit's own numbers (the Ideology, Raghu's facts) get no source line.

### 5.7 Recap (the save slide)

A Paper Deep card with a table, a checklist or an arrow chain (`SIT LESS → WALK → LIFT → [SLEEP]`). Only the last item is in the green box. Small or no image.

### 5.8 Bridge

One slide that names the real bottleneck ("This is the plan. *Doing it after a 10-hour day is the hard part.*"). Instrument Serif. A small bridge object (§8.4) is optional.

### 5.9 CTA

```
                                                09 / 09
If you're a desk dad who wants the
plan without the gym guilt,

COMMENT THE WORD                                ← Inter 700, 40 px
[■ "PLAN" ■]                                    ← Anton 160 px in green box
*and I'll send you my 3-day desk-dad routine.*  ← Instrument Serif italic

        [ sketch that puns on the keyword ]
                                     DADFIT       ← logo.svg, DAD in Ink
```

---

## 6. Hooks for DadFit

The research's rules (§1.1) and formula banks (§1.2) apply as written. The examples below show each formula in DadFit's voice. `[ ]` = the green box.

| Formula (research §1.2) | DadFit example |
|---|---|
| Contrarian paradox | DESK DADS `[DON'T LOSE]` WEIGHT IN THE GYM. |
| "Nobody" gap | THE FAT-LOSS HABIT `[NOBODY]` TELLS DADS ABOUT |
| Number listicle | `[5 FOODS]` *in your fridge that keep* THE BELLY |
| Versus / contrast | GYM DAD **VS** `[FIT DAD]` |
| "I stopped" | I STOPPED `[RUNNING]` TO LOSE WEIGHT. *Here's what I do instead.* |
| Borrowed icon | THE `[TIFFIN]` RULE |
| Concession-twist | YOU CAN SKIP THE `[GYM.]` *But you cannot skip this.* |
| Absurd time box | HOW TO WORK OUT `[BEFORE]` YOUR KID WAKES UP, IN 20 MINUTES |
| "The Science of…" | `[THE SCIENCE]` OF THE DESK-JOB BELLY |
| Trend alarm | THERE'S A SHIFT IN HOW `[DOCTORS]` TALK ABOUT BELLY FAT |
| Emotional verdict (ThinkSchool) | What a `[Waste!]` (over a sketch of an unused treadmill used as a clothes rack) |
| X's danger noun | YOUR CHAI'S `[SUGAR BOMB?]` |
| Escalation | END OF `[YOUR KNEES?]` |
| Superlative failure | THE BIGGEST `[MISTAKE]` DADS MAKE AFTER 35 |
| Irony / slogan against itself | "HEALTHY" `[DIGESTIVE]` BISCUITS |
| Who-gap | HE LOST 33 KG `[WITHOUT]` A DIET PLAN |
| Role-swap | WHAT I'D CHANGE THIS WEEK IF I RAN YOUR `[DINNER PLATE]` |

**Hook checks before you lock it:**
1. Does a desk-job dad think "this is me" in under a second? (Research rule 1.)
2. Is it a verdict, with the explanation saved for slide 2? (Rule 2.)
3. Does the green box sit on the charged word? (Rule 5.)
4. If the claim is extreme, is it hedged with "?"? (Rule 6.) This matters for health claims.
5. Does the sketch change the meaning of the words? (Rule 8.)
6. Does slide 2 add something the cover didn't say? (Rule 11.)

**Health-claim guardrail:** never promise a medical result ("cures diabetes", "lose 10 kg in 10 days"). Hedge, cite, or frame it as your own experience ("How I lost…").

---

## 7. Content types → story flow

Each content type uses a blueprint from the research (§3.2). The **label** names the carousel's folder and `script.json` type; it is not printed on the slides.

**Image plan** = the cover sketch plus the 2–4 inner images it gets (§1). Spend them in this order: the "aha" slide that is also in the X cut → the turning point or emotional peak → the CTA pun sketch → one body slide every 3–4 text slides. Keep the rhythm on text-only stretches with Paper ↔ Paper Deep and text-top ↔ image-top (§5).

| Content type | Label | Blueprint (research §3.2) | Slides | Image plan | X cut (4 images) |
|---|---|---|---|---|---|
| **Myth-bust** | MYTH | X vs Y definition | 8 | Cover + 2–3: the strongest myth slide, the CTA pun; optionally one truth slide. Other contrast slides text-only | Cover · slide 2 · contrast slide · CTA |
| **Mistakes list** | MISTAKES | Teardown comparison (bad ✕ vs good ✓) | 8 | Cover + 2–3: the worst mistake, the CTA pun; optionally the fix that matters most. ✕/✓ cards text-only | Cover · best ✕/✓ card · recap · CTA |
| **How-to / plan** | HOW-TO | Numbered steps | 10 | Cover + 3–4: the 2–3 steps whose concept is hardest to picture in words, plus the CTA pun. Other steps text-only | Cover · slide 2 · recap · CTA |
| **Habits / rules** | RULES | Rule → example couplets | 11–13 | Cover + 3–4: the most important 2–3 rule slides, plus the CTA pun. Other rules and every example slide text-only | Cover · rule 1 · recap · CTA |
| **Quick list** | LIST | Bold-sans list | 5 | Cover + 2: one list slide and the CTA pun | Cover · list 1 · list 2 · CTA |
| **Science explainer** | SCIENCE | Insight essay / Framework + worksheet | 8–13 | Cover + 2–4: one framework diagram, a proof prop for the key stat, the CTA pun. Stat slides are type-only (§5.6) | Cover · stat slide · framework · CTA |
| **My story / transformation** | STORY | Narrative essay + story arc (research §3.3) | 10–15 | Cover + 3–4: the turning point, the low point or the proof moment, and the CTA (**real photos only if Raghu asks**, counted in the same budget). The rest carried by breath and serif slides | Cover · turning-point slide · proof slide · CTA |
| **Food swaps (desi)** | SWAP | Contrast-pair meme ("what I ordered │ what I eat now") | 6–8 | Cover + 3–4: the same sketch scene on the best 3–4 pairs, only the plate changes. Other pairs and the CTA text-only | Cover · 2 best pairs · CTA |
| **Template / resource** | PLAN | Resource dump / Tutorial | 9 | Cover + 2: one sketch introducing the tables, the CTA pun. Fill-in tables text-only | Cover · one table · recap · CTA |
| **Exposé** | TRUTH | ThinkSchool exposé ("What the ads aren't telling you") | 8–10 | Cover + 3–4: a proof prop on the 2–3 strongest hidden-truth slides, plus the CTA pun | Cover · hidden-truth slide · what-to-do · CTA |
| **Dad identity / emotion** | ESSAY | Connective essay | 6 | Cover + 3–4: slide 2, the climax, the CTA, and optionally one more beat. The rest are breath slides | Cover · slide 2 · climax · CTA |
| **Trend / news** | ALERT | Trend alarm | 4–6 | Cover + 2: the cause slide (a proof prop) and the solution or CTA. The stat is type-only | Cover · cause · solution · CTA |

**Every flow follows the research skeleton (§3.1):** Cover → Re-hook → one idea per slide → Recap → Bridge → CTA. Deliver what the cover promised **by slide 3**.

**Wrap tips in your story** (research §3.3). Weak: "How to lose belly fat." Strong: "How I went from 96 to 63 kg with a desk job and a toddler, and the 3 habits you can copy."

---

## 8. Image system

### 8.1 Workflow (research §2.1, unchanged)

1. Generate the image only: **no text, no letters, no numbers, no logo**.
2. Generate it on a flat Paper background, or as a transparent PNG.
3. **Re-colour pass:** set the background to exactly `#F2EFE8` and the green object to exactly `#34C363`. Models drift towards lime or teal.
4. Place it in the template. Use the overlap trick on the cover.
5. Squint test; pick the best of 2–3 variants.
6. **Generate the cover first.** Use it as the style reference (`--sref` or reference image) for every inner slide of that carousel.

### 8.2 The DadFit style block (paste word for word)

```
Editorial hand-drawn pencil and charcoal sketch, loose expressive cross-hatching,
smudged graphite shadows, a few scattered ink splatter specks, monochrome black and
grey EXCEPT one single object in flat fresh green (#34C363), isolated on a plain flat
warm off-white paper background (#F2EFE8), no frame, edges fading out softly,
subject in the lower half of a 4:5 portrait canvas, top half completely empty for
text, New Yorker / storyboard illustration feel, Indian everyday setting,
no text, no letters, no numbers, no logo
--ar 4:5 --style raw --no text, gradient, colour except green
```

For GPT Image or Nano Banana, drop the `--` flags and add "4:5 portrait".

**Prompt formula:** `[SUBJECT doing METAPHOR] + [the ONE green object] + style block`

### 8.3 Recurring cast

| Character | Prompt line | Rules |
|---|---|---|
| **The DadFit Dad** | "an Indian man in his mid-30s, short black hair, short trimmed beard, slightly soft belly, plain crew-neck t-shirt in flat green (#34C363), dark track pants, white sneakers" | Seen from behind or in three-quarter view, face never detailed. When he appears, **his t-shirt is the only green**. |
| **The desk-dad hand** | "a man's forearm in a rolled-up light-grey office-shirt sleeve with a plain steel wristwatch, entering from the right edge, [doing the action]" | The sleeve stays grey; the object the hand touches is green. Use it for placing, lifting, pouring, pressing, writing, switching off. |
| **The kid** | "a small child about four years old, seen from behind" | Never green, never a visible face. Always with the dad, never alone. |
| **Ink splatter** | One reusable PNG | Bottom-left on every sketch slide, ~60% opacity. |

**As a series goes on, the green gets smaller** (research §4.1 rule 6): t-shirt → sneaker laces → wristband → a single green tick on a calendar.

**Indian setting kit** (pick from these so the feed feels local): steel tiffin, chai glass, Marie/digestive biscuit packet, pressure cooker, banana leaf, office swivel chair, laptop on a dining table, two-wheeler, apartment balcony, school bag, cricket bat, rangoli doorstep, auto-rickshaw, temple steps, staircase in an apartment block.

### 8.4 Concept → object library (DadFit)

The green part is in brackets. Reuse the research's library (§4.2) for general ideas (time, system, opportunity, consistency, long game).

| Concept | Object |
|---|---|
| Desk job / sitting too long | Office swivel chair with a deep body-shaped dent (green seat cushion) |
| Belly / visceral fat | Leather belt with stretched holes (green buckle) |
| Calorie deficit | Old dial weighing scale (green needle) |
| Protein | Open steel tiffin, three compartments (green dal katori) |
| Desi diet done right | Banana-leaf meal, rice pushed aside (green leaf) |
| Hidden sugar | Chai glass beside a biscuit packet (green biscuit packet) |
| Weekend binge | Biryani handi with lid off (green lid) |
| Eating out / weddings | Buffet plate piled high (green plate rim) |
| Walking / steps | Pair of worn sneakers by the door (green laces) |
| Walk after meals | Dad walking on an apartment terrace at night (green t-shirt) |
| Strength training | A single dumbbell on a living-room floor (green plates) |
| Progressive overload | Barbell with plates stacking up (top plate green) |
| Home workout | Yoga mat unrolled between toys (green mat) |
| Workout before kid wakes | Alarm clock at dawn beside a sleeping child's bed (green clock hands) |
| Time-crunched dad | Hourglass, almost empty (green sand) |
| Minimum effective dose | Medicine measuring cup, small fill (green liquid) |
| Back pain / posture | Spine-shaped chair backrest (green lumbar cushion) |
| Knees | Staircase in an apartment block (green handrail) |
| Mobility | Rusty door hinge being oiled (green oil can) |
| Sleep | Bed with a phone face-down on the side table (green pillow) |
| Stress / cortisol | Pressure cooker whistling (green weight) |
| Habits | Wall calendar with a chain of ticks (green marker resting on it) |
| Motivation vs discipline | Burnt-out matchstick beside a steady oil lamp (green lamp) |
| Start small | One sprout cracking through concrete (green sprout) |
| Plateau | Flat endless road on a plain (green-shirted dad walking) |
| Fundamentals | House foundation of bricks (one green brick) |
| Fad diets / myths | Snake-oil bottle on a shelf (green bottle) |
| Supplements | Open pill organiser, mostly empty (one green capsule) |
| Doctor's warning | Stethoscope on a lab report (green tubing) |
| Blood test | Test-tube rack (one green tube) |
| Heart health | Thin ECG line across the frame (green line) |
| Turning 35 / 40 | Birthday cake with candles (one green candle) |
| Role model for kids | Kid copying dad's push-up on the floor (dad's green t-shirt) |
| Present dad | Dad carrying kid on his shoulders at a park (green t-shirt) |
| Energy | Phone charger cable plugged into a man's chest (green plug) |
| Tracking | Small notebook with a pencil (green pencil) |
| Body recomposition | Sculptor's clay bust being reshaped (green clay) |
| Fat loss is maths | Balance scale (green pan) |
| Recovery / rest day | Parked bicycle against a wall (green bicycle) |
| Commute | Two-wheeler in traffic (green helmet) |
| Screen time | Laptop open at night (green sticky note on the lid) |
| Lifestyle inflation (money) | EMI-stamped shopping bags (green piggy bank) |
| SIP / long-term wealth | Coin jar with a seedling growing from it (green seedling) |
| Insurance / safety net | Umbrella over a family (green umbrella) |

**ThinkSchool-style proof props** (stat slides): a falling or rising line chart with a hand-drawn green arrow at the turning point; before/after bands of the same body or the same plate.

### 8.5 Prompt templates by slide type

| Slide type | Template | Example |
|---|---|---|
| Cover | `[subject doing metaphor] + [one green object]` | "A tired Indian man in his mid-30s seen from behind, slumped in an office swivel chair at a desk at night, the chair seat deeply dented, **green seat cushion**" + style block |
| Body: concept | `[literal object for the slide's key noun] + [one green part]` | "A single dumbbell on a living-room floor beside scattered toy blocks, **green plates**" |
| Body: action | `[desk-dad hand entering from the right] + [action] + [green object]` | "…hand pouring dal from a steel ladle into a **green katori**" |
| Body: contrast | Same object, two states, side by side | "Left: a brand-new pair of sneakers still in the box. Right: the same pair worn and muddy, **green laces**." |
| Body: journey | The DadFit Dad in a scene, seen from behind | "…walking up a long staircase in an apartment block, **green t-shirt**" |
| Recap | None, or a small system object | "Interlocking gears, **largest gear green**" |
| Bridge | The obstacle or the opening as an object | "An apartment door half open at dawn, **green door**" |
| CTA | A pun on the keyword (§9) | "A cloth measuring tape coiled on a table, **green tape**" (ASSESS) |

### 8.6 Real-photo mode (only when Raghu says so)

- **Treatment:** cut out the person, convert to black and white (high contrast, light grain), place on Paper. Never recolour clothes.
- **The green accent** becomes a hand-drawn green circle, arrow or underline drawn over the photo, or a green-box label.
- **Before/after:** two photos the same size, side by side. Label the "before" in Graphite (`2019 · 96 KG`) and the "after" in a green box (`2025 · 63 KG`).
- **Kids:** crop or turn the child's face away.
- Optional alternative: convert the photo to a hedcut/engraving (research §2.2 Preset 3) to match the sketch feed.

---

## 9. CTAs

**Which CTA to use, what each keyword delivers and whether it's live: [`dadfit.md` section 5](../../dadfit.md).** That file is the source of truth for what DadFit sells. This section covers how a CTA is built and drawn.

The research (§3.6) uses one CTA per post, **COMMENT THE WORD "KEYWORD"**, answered with an auto-DM, and reuses each keyword word for word so they form a ladder.

| Stage | CTA | Keyword | CTA sketch (pun) |
|---|---|---|---|
| **TOFU** | Send or save | — ("Send this to a dad who...", "Save this for Monday") | A paper plane (green), or a bookmark ribbon (green) |
| **MOFU** | Comment keyword | **"ASSESS"** | A cloth measuring tape (green tape) |
| **MOFU** | Comment keyword | **"PLAN"** | A rolled blueprint (green ribbon) |
| **MOFU** | Comment keyword | **"DIET"** (the YouTube diet video) | A steel tiffin carrier (green lid) |
| **BOFU** | Comment keyword | **"CALL"** | An old rotary phone (green receiver) |

- **Retired:** "START". It pointed to DadFit Foundations, which was dropped. Don't use it.
- **New keywords** (the newsletter's, for example) get a row and a pun sketch here once dadfit.md marks them live.
- **Qualify first:** "If you're a desk dad who...".
- **The keyword must deliver a real resource.** Pure engagement bait can be held back from non-followers (research §5).
- On X, use the X version of the CTA (§10.3).
- Phrasing ideas by funnel stage: `../Resources/CTA Table.md`. Where it disagrees with dadfit.md, dadfit.md wins.

---

## 10. X adaptation

### 10.1 The 4-image cut

X allows **4 images per post**. From each Instagram carousel, export 4 slides in this order (per content type, see §7):

1. **Cover.** Unchanged.
2. **The best "aha" slide.** Usually slide 2 or the strongest body or stat slide.
3. **The save slide.** Usually the recap.
4. **The CTA (X version).** See §10.3.

Remove the page counter (`03 / 09`) from the X images, or replace it with `1 / 4` to `4 / 4`. The cut must make sense on its own.

### 10.2 Tweet text

- **Line 1** = the slide-2 sentence (the explanation half of the hook). The cover image is the verdict; the text explains.
- Then 2–4 short lines with the body's key points, ending on the bold closer.
- **280 characters max** if the account isn't Premium. For longer stories, post a thread: 1 tweet per body slide, text only, with the 4 images on the first tweet.
- **Alt text on every image:** the slide's text, typed out. It helps accessibility and search.

### 10.3 X CTA slide

The same layout as §5.9, with different words:
- TOFU: "**Repost** this for a dad who needs it." / "**Bookmark** this for Monday."
- MOFU/BOFU: "**Reply** \"PLAN\" and I'll DM you…" (answered manually or with a DM tool), or "Link in the reply below."

---

## 11. QA checklist (before posting)

**Cover**
- [ ] 3–7 words, exactly one green box, Ink text on it
- [ ] The green object in the image echoes the boxed word
- [ ] Squint test passes at about 120 px wide
- [ ] The hook sits inside the centre square (y 135–1215)
- [ ] No emoji, no "swipe →", no gradient, no text inside the generated image
- [ ] No AI-looking symbols in the copy (§, ·, •, …, dashes, arrows): `validate.py` flags them

**Every slide**
- [ ] One idea, ≤ 60 words, bold last line, thought left open where possible
- [ ] At most 2 green moments (type + image)
- [ ] No green text below 28 px; small text is Ink or Graphite only
- [ ] Background exactly `#F2EFE8` or `#E7E2D8`; image green exactly `#34C363`
- [ ] Something alternates from the previous slide (background, image vs text, top vs bottom)

**Story**
- [ ] Slide 2 works as a cover by itself and ends on "Here are…", a colon or an ellipsis
- [ ] The cover's promise is delivered by slide 3
- [ ] Recap slide is worth saving
- [ ] One CTA, matched to the funnel stage; the keyword is marked live in `../../dadfit.md` section 5 and delivers something real
- [ ] Image budget: the cover + 2–4 inner images, spent on the slides that need a picture most
- [ ] No unhedged medical claim

**Export**
- [ ] Instagram: all slides, 1080 × 1350 PNG, music added when posting
- [ ] X: 4-image cut, counters removed or renumbered, tweet text ≤ 280 characters, alt text on every image

---

## 12. Open items

- **CTA keywords:** which ones are live is tracked in `../../dadfit.md` section 5. Set up the auto-DM before the first post that uses each one.
- ~~**Logo green vs accent green.**~~ Resolved: the site's `logo.svg` already uses `#34C363` for "FIT"; the lime only exists in the old `Dadfit logo.jpg`.
- **X crop:** the centre-square safe zone is a cautious rule. Check how the first few posts render in the X timeline on mobile and loosen it if the whole image shows.
- **Image model:** the style block is written for Midjourney with flags. Test the same block in your chosen model (research §2.1 model table) and lock one model per series.
