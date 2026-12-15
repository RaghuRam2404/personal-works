# Instagram Carousels: Hooks, Cover Images, Story Flow, Inner-Slide Images

> **What this is.** A merge of two teardowns, focused on Instagram carousels:
> - [therishishine/RESEARCH_REPORT.md](therishishine/RESEARCH_REPORT.md): 20 Instagram carousels (179 slides) from @therishishine. Source of the **slide architecture, writing rules and sketch-metaphor image system**.
> - [thinkschool/ThinkSchool Hook Research.md](thinkschool/ThinkSchool%20Hook%20Research.md): 20 ThinkSchool YouTube thumbnails and titles. Source of the **verdict/stakes hooks, the thumbnail ↔ title split and the photoreal metaphor prompts**. Where it's applied to carousels, the thumbnail maps to the cover and the title maps to slide 2.
>
> **The four parts:**
> 1. Hook content (the cover words)
> 2. Image-gen prompts for the cover
> 3. Story flow (slide 2 to the CTA)
> 4. Image-gen prompts for the inner slides
>
> Examples are quoted from the source files. "R-postN" = Rishi post N. "TS-N" = ThinkSchool thumbnail N.

---

## 0. TL;DR: where the two systems agree

1. **Both covers read like a magazine, not an ad.**
   - Light neutral ground (Rishi cream `#ECE6D8`; ThinkSchool off-white/cream/parchment on 17 of 20).
   - Black type.
   - **One red**, reserved for the single most charged word (Rishi `#D8342A`; ThinkSchool `#C8102E`–`#E0251B`).
2. **The words judge; the next step explains.**
   - ThinkSchool: thumbnail = **verdict or stakes** ("TIME BOMB!", "What a Disaster!"), title = **question and explanation**.
   - Rishi: cover = a one-line hook, **slide 2 = a second hook** that names the problem and promises the payoff.
   - Merged rule: **cover = verdict + one image; slide 2 = the explanation that opens the loop.** Slide 2 must also work as a cover alone, because Instagram re-serves skipped carousels from slide 2.
3. **Short cover text, one highlighted phrase.** ThinkSchool uses 2–4 words; Rishi uses 3–7. The red phrase is the pain point, the villain, the number or the verdict, never a filler word.
4. **Paradox is the engine.** ThinkSchool: ₹2 ↔ collapse, crime ↔ billions. Rishi: "SMART PEOPLE DON'T GROW", "YOU CAN COPY THE BUSINESS. *But you cannot copy…*".
5. **One image, one metaphor.** ThinkSchool: airline in chains, IPO as a lit bomb, snake eating its own plane. Rishi: empty chairs for "don't grow", a blank canvas for "Canva", one red fingerprint for "uncopyable". The image must be readable in under a second.
6. **Monochrome + one red object.** Rishi's sketches are black and grey except one red object that echoes the red word. ThinkSchool keeps everything desaturated except red.
7. **Generate the image without text; set the type yourself.** Both recommend it: image models still misspell, and the type hierarchy is the brand.
8. **Story flow: Cover → Re-hook → one idea per slide → Recap → Bridge → CTA.** Never finish a thought on the slide you start it.

---

## 1. Hook content

### 1.1 Merged rules

| # | Rule | Source | Example |
|---|---|---|---|
| 1 | **Say who it's for** | Rishi (R-post12) | "If it's trying to reach everyone, it'll reach no one." · "EDUCATING DOESN'T WORK" → "STOP CREATING EDUCATIONAL CONTENT." |
| 2 | **Verdict, not explanation** | ThinkSchool (A1) | "What a Disaster!", "FAILURE", "DEADLIEST BUSINESS". The *why* lives elsewhere. |
| 3 | **Open a curiosity gap** | Both | "CONTENT I SEE NOBODY CREATING (PART 3)" · "HE KILLED CORRUPTION" (who is "he"?) |
| 4 | **Take a contrarian stand** | Rishi | "FCK CREATING, START DOCUMENTING". "Makes people question their current situation. People who already like the take feel heard." |
| 5 | **Highlight exactly one phrase** | Both | Rishi's red box behind NOBODY, DON'T GROW, CANVA. · ThinkSchool's red DISASTER box, red "BOMB", red "KING". |
| 6 | **Hedge extreme claims with "?"** | ThinkSchool (C4.7) | "END OF DEMOCRACY?", "Debt Bomb?", "GENIUS GAMBLE?" stay deniable and add curiosity. |
| 7 | **Be specific** | Both | ₹2, $300B, milliseconds (TS) · "6 STEPS", "IN LESS THAN 90 SECONDS", "100 CAROUSEL IDEAS" (R) |
| 8 | **The picture must change the meaning of the words** | Rishi | A plain "MAMBA MENTALITY" vs the essay cover with the red-eyed snake. |
| 9 | **Keep the cover stupidly simple** | Rishi (R-post10) | "One-line hook. Big, bold text and nothing fancy." "If your cover needs a paragraph to explain itself, it's already too complex." |
| 10 | **Conflict + one simple image beats admiration + detail** | ThinkSchool (A7) | Top: "Absolute Cinema" meme + political stakes (6.05M views). Lowest: Dyson, busiest text block, identity label with no conflict (0.86M). |
| 11 | **Every cover word must add something the next step doesn't say** | ThinkSchool (A3) | The three weakest ThinkSchool packages (TS-4, TS-12, TS-15) repeat the title or drop the conflict. |

### 1.2 Hook formula bank

`[ ]` = the highlighted phrase (red box or red text).

**From Rishi's carousel covers:**

| Formula | Template | Source example |
|---|---|---|
| **Contrarian paradox** | "[GROUP YOU'RE IN] DON'T [OUTCOME YOU WANT]." | SMART PEOPLE `[DON'T GROW]` ON SOCIAL MEDIA. (R-post7) |
| **"Nobody" gap** | "[THING] I SEE NOBODY [DOING]" | CONTENT I SEE `[NOBODY]` CREATING (R-post1) |
| **Number listicle** | "[N] [STEPS/RULES/TYPES] to [specific outcome]" | `[5 TYPES]` *of carousels that keep* GOING VIRAL (R-post8) |
| **Versus / contrast** | "[Bad way] VS [Good way]" | AI SLOP **VS** PRO `[CAROUSELS]` (R-post5) |
| **"I stopped"** | "I STOPPED [COMMON THING]. Here's what I do instead." | I STOPPED MAKING CAROUSELS IN `[CANVA.]` (R-post9) |
| **Borrowed icon** | "THE [ICON'S] [PHILOSOPHY]" | THE `[MAMBA]` MENTALITY (R-post2) |
| **How-to + trending tool** | "HOW TO [OUTCOME] WITH [TOOL]" | HOW TO EDIT YOUR VIDEOS WITH `[CLAUDE]` (R-post3) |
| **Role-swap** | "WHAT I'D [DO] THIS WEEK IF I WAS IN CHARGE OF YOUR [THING]..." | …IF I WAS IN CHARGE OF YOUR `[INSTAGRAM]` ACCOUNT... (R-post16) |
| **Concession-twist** | "YOU CAN [X]. *But you cannot [Y].*" | YOU CAN COPY THE `[BUSINESS.]` *But you cannot copy the founder's…* (R-post15) |
| **Coined adjective** | "HOW TO MAKE YOUR [THING] [UNCOPYABLE]" | HOW TO MAKE YOUR PERSONAL BRAND `[UNCOPYABLE]` (R-post18) |
| **Absurd time box + intensifier** | "HOW TO BUILD A [DISGUSTINGLY GOOD] [X] IN LESS THAN [90 SECONDS]" | (R-post14) |
| **"The Science of…"** | "THE SCIENCE OF [OUTCOME]" | `[THE SCIENCE]` OF BUILDING A PERSONAL BRAND PEOPLE TRUST (R-post19) |
| **Trend alarm** | "THERE'S A [SHIFT] HAPPENING ON [PLATFORM] RIGHT NOW (and nobody's talking about it)" | (R-post20) |

**From ThinkSchool's thumbnails, usable as cover text:**

| Formula | Template | Source example |
|---|---|---|
| **Emotional verdict** | "What a [Noun]!" | What a `[Disaster!]` (TS-1) |
| **X's danger noun** | "[X]'S [DANGER NOUN]!" | ANTHROPIC'S IPO `[TIME BOMB!]` (TS-11) · Oracle's `[Debt Bomb?]` (TS-18) |
| **Escalation** | "END OF [X]?" | END OF `[IT BOOM?]` (TS-19) · END OF `[DEMOCRACY?]` (TS-20) |
| **Superlative failure** | "[X]'S BIGGEST [FAILURE]" | ELON'S BIGGEST `[FAILURE]` (TS-10) |
| **Authority warning** | "[PERSON]'S SERIOUS WARNING!" | JAISHANKAR'S `[SERIOUS]` WARNING! (TS-17) |
| **Who-gap** | "HE / THEY [VERB] [X]" | HE KILLED CORRUPTION (TS-6) · They Sold Crime to the World! (TS-9) |
| **Counter-angle** | "[ADJ] GAMBLE?" | GENIUS GAMBLE? (TS-7) |
| **Mythic label** | "THE [LABEL] OF [X]" | THE `[MAD GENIUS]` OF DYSON (TS-3) · THE `[KING]` OF BANKING (TS-15) |
| **Irony / slogan against itself** | "[PROUD SLOGAN] IN [SHAME]" | VISHWAGURU IN `[POLLUTION]` (TS-8) |
| **Hidden empire** | "[X]'S [ADJ] EMPIRE" | MASTERCARD'S `[INVISIBLE EMPIRE]` (TS-12) |
| **Pop-culture meme frame** | A known meme or gesture applied to a dry topic | DELIMITATION BILL / ABSOLUTE CINEMA (TS-5, top performer) |
| **Promise of clarity** | "[X] EXPLAINED!" | U.S MIDTERM ELECTION `[EXPLAINED!]` (TS-16) |

**Stacking.** Most ThinkSchool thumbnails stack 2–3 mechanisms (TS-11 = metaphor + verdict + insider doubt). Rishi does the same: R-post14 = how-to + intensifier + time box.

### 1.3 The cover ↔ slide 2 split

ThinkSchool's thumbnail ↔ title relationship map (A3), read as cover ↔ slide 2.

| Relationship | Cover does | Slide 2 does | Source example |
|---|---|---|---|
| **Verdict + question** | Gives the emotional conclusion | Asks why or how | TS-1: "What a Disaster!" ↔ "How an Airline Bought for ₹2 Is on the Verge of Collapse Again" |
| **Escalation** | Names the scariest outcome | Stays specific or vague | TS-19: "END OF IT BOOM?" ↔ "A strange shift in IT" |
| **Metaphor rename** | Re-labels the topic | Uses a different label | TS-2: "THE LEGEND" ↔ "The Godfather of Investing" |
| **Counter-angle** | Shows the risk | Shows the genius | TS-7: "GENIUS GAMBLE?" ↔ "The Genius Strategy Behind Its Next Big Bet" |
| **Who-gap** | Hides the name | Names the entity | TS-6: "HE KILLED CORRUPTION" ↔ "Singapore's Secret Formula" |
| **New concept** | Introduces a word absent from the next step | Must be connected by reading on | TS-18: "Debt Bomb?" ↔ "Strange Fall of Oracle… $300 Billion AI Deal" |
| **Roadmap** | Makes a big promise | Names all the parts | R-post16: role-swap cover ↔ "All you need is 3 types of content… YOUR STORY · YOUR PILLARS · YOUR TRIAL REELS." |
| **Problem → agitation** | States the paradox | Gives an audit or an "it stopped working" turn | R-post20: "CONTENT SHIFT" ↔ "Remember the time when the advice was… it quietly stopped working. Here's why…" |
| ⚠ **Repeat** (avoid) | Repeats the next step | — | TS-4, TS-12 (weaker) |
| ⚠ **Drift** (avoid) | Sells something the story doesn't deliver | — | TS-15 (weakest): sells power, drops the crisis |

**Slide-2 formulas.** ThinkSchool's title explanation halves (C3) work as slide-2 openers:

| Formula | Source example |
|---|---|
| How [X] [tiny cause → huge effect] | How an Airline **Bought for ₹2** Is on the Verge of **Collapse Again** |
| How [X] Turned [bad thing] Into [billions/opportunity] | How Rockstar turned crime, chaos and controversy into billions! |
| The [Genius Strategy] Behind [X] | The Genius Strategy Behind Its Next Big Bet |
| What [authority] Isn't Telling You | What Wall Street Isn't Telling You… |
| How [villain] Made [gain] While [victim] Paid the Price | How Wall Street Made Millions While Patients Paid the Price |
| How [single tiny action] [huge scale] in [tiny time] | How One Tap Moves the World's Money in Milliseconds |
| Why [authority] Is Warning [you] About [mystery term] | Why Jaishankar Is Warning Every Indian About the 4F Crisis? |

Rishi's slide 2s end on a bold "**Here are the N…**", an ellipsis or a colon, so the reader has to swipe.

### 1.4 Cover anatomy

Rishi's layout (template A), with ThinkSchool's checks added.

```
N° 15 — ESSAY                                 01.12.26   ← tracked small caps, grey (~22px, y≈80)

        HEADLINE IN CONDENSED CAPS                       ← 3–7 words (TS: 2–4), Anton-style
        [ONE PAIN/KEY WORD IN RED BOX]                   ← the charged word: NOBODY, DON'T GROW, CANVA.
        LAST LINE (often widest)
        *italic serif promise line (optional)*           ← "so you never run out of things to post."
                     BY RISHI                            ← byline

        [ sketch / render: mono + ONE red object ]       ← lower 35–60% of the canvas,
                                                           sometimes overlapping the headline
```

- **Exactly one red-boxed phrase. The red object in the image echoes it.** Eye path: red word → red object → rest.
- **ThinkSchool's two-tier headline** is an alternative: a small black setup line ("ANTHROPIC'S IPO") over a big red payload line ("TIME BOMB!").
- **About half the canvas stays empty.** Calm is the pattern-break in a busy feed (Rishi), and a light background stands out in a dark feed (ThinkSchool A6).
- **No emoji, no gradient, no "swipe →".** Rishi's page counter is the only swipe cue.
- **Squint test** (ThinkSchool A5): shrink the cover to grid-thumbnail size. It should reduce to 1 face or object + 1 red word + 1 contrast block. If it doesn't, cut elements.

---

## 2. Image-gen prompts for the cover

### 2.1 Production workflow (both sources agree)

1. **Generate only the image, no text.** Add "no text, no letters, no logo".
2. **Generate on a flat background** matching the slide, or as a transparent PNG (`background="transparent"` in GPT Image). Add strokes and shadows in the editor; it's more reliable than asking the model.
3. **Re-colour the background** to the exact hex (`#ECE6D8`) if the model tints it.
4. **Set the type** in Canva or Figma: metadata, headline, red box, italic line, byline.
5. **Overlap trick** (R-post2, 8, 10): cut out the top of the subject and layer it over the headline, so the snake, cards or balloon pass in front of the letters.
6. **Squint test**, then pick the best of 2–3 variants.
7. **Keep it consistent:** the same style block word for word, plus one finished image as a style reference (Midjourney `--sref`, or a reference image in GPT Image / Nano Banana).

**Model choice (ThinkSchool B4, late 2026):**

| Need | Best pick |
|---|---|
| Sketch / mood illustration | Midjourney V8 (weakest at text) |
| A recurring face across posts | Nano Banana Pro (reference images) |
| Text inside the image | GPT Image 2.x or Nano Banana Pro, then check spelling |
| Exact layout control | Ideogram 4 (bounding boxes, hex colours) |

**Real people.** Keep politicians, CEOs and creators as archetypes in prompts. For real faces, use licensed photos (or hedcut-convert them, as in R-post19).

### 2.2 Style presets

**Prompt formula** (Rishi): `[SUBJECT doing METAPHOR] + [the ONE red object] + style block`

#### Preset 1: Pencil/charcoal sketch (Rishi's master style block)

Use for essays, listicles, how-tos, story posts.

```
Editorial hand-drawn pencil and charcoal sketch, loose expressive cross-hatching, smudged graphite
shadows, scattered ink splatter specks, monochrome black and grey EXCEPT one single object in
deep brick red (#9A231C), isolated on a plain flat warm cream paper background (#ECE6D8), no frame,
edges fading out softly, subject in the lower half of a 3:4 portrait canvas, top half completely
empty for text, New Yorker / storyboard illustration feel, no text, no letters, no logo
--ar 3:4 --style raw --no text, gradient, colour except red
```

#### Preset 2: Vintage engraving (Rishi R-post2, R-post11)

Use for "premium essay" covers and contrast objects.

```
Detailed vintage engraving / crosshatch etching, fine stipple, scratchboard texture, black ink on
flat cream paper (#EDE7D9), the only colour is muted red on [ONE ELEMENT], subject in the lower 60%,
empty top 40%, no text
--ar 3:4 --style raw
```

#### Preset 3: Hedcut portraits (Rishi R-post19)

Use for "borrowed faces" covers.

```
Black ink engraving illustration in hedcut / banknote style, fine cross-hatching and stipple,
[GROUP PORTRAIT DESCRIPTION], pure black linework on warm cream paper #EAE5D9, no colour,
empty top area for headline
--ar 3:4 --style raw
```

#### Presets 4–9: ThinkSchool's six looks, reframed for a 3:4 carousel cover

| Preset | Use when | Key prompt words |
|---|---|---|
| **Editorial Cream** | Case study, rise/fall | "clean editorial documentary-poster style, light grey haze background, one red accent, high-contrast serif headline" |
| **Parchment Exposé** | Scandal, debt, hidden truth | "vintage newspaper-poster on aged cream parchment, wedge-serif headline, warm flame light, bond-certificate border" |
| **Torn-Paper Political** | Policy, national stakes | "torn-paper mixed-media collage, crumpled cream paper, ripped red banner, halftone greyscale cut-outs" |
| **Surreal 3D Metaphor** | Strategy, self-disruption (no face needed) | "hyper-realistic 3D render, clean off-white sky, single surreal object, soft studio light, minimal" |
| **Swiss Poster** | Invisible systems, infrastructure | "Swiss editorial poster collage, flat red circle, monochrome cut-out photo, thin orbit lines, outline icons" |
| **Cinematic Dark** (rare) | Crime, war, showdowns | "cinematic movie-poster composite, dark stormy teal-orange grade, heavy vignette, giant white condensed word" |

### 2.3 Master template for a face + prop cover

ThinkSchool's B1 template, reframed from 16:9 to a 3:4 carousel cover, with the headline left to the editor (Rishi's workflow).

```
Instagram carousel cover illustration, 3:4 portrait, 1080x1440, [STYLE PRESET] style.

BACKGROUND: [off-white paper #F2EFEA | warm cream #ECE6D8 | aged cream parchment #EFE3CF |
washed high-key photo of LOCATION], subtle grain, [soft vignette].

SUBJECT: [archetype: age, hair, clothing], photoreal cut-out, [expression: stern / worried /
skeptical / scowling, never smiling], gaze [toward the empty headline area | toward the PROP |
directly at camera for accusation], cropped [forehead-to-chest], placed in the [lower right,
cut by the frame edge | lower left 45%], [hard side light | warm low-key cinematic light].

METAPHOR PROP: [ONE literal object that physically shows the problem], the only red element.

CONTEXT (faded, low contrast): [1–2 landmarks or icons that anchor the topic], pushed to edges.

PALETTE: neutral, black, one red accent only; everything else desaturated.
COMPOSITION: 2–4 elements max, top 40–50% empty for the headline, nothing important within
5% of edges, readable at grid-thumbnail size.
MOOD: [ominous / accusatory / suspenseful / grave / ironic].
No text, no letters, no watermarks, no real logos.
```

**ThinkSchool's face rules:**
- 16 of 20 thumbnails have a real powerful person, **never smiling**.
- Direct eye contact only for accusation (4 of 20). Otherwise the gaze points at the text or the prop, steering the eye.
- Tight crop, often cut by the frame edge.

### 2.4 Recurring cast and kit (Rishi)

1. **The red-shirted everyman** (R-post13–17). Add: *"a small lone man in a deep red shirt, seen from behind"*. The same figure walks a clock, stands at a crossroads, steers a ship. It gives the feed a character.
2. **A hand entering from the frame edge.** Add: *"a man's hand in a dark suit sleeve entering from the right, [doing the action]"*. Used for placing, lifting, pressing, posting, lighting: chess king, apple, fingerprint, letter, fuse.
3. **One reusable ink-splatter PNG**, dropped bottom-left on every slide (R-post17, 18).

ThinkSchool's equivalents: hand-drawn red arrows, ovals and brush underlines over polished renders (TS-3, 6, 9, 16, 19), a human "look here" touch.

### 2.5 Cover prompt library

Subject lines only; append the named preset.

**Rishi covers (Preset 1 unless noted):**

| Cover hook | Subject line |
|---|---|
| SMART PEOPLE `[DON'T GROW]` ON SOCIAL MEDIA. | "A middle-aged man in glasses and a dark suit passionately giving a speech at a wooden lectern on a small stage, one arm raised, facing rows of **empty folding chairs** arranged diagonally in the foreground. **His tie is the only colour, in crimson red.**" |
| `[5 TYPES]` *of carousels that keep* GOING VIRAL | "A man's hand rising from the bottom edge holding a fanned hand of five playing cards. Four blank cream cards, **the centre card solid red with a grainy crayon texture**." Layer the cards over "GOING VIRAL". |
| I STOPPED MAKING CAROUSELS IN `[CANVA.]` | "An abandoned wooden easel holding a blank canvas, **cobwebs** strung between the legs and corners, a stool with a palette and a jar of brushes, **one red-handled paintbrush lying on the floor**." |
| **6 STEPS** *to make your carousels reach* NON-FOLLOWERS | "A vintage hot-air balloon rising, faint smudged clouds below, **the envelope filled with flat oxblood red (#8E2B25)**." Cut it out so it overlaps "NON-FOLLOWERS". |
| `[5 RULES]` OF A GREAT PERSONAL BRAND | "A massive stone staircase of four blocky steps rising diagonally, **a single small man in a red shirt** standing on the top step looking into the distance." |
| HOW TO BUILD A `[DISGUSTINGLY GOOD]` PERSONAL BRAND IN LESS THAN 90 SECONDS | "A giant flat analogue clock face set into a cobblestone town square, high three-quarter angle, **a lone man in a deep red shirt** walking across the dial, casting a long shadow." |
| YOU CAN COPY THE `[BUSINESS.]` | "A row of four identical small shopfronts with striped awnings and **blank** sign boards, receding diagonally along a cobblestone street, **a single small man in a red shirt** seen from behind in front of the first shop." |
| …IF I WAS IN CHARGE OF YOUR `[INSTAGRAM]` ACCOUNT... | "A man seen from behind steering a wooden ship's wheel on the deck of an old sailing ship, coiled ropes, a choppy sea in loose lines, **the man's shirt deep crimson**." |
| PERSONAL `[BRANDING]` *vs* CONTENT CREATION | "A lone man seen from behind at a crossroads in an empty sketchy plain, looking up at a weathered signpost with **two blank plank arrows pointing opposite ways**, **his shirt muted crimson**." |
| HOW TO MAKE YOUR PERSONAL BRAND `[UNCOPYABLE]` | "Close-up of a man's hand in a dark rolled-up sleeve entering from the right, **thumb pressing a single crimson fingerprint** onto a clean sheet of cream paper lying on a messy fan of photocopied pages." |
| THE `[MAMBA]` MENTALITY (Preset 2) | "Vintage scientific engraving of a black mamba rearing up in an S-curve, head facing the viewer straight on, **piercing red eyes as the only colour**, snake in lower 60%." |
| Dreaming about it │ *Actually living it* (Preset 2) | "Left a brand-new pristine black passport; right the exact same passport heavily worn, cracked cover, swollen dog-eared pages with **red ink visa stamps**." |

**ThinkSchool thumbnails, reframed as 3:4 covers** (scene only; headline added in the editor):

| Cover hook | Preset | Subject line |
|---|---|---|
| What a `[Disaster!]` | Editorial Cream | "A weathered white-and-red budget-airline jet, 3/4 view, **wrapped in thick rusty iron chains** stretching off the frame edges as if anchoring it to the ground, bright orange sparks where chains grind the fuselage, hazy warm cream overcast sky (#F1E4D6), jet in the lower 60%." |
| GENIUS GAMBLE? | Surreal 3D | "A giant serpent with glossy indigo and gold scales coiled in a figure-eight around a white passenger jet, jaws gaping, swallowing the plane's nose, a snake eating its own body, bright clean off-white sky (#F7F5F0), subject in the lower 65%." |
| [COMPANY]'S IPO `[TIME BOMB!]` | Parchment Exposé | "A dynamite-style bundle made of a rolled parchment document tied with rope to black cylinders with glowing orange LED slits; a hand holding a brass flip lighter igniting the fuse in a shower of sparks; on the right edge, a cropped founder archetype with an uneasy side-eye toward the bomb; aged cream parchment (#E9DAC1)." |
| END OF `[IT BOOM?]` | Editorial Cream | "A pensive elderly founder archetype, hand on chin, eyes toward a minimalist line chart with **a bold jagged red line falling** left to right, a hand-drawn red arrow pointing at the last low, very light warm grey background (#EEEAE6), lots of empty space." |
| `[INVISIBLE EMPIRE]` | Swiss Poster | "A black-and-white businessman in a dark suit, arms open palms-up, **head replaced by a glossy logo tile**, a large flat red circle behind him, thin orbit lines, hands from each edge offering a card and a phone, flat warm off-white paper (#F1EDE5)." |
| HE KILLED CORRUPTION | Torn-Paper Political | "Black-and-white halftone cut-out of a stern elderly statesman archetype, **a semi-transparent brick-red bar over his eyes** like a redaction mark, beside two torn greyscale photo bands: gleaming skyline over run-down shophouses (before/after), off-white paper (#ECEBE8)." |
| `[DEADLIEST]` BUSINESS | Editorial Cream | "Three stern senior statesman archetypes in a pyramid, none smiling, gazing up and away, a faded hospital on one side and a domed capitol on the other, **a thin red ECG line** across the frame, clean bright white (#F4F4F4)." |

---

## 3. Story flow

### 3.1 The universal skeleton (present in all 20 Rishi posts)

| Position | Job | Devices |
|---|---|---|
| **Slide 1: Cover** | Stop the scroll. Make the right person think "this is for me". | One-line hook, red box, metaphor image (§1, §2) |
| **Slide 2: Re-hook** | Works **on its own** as a second cover; names the problem and promises the payoff. This is the "title" half of ThinkSchool's package. | "Your idea isn't the problem. *Your format is.*" · "Carousels are *outperforming reels.*" + Insights proof · "Do this… Go look at your last 20 posts… We got a problem…" · Roadmap preview (R-post16). Always ends with "**Here are the N…**", an ellipsis or a colon. |
| **Slides 3 to N-3: Body** | One idea per slide, ending on a bold takeaway or an open loop. | § kicker, serif headline with red italic payoff, short rule, 1–3 body lines, **bold closer** |
| **Slide N-2: Recap** | A cheat sheet that earns the save. | Strikethrough table (R-post5), "Got X? → Y" matrix (R-post8), checklist (R-post9), "PROOF → BELIEF → `[PAID]`" (R-post14) |
| **Slide N-1: Bridge** | Names the *real* bottleneck the offer solves. In short essays the recap does this. | "These are 100 ideas. *But ideas are the easy part.*" · "Now the unsexy part *no content guru* will tell you…" · "So I'll be honest about *who I can't help:*" |
| **Slide N: CTA** | One action. | Qualifier → COMMENT THE WORD → `["KEYWORD"]` → "**and I'll send you…**" + sketch |

> Rishi's writing rule (R-post10): "**One idea per slide. Simple words. Around 50–60 words max. Never finish a thought on the slide you start it.** Leave a loop open, so they have to swipe."

**ThinkSchool's ideologies carried into the body:**
- **Paradox is the engine.** Each section should hold an opposition the reader wants resolved.
- **Villain + hidden truth.** "Isn't telling you", "dark side": a power hiding something that the post exposes.
- **Specificity = credibility.** Specific figures beat vague promises.
- **Deliver what the cover promises early.** ThinkSchool: "Never claim something the video doesn't deliver in its first 60 seconds." On a carousel, that means by slide 3.

### 3.2 Blueprints (from Rishi's 20 posts)

| Blueprint | Slides | Flow | Source |
|---|---|---|---|
| **Narrative essay** | 15 | Paradox hook → analogy setup → beat → contrast → absurd payoff → thesis → agitation → pivot ("§ NOW — Imagine…") → example A, B → opportunity → fear of inaction → identity callout → CTA. Alternate sketch slides with text-only "breath" slides. | R-post7 |
| **Insight essay** | 13 | Self-audit → diagnosis → audience-voice agitation (×3) → reframe → named framework → ingredients → implementation → proof → why now → principle → stop/start → CTA | R-post1 |
| **Numbered steps** | 10 | Cover → proof + promise → steps 1–6 (§ STEP 0X / headline / why / bold takeaway) → bridge → CTA. Seed the offer inside steps 4–5. | R-post10 |
| **Rule → example couplets** | 13 | Cover → premise → 5 × [§ RULE slide + § FOR EXAMPLE pull-quote slide] → CTA | R-post13 |
| **Teardown comparison** | 8 | Cover with visual proof → problem → 4 pillars, each bad card ⊗ vs good card ✓ + one principle → strikethrough recap → CTA | R-post5 |
| **Skip / Stay lessons** | 8 | Cover → 4 dark split-screen slides ("Skip" vs "Stay" + why) → credentials → testimonial → CTA | R-post12 |
| **Contrast-pair meme** | 4–7 | 5 pairs of "intention (black) │ action (red)" over the same visual → one emotional moral slide → CTA. Fastest to produce. | R-post6, 11 |
| **Tutorial with copy-paste prompts** | 9 | Cover → § STEP 01–05 with UI cards or "PASTE INTO…" boxes → what happens next → result → CTA | R-post3 |
| **Resource dump** | 9 | Cover with contents → chapter slides (§ kicker / why this works / 10 fill-in rows) → bridge → CTA | R-post4 |
| **Product case study** | 8 | § THE PROBLEM → § THE SHIFT → § STEP 01–03 with screenshots → § THE RESULT → offer + CTA | R-post9 |
| **Icon biography** | 10 | Alternating dark quote slide ↔ cream story slide (anecdote → red italic payoff), progress bar on every slide | R-post2 |
| **Nested playbook** | 17 | Role-swap cover → roadmap ("3 types") → stakes → § FIRST (5-item list) → § SECOND (4 pillars, each its own slide) → § THIRD (3 templates) → § BONUS → recap → CTA | R-post16 |
| **X vs Y definition** | 8 | X vs Y cover → "most people are confused" → two-column comparison, losing side greyed → agitation → 7 "You never…" bullets → real difference → climax → CTA | R-post17 |
| **How-to with worked rewrite** | 8 | Cover → re-hook → principle → 3-part framework → COPYABLE vs UNCOPYABLE rewrite → moat → recap → CTA | R-post18 |
| **Framework + worksheet** | 8 | Cover → § 01 definition → § 02 reframe + proof → § 03 contrarian take → § 04 niche ladder → § 05 4-question map → formula slide → CTA | R-post14 |
| **Connective essay** | 6 | Cover with twist → "That's exactly why…" → objection → "It's why…" → disqualify → CTA. No § breaks; each slide continues the last. | R-post15 |
| **Bold-sans list** | 5 | Cover → dark re-hook ("Here are the *12 elements*") → items 01–06 → items 07–12 → plain-text CTA | R-post19 |
| **Trend alarm** | 3+ | "A shift is happening" cover → "Remember when the advice was…" → "it quietly stopped working" → cause → solution + CTA | R-post20 |

**ThinkSchool-shaped flows** (from its title formulas, C3):

| Flow | Slide 2 opener | Body |
|---|---|---|
| **Exposé** | "What [authority] isn't telling you" | Hidden truth → who gains → who pays → how to spot it → what to do |
| **Rise / fall** | "The strange fall of [X]" | Peak → the one decision → the slide → the lesson |
| **Turnaround** | "How [X] turned [bad thing] into [opportunity]" | Low point → the shift → steps → result |
| **Comparison lesson** | "How [X] solved [Y], and what [audience] can learn" | Their problem → their fix → your version |

**Slide count by mode (Rishi):** bold-sans lists 5 · memes and pairs 6–10 · focused essays 6–8 · teaching 8–10 · long essays 13–15 · nested playbook 17. Industry data favours 7–10.

### 3.3 The story arc inside a carousel

```
Cover (paradox / "I stopped…")
  → Scene (one specific, concrete moment)
    → Beat (one short line alone on the slide)
      → Turn (the realisation, in red italic)
        → 3–5 lessons (one per slide, bold closer each)
          → Proof (screenshot, numbers, DM)
            → Identity callout ("So if you're a coach, founder or expert…")
              → CTA
```

**What a story should contain** (R-post16, R-post19):
- "Where you started: broke, lost, stuck, invisible"
- "The turning point that changed everything"
- "What you're building right now (the real, messy middle)"
- "The goal you're obsessed with"
- "The behind-the-scenes nobody else is brave enough to show"
- **Contrast:** pair every win with the struggle behind it
- **Vulnerability:** what it actually cost, not just the highlight

**Wrap every tip in a story** (R-post18):
- Weak: ~~"How to lose 10 lbs before January."~~
- Strong: "**How I lost 10 lbs in 2 months and how you can do the same before January.**"

### 3.4 Rhetorical devices

| Device | Example |
|---|---|
| Setup → beat → payoff | "Your doctor tells you to sleep more." / "*You ignore it.*" / "A celebrity says it on a podcast." / "You sleep **8 HOURS.**" |
| Parallel pairs | "People don't listen to *smart people.* / They listen to *famous people.*" |
| Anaphora (×3) | "I don't know who you are. / I don't know your backstory. / I don't know why you do this." |
| Coined antithesis | "You cannot out-tip your competition. You can only out-you them." |
| Stop / start | "So stop trying to have better tips… Start being the one person nobody can imitate." |
| Audience self-audit | "Do this… Go look at your last 20 posts." |
| Pivot phrase | "§ NOW — Imagine when…", "Now here's the interesting part.", "Now the unsexy part…" |
| Concession → twist | "You can always hand off the design, the editing, the posting. **But you can never hand off being you.**" |
| Nostalgia → turn | "Remember the time when the advice was… it quietly stopped working." |
| "X, not Y" | "a leader, not a feed" · "an identity, not just content" |
| Metaphor that becomes a rule | "If you're new in town, don't run for president. Win your street." |
| Split bold line | "**Views get you watched.** **Trust gets you clients.**" (second half in red) |
| Paradox (ThinkSchool) | ₹2 ↔ collapse · destroy itself ↔ genius · crime ↔ billions · disaster ↔ opportunity |
| Villain gains, victim pays (ThinkSchool) | "How Wall Street Made Millions While Patients Paid the Price" |

### 3.5 Pacing devices (Rishi)

- **Page counter "03 / 10"** top-right is the only swipe cue: a progress bar and a commitment device.
- **Alternate something every swipe:** dark/cream backgrounds, sketch vs text-only slide, text-top vs image-top.
- **Bold last line on every slide.** It's the line people screenshot and the one that pulls the next swipe.
- **End slides on a colon:** "Let's get started:", "Here's an idea for each:".
- **Nested numbered promises:** "3 types" opens a loop over the whole post; "4 pillars" opens one over 4 slides.
- **§ kickers as chapter markers:** § FIRST / § SECOND, § STEP 01, § RULE 03, § FOR EXAMPLE.
- **An explainer slide, then a run of identical-format slides.** The run is the skimmable, saveable part.
- **A "bonus" slide just before the recap** breaks the pattern before the close.

### 3.6 CTA (Rishi)

- Every CTA is **COMMENT THE WORD "KEYWORD"**, answered by an automated DM. One keyword per offer, reused word for word, forming a ladder:

  | Rung | Keyword | Promise |
  |---|---|---|
  | Free lead magnet | "LAUNCH", "VDS" | Guide, launchpad, repos |
  | Product | "CEC" | Carousel Engine |
  | Free call | "AUDIT" | Free audit call |
  | Done-for-you | "BLOW UP" | Done-for-you brand service |

- **Qualify first:** "If you're an entrepreneur looking to…".
- **No follow or save asks.** The format earns saves: lists, recap tables, copy-paste prompts, fill-in templates.
- **Before you have an offer:** use a send CTA ("Send this to someone who…") or a save CTA.

---

## 4. Image-gen for the inner slides

### 4.1 Rules (Rishi, with ThinkSchool's checks)

1. **Every image is a metaphor for that slide's sentence.** The sketch pictures the slide's key verb or noun literally: "stack" → cairn, "wrap" → parcel, "moat" → moat, "steal" → safe.
2. **Exactly one red object per image**, and it's the meaningful one: the winner, the action, the lived-in version.
3. **Same style block and same cast as the cover.**
4. **Where images go:**
   - Covers and CTAs (the bookends) always get one.
   - Narrative posts can carry one on every slide.
   - Teaching posts use screenshots, UI cards or diagrams in the body instead.
5. **Layout:** copy in the top 30–45%, image in the bottom 45–60%. About 30–50% of every slide is empty.
6. **The red object gets smaller and more symbolic as the series goes on:** shirt → apple → fingerprint → cufflink.
7. **ThinkSchool's "proof prop" idea** works on inner slides: one symbolic evidence element per slide (a falling red chart, a wrecked truck, a before/after skyline).
8. **The CTA sketch puns on the keyword:** rocket being lit → "BLOW UP"; stethoscope or mirror → "AUDIT"; merry-go-round horse → "CEC".

### 4.2 Concept → object library (from Rishi's posts)

The red part is in brackets.

| Concept | Object |
|---|---|
| In charge | Ship's helm (red shirt) |
| Too complex | Tangled rope with one clean strand (red strand) |
| Attract the right people | Lantern and moths (red glass) |
| Story | Campfire storyteller (red flames) |
| Journey | Mountain trail (red-shirted climber) |
| 4 pillars | Temple with 4 columns (red-shirted man in the doorway) |
| Authority | Hand placing a chess king (red king) |
| Authenticity | Kintsugi bowl (red cracks) |
| Growth / reach | Dandelion seeds (one red seed) |
| Belief | Flag on a rock pile (red flag) |
| Testing | Test-tube rack (one red tube) |
| "Dear algorithm" | Hand posting a letter (red post box) |
| Time | Pocket stopwatch (red second hand) |
| Long game | Long road to the horizon (red-shirted walker) |
| Carousels | Merry-go-round (one red horse) |
| System | Interlocking gears (largest gear red) |
| Audit | Stethoscope (red tubing) |
| Uncopyable | Fingerprint (red print) |
| Be seen doing the work | Shop window watched from the street (red shirt) |
| Trust gets clients | Key handed over (red fob) |
| Contrarian take | Lighthouse (red lantern) |
| Win your street | One-point-perspective street (red-shirted man) |
| Map | Compass (red needle) |
| Blow up | Rocket being lit (red body) |
| Can't be outsourced | Film crew around one man at a mic (red shirt) |
| AI can't live your story | Robotic hand writing beside a journal (red journal) |
| Who I can't help | Empty chair beside a camera and cash (red chair) |
| Be the face | Hand mirror (red mirror) |
| Content = noise | Megaphone beside a journal (red string on the journal) |
| Hiding | Theatre mask on a stick (red ribbon) |
| Stand out | Hand lifting one apple from a crate (red apple) |
| 1 of 1 | Line of identical suits (one red coat) |
| Handmade | Potter's wheel (red clay) |
| Small advantages / stack | Cairn (red top stone) |
| Consistency | Water drop wearing a hole in stone (red drop) |
| Design matters | Tailor's mannequin (red blazer) |
| Steal | Safe (red dial) |
| Moat | Tower in a moat (red pennant) |
| Wrap | Parcel (red twine) |
| Partnership | Handshake (red cufflink) |
| Opportunity | Open door (red door) |
| Sleep | Bed (red duvet) |
| Podcast / voice | Mic (red windscreen) |

**ThinkSchool's metaphor props** (usable on inner slides as well as covers):

| Concept | Object |
|---|---|
| Trapped by debt | Plane wrapped in chains |
| Imminent danger | Lit bomb made of a contract and bills |
| Self-disruption | Snake eating its own plane |
| Faceless power | Logo replacing a head |
| Under siege | Police cars circling the product |
| Decline | Jagged red line chart falling, with a hand-drawn arrow at the low |
| Transformation | Before/after bands of the same place |
| Redaction / hidden identity | Red bar over the eyes |
| All-seeing control | Engraved eyes with world-map irises |

### 4.3 Prompt templates by slide type

Append the post's style block (§2.2) to each.

| Slide type | Template | Example from the sources |
|---|---|---|
| **Re-hook (slide 2)** | Text only, or proof (an Insights screenshot, numbers) | R-post10: Insights proof "81.7% non-followers" |
| **Body: concept slide** | `[literal object for the slide's key noun/verb] + [ONE red part]` | "A stone cairn with **a red pebble** on top" (small advantages) |
| **Body: action slide** | `[hand entering from the edge] + [doing the action] + [red object]` | "A man's hand in a dark suit sleeve entering from the right, placing **a red chess king** among fallen pawns" (authority) |
| **Body: contrast pair** | Same object, two states, side by side | R-post11: new passport vs worn one with **red stamps** |
| **Body: proof / number** | Minimal chart + hand-drawn arrow; keep numbers as editor text | TS-19: **red line falling**, red arrow at the low point |
| **Body: journey / stakes** | The everyman in a scene, seen from behind | "A long road to the horizon, **a red-shirted walker**" (long game) |
| **Recap** | No image, or a small system object | "Interlocking gears, **largest gear red**" (system) |
| **Bridge** | The obstacle or opportunity as an object | "An open **red door**" (opportunity) |
| **CTA** | A pun on the keyword | "A rocket being lit, **red body**" (BLOW UP) · "A merry-go-round with **one red horse**" (CEC) |

### 4.4 One post's image sequence (R-post16)

Rishi used a fresh metaphor on every slide of this 17-slide post. In the source report the objects are listed in this order:

> helm → tangled rope → lantern and moths → campfire → mountain trail → temple → chess king → kintsugi bowl → dandelion → flag → test tubes → hand posting a letter → stopwatch → long road → merry-go-round → gears → stethoscope

That is one complete inner-slide image plan:
- every image uses the same style
- every image has a single red part
- each image pictures that slide's idea
- the CTA image (stethoscope) puns on the keyword "AUDIT"

### 4.5 Consistency kit

- **One style block per series**, pasted word for word.
- **One style reference image** (`--sref` or a reference image) on every generation.
- **A recurring cast:** the red-shirted everyman and the hand in a dark suit sleeve.
- **One shared overlay** (ink splatter) in the same corner of every slide.
- **Re-colour pass:** background to `#ECE6D8`, red to the brand hex.
- **Generate the cover first,** then use it as the reference for every inner slide.

---

## 5. Instagram facts that shape these choices

From the Rishi report's research (§3.2), as of December 2026.

| Fact | Consequence |
|---|---|
| A skipped carousel can be re-served starting on the next slide | Slide 2 must work as a cover by itself |
| 3:4 (1080 × 1440) is supported in feed; the grid shows 3:4 thumbnails | Design at 1080 × 1440; 1080 × 1350 if a scheduler crops to 4:5 |
| Up to 20 slides | Possible, but 7–10 is the industry sweet spot |
| Carousels with music are eligible for the Reels tab | Add music when posting |
| Sends per reach matter most for reaching non-followers | Write for shares, not just likes |
| At most 5 hashtags, and they don't boost reach | Put keywords in the caption's first line |
| Accounts that mostly repost lose non-follower recommendations (April 2026) | Original images matter |
| Comment-keyword CTAs are allowed; pure engagement bait can be withheld from non-followers | The keyword must deliver a real resource |

---

## 6. Caveats

- **ThinkSchool's data is from YouTube thumbnails and titles.** Mapping it onto carousel covers and slide 2 is an analogy, not a measured result.
- **Palette risk** (ThinkSchool A6): vidIQ advises avoiding YouTube's own red/white/black palette. ThinkSchool gets away with it through brand recognition. On Instagram, Rishi's cream/red system has no such conflict, but test it.
- **Fonts and colours are identified by eye.** Expect ±2–3 values on hex codes.
- **The image prompts are reconstructions**, not either creator's real prompts.
- **Large packaging studies are correlational**, and AI-model rankings change fast. Confirm with your own tests.

## Sources

Both source files carry their full source lists:
- [therishishine/RESEARCH_REPORT.md](therishishine/RESEARCH_REPORT.md) §3.2: Instagram platform facts (Mosseri, Buffer, Social Media Today, Metricool, Socialinsider)
- [thinkschool/ThinkSchool Hook Research.md](thinkschool/ThinkSchool%20Hook%20Research.md), "Sources": vidIQ, Paddy Galloway, AIR Media-Tech, YouTube docs, OpenAI and Google image-prompting guides
