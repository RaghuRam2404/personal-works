---
name: create-carousel
description: Create a complete DadFit Instagram + X carousel from a story, idea or topic, end to end. It picks the content type, writes the hook and every slide to the DadFit brand kit, draws inspiration from the Rishi (therishishine) and ThinkSchool references, generates on-brand pencil sketches with Gemini (Nano Banana), renders 1080×1350 slides, opens a local review page with variant picking and one-click PNG export, and exports the Instagram set, the 4-image X cut, caption, tweet and alt text. Use it whenever Raghu wants a DadFit carousel, a slide post, an Instagram/X post made of slides, a myth-bust, a how-to, a story post or a "turn this into a carousel" for desk-job dads. Use it even when he only gives a rough idea or a story ("make a carousel about how I lost 33 kg"), and for edits to an existing carousel in Carousels2/posts.
---

# Create a DadFit carousel

You turn a story into a finished, on-brand carousel and hand Raghu a local page where he can
review it, swap sketches and export PNGs without touching a terminal. You run every command.

**Paths.** Run everything from the Carousels2 folder (two levels above this skill):
`.../dadfit-content/Carousels2`. Below, `$S` = `SKILLS/create-carousel` and `PY` = `.venv/bin/python`.

**The rulebooks.** This skill says *how to produce* a carousel. *What it should say and look like*
comes from three files. Read them in full, every time, because they change:
- `../../dadfit.md` (the DadFit brief, two folders above Carousels2): what DadFit sells, who it's for, which CTAs are live, voice, topics and the facts to keep consistent. **It wins on those.**
- `DadFit Carousel Brand Kit.md`: every brand value: colours, type, layouts, hooks, cast, objects, how a CTA looks, QA. **It wins any other conflict.**
- `Carousel Hook & Story Research.md`: the method behind it: hook rules (§1), story flow (§3), rhetoric and pacing (§3.4–3.5), image rules (§4).

The renderer already implements the kit's §2–§5 visuals (colours, fonts, sizes, safe zones, box, page counter, CTA logo,
counter, footer, splatter). Your job is the **content**: type, hook, story, slide copy, image prompts and CTA,
and then checking the result with your own eyes.

---

## 0. Setup check (quick, every run)

```bash
test -x .venv/bin/python && .venv/bin/python -c "import google.genai, PIL, scipy, playwright" && echo ok
test -f $S/assets/cast/dad.png && echo dad-ok
grep -q '^GEMINI_API_KEY=' .env && echo key-ok      # never print the key itself
```
- No venv or a missing module: `python3 -m venv .venv && .venv/bin/pip install -r $S/requirements.txt`
  (it uses the installed Google Chrome, so there is no browser download).
- No `dad.png`: run `PY $S/scripts/generate_images.py --dad-sheet` (3 candidates, about $0.40), start the server
  (step 7) and ask Raghu to pick one on the home page. Carry on writing the script meanwhile; you only need the dad
  before generating images.
- No key: stop and ask Raghu to add `GEMINI_API_KEY=` to `Carousels2/.env`.

## 1. Understand the story

**If there's a script** (Raghu points to `Scripts/<file>.md`, or one exists for this topic), it comes from
the write-script skill and already holds his interview answers. It is the source: keep its hook, slide order,
words, CTA and his part, and map each slide's fields straight into `script.json`. Your job is the layouts,
image prompts, X cut, caption and tweet. Don't re-ask what it answers. If its `Status` isn't `ready`, or a
`[RAGHU: ...]` spot is left, ask him before going on. When the carousel is made, set the topic's row status
in `Topics/` to the post folder.

Otherwise, from Raghu's message, work out:
- **The one thing a desk-job dad should feel or do after the last slide.** If you can't say it in one
  sentence, ask him.
- **Content type** (kit §7 table): it fixes the blueprint, slide count, image plan and X cut.
- **Funnel stage and CTA:** which CTA comes from `dadfit.md` section 5 (use only the rows marked live there),
  how it looks from kit §9. Default: MOFU with "ASSESS" for advice posts, TOFU (save/send) for pure
  emotion or identity posts. A keyword that dadfit.md doesn't mark live needs his confirmation.
- **Real photos?** Only if he says so or gives you some (kit §8.6). Otherwise every image is a sketch. A
  before/after pair goes on a `beforeafter` slide (see `references/script-format.md`). Never edit his photos
  with an image model: proof must stay real. Cutout, B&W and grain are fine.
- **His proof:** numbers, dates and his own experience (96 → 63 kg, a toddler, the desk job). Wrap tips in his
  story (kit §7, "Wrap tips in your story"). Never invent personal facts about him. If the story needs a number
  you don't have, ask, or write it so it doesn't need one.

Ask at most one short round of questions, and only for things you can't sensibly default. State your
defaults in the checkpoint instead of asking.

## 2. Look at the references (inspiration, not copying)

Read [references/inspiration-index.md](references/inspiration-index.md). Following it, open the cover, 2–3 inner
slides and the last slide of the **2 closest Rishi posts**, plus 1–2 ThinkSchool thumbnails for TRUTH, ALERT and
SCIENCE covers. Note in one line each what you'll borrow (beat structure, pacing, cover composition, re-hook move,
CTA pun). Borrow structure and moves, never wording.

**Look at the covers again every time, as a range, not a template.** Go through the inspiration covers with fresh
eyes and note how differently they are built from post to post (where the type sits, how big it is, whether the
sketch is a full scene, a close-up or a single prop, whether it overlaps the words). Then open the **last 3 DadFit
covers** (`posts/*/export/instagram/01.png`, or the cover in `script.json` if a post isn't exported) so you know
what the feed already shows. The new cover must look different from those (see "Cover variety" in step 4).

## 3. Create the folder

```bash
PY $S/scripts/new_carousel.py --type MYTH --slug desk-dads-gym
```
It prints `{"folder": "N007-myth-desk-dads-gym", "number": 7, ...}`. Use that number in `script.json`.

## 4. Write `brief.md`, then `script.json`

**`brief.md`** (short, for Raghu and for future edits): the story in 2 lines; type, blueprint and slide count; the
funnel and CTA; **3–5 cover hooks you considered** (from kit §6 formulas), the one you chose and why, plus which
word gets the box; **how this cover differs from the last 3** (which of the cover-variety traits you changed); the
inspiration posts and what you took from each; anything you assumed.

**`script.json`**: format in [references/script-format.md](references/script-format.md); a full example in
[references/example-script.json](references/example-script.json). Write it in this order (kit §0):

1. **Cover**: 3–7 words, a verdict, exactly one `[box]` on its own line around the charged word (the pain, the villain,
   the number or the verdict, never a filler word). Hedge extreme health claims with "?". Run the kit's §6
   hook checks.

   **Cover variety.** A follower scrolling past should never think "that's just his usual template". The kit's
   fixed rules stay (Anton, one green box, one green object, about half the canvas empty, text ends by y≈760),
   but inside them, **change at least 3 of these** compared with the last 3 DadFit covers:
   - **Hook formula** (kit §6): don't reuse the formula of the previous cover. (If a script fixed the hook,
     keep its words and change the other traits instead.)
   - **Shape of the type:** 2 lines of huge type vs 4 tighter lines, with or without the `setup` line (§4.2), with
     or without the `promise` line, a bigger or smaller `size`.
   - **Where the box sits:** first, middle or last line. Don't put it on the same line as last time.
   - **What the sketch is:** the full DadFit Dad in a scene, a close-up (hands, feet, a face turned away), an
     object-only still life with no person, or a second character in the frame.
   - **Camera:** wide, mid or tight; from behind, side, above or eye level.
   - **How sketch and type meet:** a clear gap, the overlap trick (`overlapPx`), or a narrow/tall subject placed
     off-centre with `image.x`.
   If two recent covers share a trait (for example both box the last line, or both show the dad full-body), the
   new one must break it. Make the 3 cover variants differ in framing too, not only in small details, so there
   is a real choice.
2. **Slide 2 re-hook**: works as a cover by itself, adds what the cover didn't say, ends on "Here are the N...",
   a colon or an ellipsis.
3. **Body**: one idea per slide, **≤ 60 words**, a bold closer on every slide, and leave the thought open across the
   swipe where you can. Deliver the cover's promise by slide 3. Use Indian specifics (₹, roti, dal, chai,
   biscuits, standup at 9:30) and exact numbers. Only an outside stat (a study, a survey, a government figure) gets a `source`. DadFit's own numbers (the
   Ideology, Raghu's facts) are his teaching, so they carry no source line on the slide: never "Source: DadFit Ideology...".
   **Type it the way Raghu would on a phone keyboard.** No §, ·, •, …, em/en dashes, arrows, ≈, × or ✓ in any
   published text (slides, labels, caption, tweet, alt). They are the tell-tale symbols of AI-written copy and
   he doesn't want them. Ranges take a hyphen ("3-4 days"), a pause takes a comma, colon or full stop, an
   ellipsis is "...", "96 kg to 63 kg" not "96 → 63", tweet lists start with "-". Kickers are plain words
   ("STEP 02"); the renderer adds nothing in front. The validator flags every one of these symbols.
4. **Rhythm** (kit §5): alternate something on every swipe (paper ↔ deep, sketch ↔ text-only, image bottom ↔ top).
   Use `breath` slides for the beat in setup → beat → payoff.
5. **Recap** (save slide) → **bridge** (the real bottleneck) → **CTA** (qualifier, keyword, promise, a pun
   sketch, plus the `x` override).
6. **Image budget: the cover + 2–4 inner images, no more** (kit §1, for cost). Kit §7's "Image plan" column
   says which slides get them for each content type. In general, spend them where a picture does work that words
   can't, in roughly this order:
   - the slide in the X cut that carries the "aha" (it's seen on two platforms),
   - the turning point or the emotional peak of the story,
   - the CTA pun sketch (cheap attention at the moment of the ask; drop it before dropping the first two),
   - one body slide per 3–4 text slides, so the middle doesn't go flat.
   Every other slide is text-only by design: re-hook, breath, contrast, stat, recap and bridge are built to
   stand without a picture. Keep the rhythm with paper ↔ deep backgrounds and text-top ↔ image-top. The
   validator and the generator both enforce the cap; going over needs Raghu's explicit OK
   (`--allow-over-budget`).

   **Write the image prompts** for those slides:
   `[subject doing the metaphor] + [the ONE green object, stated as "in flat green (#34C363) is the only green"]`.
   Take objects from kit §8.4 and settings from the §8.3 Indian kit. Write **"the DadFit Dad"** whenever he appears
   (it attaches his reference sheet, and then his t-shirt is the only green). Hands use the "desk-dad hand" line.
   Never ask for text, numbers, labels or signs in the image. The style block is appended for you
   (`assets/style_block.txt`, kit §8.2 plus "no vignette"). The sketch should **change or sharpen the meaning of the
   words** (research rule 8), not just illustrate them.
7. **`x_cut`, `caption`, `tweet`**: per kit §7 (the X cut per type) and §10.2 (tweet line 1 = the slide-2
   sentence, ≤ 280 characters, or a thread).

Then run the checks and fix everything they flag (or consciously accept it and say why in `brief.md`):
```bash
PY $S/scripts/validate.py N007
```

## 5. Show the draft and checkpoint (stop here for approval)

Start the server if it isn't running, then open the carousel. Slides with sketches still to come show dashed
placeholders.
```bash
curl -sf http://127.0.0.1:8765/api/carousels >/dev/null || (PY $S/scripts/server.py &)   # run it in the background
open "http://127.0.0.1:8765/c/N007-myth-desk-dads-gym"
```
(Use your background-run option for the server rather than `&` if you have one.)

Then tell Raghu, briefly:
- the chosen hook (and 1–2 runners-up), and in one line how the cover will look different from the last ones,
- a slide-by-slide table: `# | layout | one-line gist | sketch?`,
- the CTA and keyword,
- which 2–4 slides get sketches and why,
- the image cost: (3 cover variants + 2 per inner image) × $0.134 (Nano Banana Pro) = **$0.94–1.47**.

**Wait for his OK or edits.** Images cost money and take minutes, and changing words after the sketches exist
wastes both. Apply his edits to `script.json`, re-validate, and refresh the page.

## 6. Generate the sketches

```bash
PY $S/scripts/generate_images.py N007            # run in the background; takes about 1–3 min
```
It generates the cover first (3 variants), then every other image slide (2 variants each), using the selected
cover as the style reference and `dad.png` as the character reference. Then it post-processes each sketch
automatically: exact paper (made transparent so the slide's own Paper or Paper Deep shows through), exact
`#34C363` green, vignette removal, a silhouette mask and the subject's bounding box. The page polls and updates
by itself.

Useful variants of the command:
- `--slides 04,07`: more variants for those slides only (adds to the existing ones)
- `--cheap`: use `cheap_image_model` from `config.json` (Nano Banana 3, about a third of the price) for retries
- `--import file.png --slides 05 [--photo]`: use Raghu's own sketch or real photo for that slide
- Real photos: `--import photo.jpg --slides 11-before --photo [--crop x0,y0,x1,y1] [--no-cutout]`. The person is
  cut out on-device (Apple Vision, `scripts/cutout.swift`, about 20 s), so busy backgrounds, other people and
  posters disappear. It is turned B&W with grain. Crop is in upright pixels of the original; crop at the waist so
  both photos frame alike. Look at the cutout: if a stray object survived, tighten the crop.

## 7. Look at every slide yourself (visual QA)

```bash
PY $S/scripts/export.py N007 --out /tmp/<scratch>/qa --sheet     # renders + contact-sheet.jpg + layout warnings
```
Read the contact sheet, and open single slides at full size where something looks off. Check, per slide:
- **Pick the best variant.** For each image slide, look at the variants (`images/final/<id>-vN.png`) and set
  `selected` in `images/manifest.json` to the best one. Prefer: one clear subject, exactly one green object, a
  readable silhouette at thumbnail size, the dad on-model, no letters or numbers drawn in.
- **Re-generate** any slide where no variant works: rewrite the prompt (more literal, fewer elements), then
  `--slides <id>`. Don't re-roll the same prompt more than twice.
- **Composition:** the sketch too small or too big → `image.scale` or `maxH`; off-balance → `image.x`; too
  little room → cut words, or move the image to `position: "top"`.
- **Cover:** the squint test (kit §3: 1 object + 1 green word + 1 block of type). Try the overlap trick
  (`overlapPx`) only if it clearly improves the cover and hides no words. Then put it **next to the last 3
  DadFit covers**: if it reads as the same layout with new words, change the framing, the box line or the type
  shape before exporting.
- The **kit §11 QA checklist**, item by item. The export also prints measured problems (headline past y≈760,
  text past the footer, a cramped sketch area). Fix all of them.

Repeat render → look → fix until it's right. Two or three rounds is normal.

## 8. Export and hand over

```bash
PY $S/scripts/export.py N007
```
This writes `posts/<folder>/export/instagram/01.png…`, `export/x/1.png…4.png`, an `alt-text.md` in each, and
`caption.md` + `tweet.md` at the carousel root. Leave the server running and refresh his page.

Tell Raghu, short:
- the page link (`http://127.0.0.1:8765/c/<folder>`): he can click other sketch variants, edit a prompt and
  "Generate 2 more", and re-export with the buttons; "Open export folder" opens Finder,
- the hook and slide count, what you chose and why in one line, and anything that needs him (an unconfirmed
  keyword or auto-DM setup, a number to verify, a real photo to supply),
- the image spend (sum the new rows in `posts/cost-log.csv`).

## Editing an existing carousel

Edit `script.json` (words, layouts, image settings) and refresh the page; nothing needs regenerating unless a
sketch's *prompt* changed, in which case run `--slides <id>`. If the change touches the cover's charged word,
check the cover sketch still echoes it. Re-run `validate.py`, look at the slide, and re-export.

## Settings and tools

- `config.json`: image model (`gemini-3-pro-image`), cheap model, image size (2K), variants per slide, prices,
  server port (8765), the first carousel number.
- `scripts/`: `new_carousel.py`, `validate.py`, `generate_images.py`, `process_image.py`, `export.py`,
  `server.py`, `ref_to_jpg.py`, `common.py`.
- `assets/web/`: `slides.css`/`slides.js` (the slide renderer: change the visual system here, never per
  carousel), the pages, `logo.svg` (from `Site/images`) and `logo-ink.svg` (DAD recoloured to Ink, used on the CTA), `splatter.png`.
- `assets/cast/`: the DadFit Dad reference (`dad.png`) and candidates. Re-pick on the server's home page.

If Gemini returns no image (a safety block or an error), the status panel and `images/generate.log` show the
reason: soften the prompt (no injuries, no real people, no brand names) and retry that slide.
