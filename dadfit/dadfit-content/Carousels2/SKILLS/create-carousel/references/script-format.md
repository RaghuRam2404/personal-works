# script.json format

One file per carousel (`posts/<folder>/script.json`) holds every word, every image prompt, the
caption, the tweet and the X cut. The renderer (`assets/web/slides.js`) draws slides from it, so
**edit this file to change a slide**, then refresh the page. A complete example that uses every
layout: [example-script.json](example-script.json).

## Top level

| Field | Required | Notes |
|---|---|---|
| `number` | yes | Running carousel number (from `new_carousel.py`). Internal only; not printed on the slides. |
| `type` | yes | Internal label (not printed) from brand kit §7: MYTH, MISTAKES, HOW-TO, RULES, LIST, SCIENCE, STORY, SWAP, PLAN, TRUTH, ESSAY, ALERT |
| `funnel` | yes | TOFU / MOFU / BOFU (brand kit §9) |
| `story` | yes | One or two sentences: what this carousel is for. Keeps edits honest. |
| `slides` | yes | Ordered list; ids `"01"`, `"02"`, … |
| `x_cut` | yes | Exactly 4 slide ids: cover, best "aha", save slide, CTA (§10.1) |
| `caption` | yes | Instagram caption. Hook line, 2–4 short lines, CTA, 3–5 hashtags. Plain text. |
| `tweet` | yes | String, or a list of strings for a thread. Each ≤ 280 characters. Line 1 = the slide-2 sentence (§10.2). |
| `progress` | no | `true` adds the 4 px green progress bar (long essays only) |

## Inline markup (any text field)

| Write | Renders | Use for |
|---|---|---|
| `[WORD]` | Green highlighter box, Ink text | The cover's one charged word; the recap's last item; never elsewhere |
| `*words*` | Italic. In serif headlines: **Green Ink** italic payoff | The payoff phrase in a body headline (max one per slide) |
| `**words**` | Bold | A key phrase in body copy |
| `~~words~~` | Graphite + strikethrough | The "wrong" version |

Green budget (§2.3): at most **one green moment in the type** per slide (a box *or* a payoff), plus the
green object in the sketch.

## Layouts

Every slide has `id`, `layout`, and optionally `bg` (`"paper"` or `"deep"`; the default is paper, but
rehook and breath default to deep) and `image` (see below).

### `cover` (§5.1)
```json
{ "id": "01", "layout": "cover",
  "setup": "THE ₹40 HABIT",                 // optional two-tier setup line (§4.2)
  "lines": ["DESK DADS", "[DON'T LOSE]", "WEIGHT IN GYMS."],   // 3–7 words, ≤4 lines, box on its own line
  "promise": "It's the 10 hours in the chair.",               // optional italic line
  "size": 132,                              // optional headline px; it auto-shrinks to fit y≈760
  "image": { "prompt": "…", "alt": "…" } }
```
Optional layout fields, to make a cover look different from the last ones: `"align": "center"` centres the text block (Rishi's poster look); `"textAt": "bottom"` puts the sketch at the top and pins the text block to the bottom (it ends at y=1200); `"bg": "deep"` uses Paper Deep. The byline `BY RAGHU AT DADFIT` is added automatically. The cover carries no logo; the DADFIT wordmark appears only on the CTA (added automatically).

### `rehook` (§5.2): slide 2
`headline` (serif, with a `*payoff*`), `body` (list of 1–2 short paragraphs), `closer` (bold; must end on
"Here are the N...", a colon or an ellipsis). Optional `kicker`, `top` (px).

### `body` (§5.3): one idea + optional sketch
`kicker` (e.g. `"STEP 02"`, `"MYTH"`, `"FOR EXAMPLE"`; plain words, nothing is added in front), `headline`, `body` (list), `closer`, `image`.

### `breath` (§5.4): one line alone
`text` (serif, centred), optional `sub` (one small Graphite line).

### `contrast` (§5.5): myth vs truth, before vs after
Either two columns:
```json
"bad":  { "label": "Myth",  "items": ["5 days a week in the gym"] },
"good": { "label": "Truth", "items": ["8,000 steps on most days"] }
```
or stacked pairs (better for longer lines):
```json
"pairs": [ { "bad": "Skipping breakfast", "good": "Protein at breakfast: 2 eggs + dal" } ]
```
Plus `kicker`, `headline` (optional), `closer`. The losing side is drawn in Graphite with a strikethrough
and ✕ automatically; the winning side gets the Green Ink ✓.

### `stat` (§5.6)
`number` (`"8,000"`), `unit` (`"STEPS"`, optional), `line`, `closer`, `source` (only for an outside number such as a study or survey; leave it out for DadFit's own numbers from the Ideology or Raghu's facts, which never show a source line; required for any external
number), `after: true` (Green Ink number, for the "after" figure), `circle: false` to drop the hand-drawn
green circle. Optional `kicker`, `headline`.

### `beforeafter` (§8.6): two real photos of Raghu
Only with his own photos. `before` / `after` are `{"photo": "<id>", "label": "APR 2019: 96 KG"}`, where
`<id>` is the id used on import (`11-before`, `11-after`). Labels are plain, e.g. `"APR 2019: 96 KG"`. Both people are scaled to the same height so they
read at the same size; columns follow each pose. The after label sits in the green box, so this slide's green
moment is spent: no italic green payoff in `headline`. Plus `kicker`, `headline`, `line`, `closer`, `alt`.
Optional per side: `scale` (e.g. 0.9) to fine-tune; `photoHeight` caps the height (default 580).
Counts as one inner image in the budget.

### `recap` (§5.7): the save slide
`style`: `"chain"` (items joined by →; the last item gets the green box automatically), `"checklist"`
(✓ rows, the last one bold), or `"table"` with `"table": {"cols": [...], "rows": [[...], ...]}`.
Plus `kicker`, `headline`, `items`, `closer`.

### `bridge` (§5.8)
`headline` (serif, names the real bottleneck), optional `body`, `closer`, `kicker`, `image`, `top`.

### `cta` (§5.9)
```json
{ "layout": "cta",
  "qualifier": "If you're a desk dad who wants the plan without the gym guilt,",
  "action": "COMMENT THE WORD",
  "keyword": "ASSESS",
  "promise": "and I'll send you the 2-minute DadFit check.",
  "x": { "action": "REPLY WITH", "promise": "and I'll DM you the 2-minute DadFit check." },
  "image": { "prompt": "A cloth measuring tape coiled on a table, the tape in flat green (#34C363) …" } }
```
`x` overrides any field for the X export (§10.3). For TOFU, drop `keyword` and use for example
`"action": "SAVE THIS FOR MONDAY"` / `"x": {"action": "BOOKMARK THIS FOR MONDAY"}`. In `x`, set `"keyword": null`
to hide the keyword box on X only.

## `image` object

| Field | Notes |
|---|---|
| `prompt` | Subject + metaphor + the ONE green object, in plain words. The style block is appended automatically. Say **"the DadFit Dad"** whenever he appears; that phrase attaches the character reference. |
| `alt` | One sentence describing the sketch; appended to the slide's alt text |
| `position` | `"bottom"` (default) or `"top"` (sketch above the text: an alternation tool, §5) |
| `height` | Sketch height in px when `position` is `"top"` (default 500) |
| `scale` | Multiplier on the auto-fit size (0.6–1.2), applied after fitting |
| `x`, `y` | Nudge in px (positive = right / down) |
| `maxH` | Cap on the subject's height in px (cover 640, others 560 by default) |
| `maxW` | Cap on the subject's width in px (default 1000) |
| `overlapPx` | **Cover only.** Lifts the sketch this many px *over* the text and draws its silhouette opaque on top: the overlap trick. Use 40–160 only when the subject's top is narrow (a head, a balloon, a plant) and doesn't hide words; always check the render. |

Placement is automatic: the processor measures the subject's bounding box (ignoring stray specks),
and the renderer fits that box into the space left under the text, centred, bottom at y≈1230–1250.
Stray specks above the subject and the image edges are faded out during processing.

## Files the pipeline writes (don't edit by hand)

- `images/raw/<id>-vN.(jpg|png)`: what Gemini returned
- `images/final/<id>-vN.png` + `-mask.png`: brand-exact ink layer + silhouette
- `images/manifest.json`: variants per slide and which one is `selected` (0-based). The page changes it;
  you may too.
- `images/status.json`, `images/generate.log`: generation progress
- `export/instagram/01.png…`, `export/x/1.png…4.png`, `alt-text.md` in each; `caption.md`, `tweet.md` at the root
