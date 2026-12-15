---
name: lecture-html
description: Turn a lecture markdown file from Notes/lectures/ (Lecture2.md, Lecture4.md, ...) into a Google-themed study HTML page in "Notes/lectures html/" (and keep that folder's index.html listing every lecture), with a click-to-reveal Q&A refresher after every Part, syntax-highlighted code blocks, and a layout that works on phone, iPad and desktop. Use whenever the user asks to convert, render, publish or "make an html" of a lecture, wants a lecture readable on mobile/iPad, asks for refresher questions under each section, or says "lecture html", even if they don't name this skill.
---

# Lecture → study HTML

The reader is the user revising on a phone, iPad or laptop. The page reads exactly like the markdown from top to bottom, and each Part ends with a few refresher questions whose answers stay hidden until tapped.

Two pieces of work go into every page:

1. **Q&A authoring (your job).** You write the refresher questions for each Part into a JSON file.
2. **Rendering (the script's job).** `scripts/build_lecture_html.py` turns the md and the JSON into the page. It also regenerates `index.html`. Every page links to the same shared `lecture.css` and `lecture.js` in `Notes/lectures html/`, so every lecture gets the same spacing, colours and behaviour.

**Never hand-edit a generated `.html`** (lecture pages or `index.html`). If the markup is wrong, fix the script and rebuild with `--all`. If only the look or behaviour is wrong, edit the shared `Notes/lectures html/lecture.css` or `lecture.js`. Every page picks that up with no rebuild.

## Inputs and outputs

| What | Where |
|---|---|
| Lecture source (read only, never edit; the user's own record, with links to their scripts and session numbers) | `Notes/lectures/LectureN.md` |
| Reader copy (you write it; the page is built from it) | `Notes/lectures/reader/LectureN.md` |
| Refresher Q&A you write | `Notes/lectures html/qa/LectureN.qa.json` |
| Generated page | `Notes/lectures html/LectureN.html` |
| Index of all lectures (regenerated on **every** run) | `Notes/lectures html/index.html` |
| Shared style and behaviour (live, linked by every page) | `Notes/lectures html/lecture.css`, `Notes/lectures html/lecture.js` |
| Seed copies of those two files (used only if the live ones are missing, or with `--reset-assets`) | `.agents/skills/lecture-html/assets/` |
| Images the lecture uses (copied by the script) | `Notes/lectures html/images/` |

The folder must be kept together: the pages need `lecture.css`, `lecture.js` and `images/` beside them.

The user names one or more lectures, or "all". If they name none, use the newest `Notes/lectures/Lecture*.md` that has no `.qa.json` yet.

## Workflow

1. **Read the whole lecture md** (the original in `Notes/lectures/`), top to bottom. Note every `## Part N — Title` heading. Those are the sections that get a refresher.
2. **Write the reader copy `Notes/lectures/reader/LectureN.md`** (rules under "Reader copy" below). The pages are hosted online and read as self-contained lectures. Links to the user's local scripts are dead there, and "Session 7" or "Month 3" means nothing to a reader. If the reader copy already exists and the original md has changed since, update the reader copy to match.
3. **Write `Notes/lectures html/qa/LectureN.qa.json`** (format below). If the file already exists, keep the user's existing questions and add only what is missing.
4. **Build** from the project root:
   ```bash
   python3 .agents/skills/lecture-html/scripts/build_lecture_html.py Notes/lectures/LectureN.md
   ```
   (`--all` rebuilds every lecture, and `--index-only` regenerates just the index. Pygments, already in the venv, colours the code. Nothing else is needed.)
   Every run ends by rebuilding `index.html` from every `Notes/lectures/*.md` that has a built `.html`, in lecture-number order. A new lecture therefore appears in the index as soon as it is built, and its card shows the title, the first sentence or two of its intro, the Part and question counts, and a "Jump to a part" list. Don't edit the index by hand, and don't skip the index step.
5. **Read the build report** and fix every `WARNING` (missing Q&A for a Part, a Q&A key that matches no Part, a missing image or link target). Rebuild until it is clean.
6. **Check the counts.** `self-check Q&A` must equal the number of `**N. …**` questions in the md's Self-check part. `refresher Q&A` must equal the number of questions in your JSON.
7. **Check the index.** The report's `index.html ->` line must list the new lecture.
8. Reply with the html path, the number of refresher and self-check questions, and any warnings you could not clear. Keep it short.

## Reader copy

The build script uses `Notes/lectures/reader/LectureN.md` in place of `Notes/lectures/LectureN.md` whenever it exists, for the page and for the index card. It is the same lecture with the bookkeeping removed:

- **Keep everything that teaches**: every `## Part N — Title` heading exactly as it is (the Q&A keys depend on them), and every code block, number, table, run result, gotcha, derivation, image and self-check question. This is a surgical rewrite, not a summary.
- **Drop the "Source" column** of the contents table.
- **Rewrite every local-file mention** (`[2_amp.py](../../Month%202/…)`, notebooks, trace or log files, `# condensed from x.py`) so the lesson stays and the provenance goes: "The reworked script, [2 1 batchnorm.py](…), evaluates…" becomes "The reworked version evaluates…". A package layout that teaches how the code is organised (`gpt/attention.py`, `cifar/configs.py`) may stay as plain backticked names, without links.
- **Remove every session and month reference** ("Session 10 report", "Sessions 5–7", "Month 3 names MLP", "after Session 10"). Use a Part cross-reference where one pointed to other material ("the Part 10 bigram"), or plain wording ("the report", "What you should be able to do now"). Check every Part number you cite.
- **Image paths get one more `../`**, because the reader copy is one folder deeper. Check that each image resolves.
- External http(s) links and named learning sources (papers, lectures) stay. Never invent a fact.
- Apply the same rules to the Q&A JSON.
- Finish with a grep of the reader copy and the JSON for `\.py|\.ipynb|session|month ?[0-9]`. Only legitimate hits should remain, such as torch APIs, a kept package name, or "interactive session" in its plain English sense.

## Q&A file format

```json
{
  "lecture": "Lecture4.md",
  "parts": {
    "1": [
      { "q": "Why should the first loss be close to `log 27`?",
        "a": "At step 0 no character should be favoured, so the model should predict uniformly. A uniform guess over 27 characters has loss `-log(1/27) = log 27 = 3.2958`." }
    ],
    "2": [ ... ]
  }
}
```

- Keys are the Part numbers as strings (`"1"`, `"2"`, …), taken from the `## Part N — …` headings. A level-2 heading with no Part number uses its slug (lowercase, non-alphanumerics → `-`). The build warns about any key that doesn't match.
- `q` and `a` are markdown: `` `code` ``, `**bold**` and `$math$` work. An answer may contain a short fenced code block (use `\n` for newlines in JSON).
- **Skip the Self-check part.** The script already turns its `**N. question**` + answer paragraphs into click-to-reveal cards.

## How to write good refresher questions

- **3–5 questions per Part.** Use 3 for short Parts and 5 for long ones. Summary-type parts (Results, Mistakes, Pitfalls, Limitations, or anything that recaps earlier Parts) get 3 each.
- **Every answer must come from the Part's own text, code or numbers.** Quote numbers exactly as the lecture prints them. Never introduce a fact, number or method the lecture doesn't contain.
- **Test understanding.** Ask why, what-happens-if, and predict-the-shape or predict-the-number questions, roughly in the order the Part teaches them. The first question checks the Part's main idea. The later ones go to details: a shape, a line of code, a measured number, a bug that was fixed.
- **Answers are 1–3 sentences**, direct, and readable on their own. End with the reason, not just the fact.
- **Don't duplicate the Self-check questions** word for word. If an idea is already there, ask it from another angle (a number, a code line, a consequence).
- Keep the lecture's calm, plain voice. No trivia, trick questions or filler such as "Great question".

## What the page does (so you can tell the user)

- Each lecture is one `.html` file that links `lecture.css` and `lecture.js` with a `?v=<hash>` suffix, so browsers reload after the shared files change and the page is rebuilt. KaTeX (math) and the Roboto fonts come from a CDN. Offline, math falls back to readable TeX and system fonts are used.
- `index.html` is the start page: one card per lecture, linking to the page and to each Part. Every lecture page links back to it from the top bar title, the "All lectures" breadcrumb and the footer.
- Google colours: blue `#4285F4`, red `#EA4335`, yellow `#FBBC04`, green `#34A853`, on Material greys. A dark variant follows the device setting. Part chips cycle blue → red → yellow → green.
- Phone and iPad: a menu button opens the contents drawer. Desktop (≥1180px): a sticky sidebar with scroll-spy. There's also a progress bar, a "current Part" label in the top bar, and a back-to-top button.
- Code blocks show a language label and a Copy button and scroll sideways rather than wrapping. Tables scroll sideways on narrow screens. `> **Rule to remember:**`-style quotes become coloured callouts: Rule is blue, Gotcha/bug is red, Check is green, anything else is yellow.
- Each refresher has a "Show all / Hide all" button. Printing opens every answer.

## Changing the design

Edit the **live** `Notes/lectures html/lecture.css` / `lecture.js`. Spacing uses only the `--sp-1 … --sp-8` scale (4, 8, 12, 16, 24, 32, 48, 64 px) and colour uses only the tokens at the top of `lecture.css`. Keep it that way: a new rule takes a token, never a raw px or hex value.

After a design change, copy the live file back over the seed in `assets/`, so a fresh folder starts with the same look. Then run `--all`, which refreshes the `?v=` hashes so iPad and phone browsers drop their cached copy. A change to the markup in the script also needs `--all`. `--reset-assets` goes the other way: it overwrites the live files with the seed, so only use it when the user asks to restore the default look.

## Markdown the converter understands

Headings `#`–`####`, paragraphs, `**bold**`, `*italic*`, `` `code` ``, links, images (a line holding only an image becomes a figure with a caption), fenced code with a language, pipe tables (alignment too), `>` blockquotes, ordered and unordered lists (nested by indentation), `---` rules, `$$…$$` display math and `$…$` inline math. Relative links are rewritten so they still resolve from `Notes/lectures html/`. A link to a sibling lecture `.md` points to its `.html` once that page has been built. If a future lecture uses a construct outside this list and it renders wrongly, extend the parser in the script rather than changing the md.
