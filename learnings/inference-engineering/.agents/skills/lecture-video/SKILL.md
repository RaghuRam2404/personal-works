---
name: lecture-video
description: Turn a lecture page from "Notes/lectures html/" (Lecture1.html, Lecture3.html, ...) into a detailed, narrated refresher video (MP4 with chapters and subtitles) built with Remotion. Use whenever the user asks for a video, narrated or animated version, "refresher video", "watchable" recap or explainer of a lecture or of some of its Parts, or wants to fix, re-voice or re-render an existing lecture video, even if they don't name this skill.
---

# Lecture video

Input: one page from `Notes/lectures html/`, or some of its Parts. Output: `Notes/lecture videos/LectureN.mp4`, a voiced video with one chapter per Part and switchable subtitles.

**Who watches it:** the user, weeks after doing the work. They have understood this once and want it back without rereading. So the video rebuilds each idea from its reason, shows it moving, and makes them recall it. It is not a first lesson and not the page read aloud.

If the user names no lecture, list the pages and ask which one. If they name Parts, build only those. Otherwise build the whole lecture.

## Load first

1. Invoke the `remotion-best-practices` skill, then read its `remotion-markup/REFERENCE.md`, `remotion-markup/timing.md` and `remotion-create/video-layout.md`. Read others (`transitions.md`, `3d.md`, `audio.md`, ...) only when a scene needs them.
2. Read [references/authoring.md](references/authoring.md): the script format, the scene kit and the quality rules.

Where they differ, this skill wins on three points: the project comes from this skill's seed (not `create-video`), the voice is local (not ElevenLabs), and beats set the timing (not hand-counted frames).

## Where things live

```
Notes/lecture videos/
  Lecture3.mp4, Lecture3.srt        the result (mp4 is gitignored)
  studio/                           one Remotion project for all lectures
    voice.json                      voice, speed, pauses, pronunciations
    src/kit/                        shared look and components
    src/lectures/Lecture3/
      source/part04.md              the Part as plain text: what a writer reads
      content.json                  exact code, tables and math by block id
      storyboard.md                 the plan
      script/part04.json            narration, split into scenes and beats
      timing/part04.json            generated from the audio, never edited
      part04.tsx                    the scenes
```

`intro` and `outro` are parts too (`script/intro.json`, `intro.tsx`).

## Workflow

### 1. Prepare

From the project root (needs `node`, `npm`, `ffmpeg`):

```bash
python3 .agents/skills/lecture-video/scripts/prepare_lecture.py "Notes/lectures html/Lecture3.html"
cd "Notes/lecture videos/studio" && npm install     # first time only
```

It creates the project if missing and never overwrites an existing one. Run it again after a lecture page changes; it refreshes `source/` and `content.json` and leaves scripts and scenes alone. The first voice run downloads a model of about 90 MB and the first check downloads a headless Chrome of about 140 MB.

If `LectureN/` already has scripts and scenes, this is an edit. Go to "Changing a video".

### 2. Storyboard

Read every `source/*.md` yourself. Write `storyboard.md`:

- **Thread:** the one sentence the whole video keeps returning to. The lecture's intro usually states it.
- **Running examples:** the concrete values reused across Parts (for example `a=3, b=10`), so a viewer meets the same objects again.
- **Visual vocabulary:** how each recurring thing is drawn everywhere (gradient = red arrow going backward, embedding row = blue cells, ...).
- **One row per Part:** the question it answers, the 1 to 3 ideas that must survive, the central animation, the recall question, target length.

Depth goes where the ideas are hard. Typical is 1.5 to 3 minutes a Part, at about 150 spoken words a minute. A Part of results or pitfalls may need 1 minute. A closing self-check Part becomes a quiz of its best 5 to 8 questions. That makes 25 to 45 minutes for a full lecture.

Tell the user the thread and the expected length in a line or two and carry on. Don't wait for approval unless they asked to review the plan.

### 3. Pilot one Part yourself

Pick a Part with code and a diagram. Take it through script, voice, scenes and check (the commands are in authoring.md). This settles the voice, the pace and the look before anything is multiplied. If the kit lacks something several Parts need, add it to `src/kit/` now.

### 4. Build the other Parts with subagents

Split the remaining Parts, in lecture order, among **at most 4** general-purpose subagents running at once, 3 to 5 neighbouring Parts each. For 3 Parts or fewer, do them yourself. Write the intro and outro yourself, last, when you know what the video says.

Each subagent starts with no context. Give it:

- its Parts, and the absolute path of `studio/`
- files to read first: `storyboard.md`, authoring.md, the pilot's `script/` and `.tsx` as the standard to match, the three Remotion files from "Load first" (absolute paths), and its own `source/partNN.md`
- ownership: it writes only `script/partNN.json` and `partNN.tsx` for its Parts. It does not touch `src/kit/`, `voice.json` or another Part. If it needs a kit change or a pronunciation, it builds a local version and says so in its report.
- done means: `npm run voice` and `npm run check` pass for its Parts, and it has **looked at every contact sheet** and fixed what it saw
- report back: length per Part, anything left out of the source and why, kit or pronunciation requests

The voice and check tools build only the Parts they are given, so agents can run them at the same time.

### 5. Review with fresh eyes

Start one reviewer subagent that did not write any of it (two for more than 12 Parts). Give it the paths, not your opinion. For each Part it compares `source/`, `script/` and the contact sheets, and reports:

- **Wrong:** a number, formula, shape, claim or code line that differs from the source, or a claim the source does not make
- **Missing:** an idea the storyboard says must survive
- **Mismatch:** the voice says one thing while the screen shows another
- **Unreadable or dull:** crowded frames, or a scene that is only bullet points

Check each finding against the source, then fix the real ones. Apply kit and pronunciation requests here. After a kit change, run `npm run check` on every Part.

### 6. Render

```bash
npm run types
npm run check -- Lecture3
npm run render -- Lecture3
```

Rendering runs at roughly 3x real time on this Mac, so a 30-minute video takes about 10 minutes. Run it in the background. Finished Parts are cached, so an interrupted render resumes and a fix re-renders only its own Part.

### 7. Verify the file, then report

- `render` prints the length and the number of chapters. Compare them with the storyboard.
- Pull 6 frames spread over the MP4 with `ffmpeg` and look at them.
- You cannot hear the audio. Say so, and name the words most likely to be mispronounced so the user can listen for them.

Report the path, the length, the chapters, and anything skipped. For a subset of Parts, say which.

## Changing a video

| Change | Do |
|---|---|
| Wording | edit `script/partNN.json`, then `voice`, `check`, `render`. Only changed beats are spoken again. |
| A visual | edit `partNN.tsx`, then `check`, `render` |
| Pronunciation | add to `pronounce` in `voice.json`, then `voice`, `render` |
| Voice or speed | edit `voice.json` (`af_heart`, `am_michael`, `bf_emma`, `bm_george`, ...), then `voice`, `check`, `render`. This respeaks everything. |
| Look of every lecture | edit `src/kit/`, `check` all, and copy the file back to this skill's `assets/studio/src/kit/` so the seed keeps up |
| Preview by hand | `npm run studio` |

`"engine": "say"` with a macOS voice name also works, but sounds robotic. If the user asks for ElevenLabs or another hosted voice, add an engine to `tools/voice.mjs` following the Remotion skill's `voiceover.md`. Tell them first that it sends the narration to that service and may cost money.

Never edit the lecture's HTML or markdown, or the user's code, from this skill. If the source looks wrong, tell the user.
