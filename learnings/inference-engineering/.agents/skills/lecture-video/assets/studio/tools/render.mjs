// npm run render -- Lecture3 [4,5]
// Renders each part to .cache/render/, reusing parts whose inputs did not change.
// With no part list it also joins them into "../Lecture3.mp4" with chapters and
// subtitles, plus "../Lecture3.srt".
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, readFileSync, readdirSync, renameSync, rmSync, writeFileSync } from "node:fs";
import path from "node:path";
import { renderMedia, selectComposition } from "@remotion/renderer";
import { bundleParts, cache, fail, lectureDir, parseArgs, readJson, run, seconds, studio } from "./lib.mjs";

const { lecture, parts, all } = parseArgs();
const dir = path.join(cache, "render", lecture);
mkdirSync(dir, { recursive: true });
const src = lectureDir(lecture);

const content = readJson(path.join(src, "content.json"));
if (parts.length === all.length) {
  const missing = content.parts.filter((p) => !all.includes(p.id)).map((p) => p.id);
  if (missing.length) console.log(`note: no video for ${missing.join(", ")}`);
}

const kit = readdirSync(path.join(studio, "src/kit")).sort().map((f) => path.join(studio, "src/kit", f));
const digest = (part) => {
  const hash = createHash("sha256");
  for (const file of [...kit, path.join(src, "content.json"), path.join(src, `${part}.tsx`), path.join(src, "timing", `${part}.json`)]) {
    if (!existsSync(file)) fail(`Missing ${file}`);
    hash.update(readFileSync(file));
  }
  return hash.digest("hex").slice(0, 12);
};
const video = Object.fromEntries(parts.map((p) => [p, path.join(dir, `${p}-${digest(p)}.mp4`)]));
const stale = parts.filter((p) => !existsSync(video[p]));

if (stale.length) {
  const serveUrl = await bundleParts(lecture, stale);
  for (const part of stale) {
    const started = Date.now();
    const inputProps = { lecture, part, check: false };
    const composition = await selectComposition({ serveUrl, id: `${lecture}-${part}`, inputProps });
    const partial = path.join(dir, `${part}.partial.mp4`);
    await renderMedia({ composition, serveUrl, inputProps, codec: "h264", crf: 20, outputLocation: partial });
    for (const old of readdirSync(dir).filter((f) => f.startsWith(`${part}-`))) rmSync(path.join(dir, old));
    renameSync(partial, video[part]);
    console.log(`${part}: ${(composition.durationInFrames / 30).toFixed(0)}s of video in ${((Date.now() - started) / 1000).toFixed(0)}s`);
  }
  rmSync(serveUrl, { recursive: true, force: true });
}

if (parts.length !== all.length) {
  parts.forEach((p) => console.log(video[p]));
  process.exit(0);
}

// Join.
const stamp = (s) => {
  const ms = Math.round(s * 1000);
  const pad = (n, w = 2) => String(n).padStart(w, "0");
  return `${pad(Math.floor(ms / 3600000))}:${pad(Math.floor(ms / 60000) % 60)}:${pad(Math.floor(ms / 1000) % 60)},${pad(ms % 1000, 3)}`;
};
const meta = [";FFMETADATA1", `title=${`${lecture}: ${content.title}`.replace(/([=;#\\])/g, "\\$1")}`];
const srt = [];
let offset = 0;
for (const part of parts) {
  const t = readJson(path.join(src, "timing", `${part}.json`));
  const length = t.durationInFrames / t.fps;
  const title = `${t.number === null ? "" : `${t.number}. `}${t.title.replace(/[`*$]/g, "")}`;
  meta.push("[CHAPTER]", "TIMEBASE=1/1000", `START=${Math.round(offset * 1000)}`, `END=${Math.round((offset + length) * 1000)}`,
    `title=${title.replace(/([=;#\\])/g, "\\$1")}`);
  for (const scene of t.scenes) {
    for (const beat of scene.beats) {
      // Split a beat into one-sentence cues, timed by their share of the characters.
      const cues = beat.text.match(/[^.?!]+(?:[.?!]+(?!\s|$)[^.?!]*)*[.?!]*\s*/g) ?? [beat.text];
      const chars = cues.reduce((n, c) => n + c.length, 0);
      let at = offset + (scene.from + beat.from) / t.fps;
      for (const cue of cues) {
        const span = ((beat.speechEnd - beat.from) / t.fps) * (cue.length / chars);
        srt.push(`${srt.length + 1}\n${stamp(at)} --> ${stamp(at + span)}\n${cue.trim()}\n`);
        at += span;
      }
    }
  }
  offset += length;
}
const file = (name) => path.join(dir, name);
writeFileSync(file("list.txt"), parts.map((p) => `file '${path.basename(video[p])}'`).join("\n") + "\n");
writeFileSync(file("chapters.txt"), meta.join("\n") + "\n");
const out = path.join(studio, "..", `${lecture}.mp4`);
const srtOut = path.join(studio, "..", `${lecture}.srt`);
writeFileSync(srtOut, srt.join("\n"));
const joined = file("joined.partial.mp4");
run("ffmpeg", ["-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", file("list.txt"), "-i", srtOut, "-i", file("chapters.txt"),
  "-map", "0:v", "-map", "0:a", "-map", "1:s", "-map_metadata", "2", "-map_chapters", "2",
  "-c:v", "copy", "-af", "loudnorm=I=-16:TP=-1.5", "-ar", "48000", "-c:a", "aac", "-b:a", "160k",
  "-c:s", "mov_text", "-metadata:s:s:0", "language=eng", "-movflags", "+faststart", joined]);
const actual = seconds(joined);
if (Math.abs(actual - offset) > 1) fail(`Joined video is ${actual}s, expected ${offset}s: ${joined}`);
renameSync(joined, out);
console.log(`${path.resolve(out)}  ${Math.floor(actual / 60)}m ${Math.round(actual % 60)}s, ${parts.length} chapters`);
