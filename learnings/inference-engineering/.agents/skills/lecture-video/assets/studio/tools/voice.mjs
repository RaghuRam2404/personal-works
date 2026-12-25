// npm run voice -- Lecture3 [4,5]
// script/partNN.json -> public/voiceover/*.wav + timing/partNN.json.
// Audio is cached by its text and voice, so only changed beats are spoken again.
import { execFileSync } from "node:child_process";
import { createHash } from "node:crypto";
import { existsSync, mkdirSync, renameSync, writeFileSync } from "node:fs";
import path from "node:path";
import { fail, lectureDir, parseArgs, readJson, seconds, studio } from "./lib.mjs";

const FPS = 30;
const COLORS = ["blue", "red", "yellow", "green"];
const voice = readJson(path.join(studio, "voice.json"));
const { lecture, parts } = parseArgs();

const escape = (s) => s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
const words = Object.keys(voice.pronounce).sort((a, b) => b.length - a.length);
const pattern = words.length ? new RegExp(`(?<!\\w)(${words.map(escape).join("|")})(?!\\w)`, "g") : null;
const spoken = (text) => (pattern ? text.replace(pattern, (w) => voice.pronounce[w]) : text);

let kokoro;
const engines = {
  async kokoro(text, file) {
    if (!kokoro) {
      const { KokoroTTS } = await import("kokoro-js");
      kokoro = await KokoroTTS.from_pretrained("onnx-community/Kokoro-82M-v1.0-ONNX", { dtype: "q8", device: "cpu" });
    }
    const audio = await kokoro.generate(text, { voice: voice.voice, speed: voice.speed });
    await audio.save(file);
  },
  async say(text, file) {
    const rate = String(Math.round(175 * voice.speed));
    execFileSync("say", ["-v", voice.voice, "-r", rate, "--file-format=WAVE", "--data-format=LEI16@24000", "-o", file, text]);
  },
};
const speak = engines[voice.engine] ?? fail(`voice.json: unknown engine "${voice.engine}"`);

const unique = (ids, where) => {
  const twice = ids.find((id, i) => ids.indexOf(id) !== i);
  if (twice) fail(`${where}: duplicate id "${twice}"`);
};

let total = 0;
for (const part of parts) {
  const script = readJson(path.join(lectureDir(lecture), "script", `${part}.json`));
  const number = /^part\d+$/.test(part) ? Number(part.slice(4)) : null;
  unique(script.scenes.map((s) => s.id), part);
  let from = 0;
  const scenes = [];
  for (const scene of script.scenes) {
    if (!scene.beats?.length) fail(`${part}/${scene.id}: no beats`);
    unique(scene.beats.map((b) => b.id), `${part}/${scene.id}`);
    let at = Math.round(voice.leadSeconds * FPS);
    const beats = [];
    for (const beat of scene.beats) {
      const where = `${part}/${scene.id}/${beat.id}`;
      if (!beat.say?.trim()) fail(`${where}: "say" is empty`);
      if (beat.say.length > 420) fail(`${where}: ${beat.say.length} characters. The voice cuts off long text; split the beat (max 420).`);
      const odd = beat.say.match(/[`*_=<>{}[\]$\\^|]/);
      if (odd) fail(`${where}: "${odd[0]}" cannot be spoken. Write it out in words.`);
      const text = spoken(beat.say);
      const key = createHash("sha256").update(JSON.stringify([voice.engine, voice.voice, voice.speed, text])).digest("hex").slice(0, 16);
      const file = `voiceover/${lecture}/${key}.wav`;
      const full = path.join(studio, "public", file);
      if (!existsSync(full)) {
        mkdirSync(path.dirname(full), { recursive: true });
        const partial = full.replace(/\.wav$/, `.${process.pid}.wav`);
        await speak(text, partial);
        renameSync(partial, full);
      }
      const speechEnd = at + Math.ceil(seconds(full) * FPS);
      const end = speechEnd + Math.round((voice.gapSeconds + (beat.hold ?? 0)) * FPS);
      beats.push({ id: beat.id, from: at, speechEnd, end, file, text: beat.say });
      at = end;
    }
    const durationInFrames = at + Math.round(voice.tailSeconds * FPS);
    scenes.push({ id: scene.id, title: scene.title ?? "", full: scene.full ?? false, from, durationInFrames, beats });
    from += durationInFrames;
  }
  const timing = {
    part, number, title: script.title, color: number === null ? "blue" : COLORS[(number - 1) % 4],
    fps: FPS, durationInFrames: from, scenes,
  };
  const out = path.join(lectureDir(lecture), "timing", `${part}.json`);
  mkdirSync(path.dirname(out), { recursive: true });
  writeFileSync(out, JSON.stringify(timing, null, 1) + "\n");
  total += from / FPS;
  console.log(`${part}  ${(from / FPS).toFixed(0).padStart(4)}s  ${scenes.length} scenes`);
}
console.log(`total ${Math.floor(total / 60)}m ${Math.round(total % 60)}s`);
