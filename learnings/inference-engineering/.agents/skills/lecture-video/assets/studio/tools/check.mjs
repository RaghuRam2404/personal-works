// npm run check -- Lecture3 [4,5]
// One still at the end of every beat (everything that beat adds is on screen),
// contact sheets, and a failing exit code for layout faults.
import { mkdirSync, rmSync } from "node:fs";
import path from "node:path";
import { openBrowser, renderStill, selectComposition } from "@remotion/renderer";
import { bundleParts, cache, lectureDir, parseArgs, readJson, run } from "./lib.mjs";

const { lecture, parts } = parseArgs();
const serveUrl = await bundleParts(lecture, parts);
const browser = await openBrowser("chrome");
const problems = new Set();

for (const part of parts) {
  const timing = readJson(path.join(lectureDir(lecture), "timing", `${part}.json`));
  const dir = path.join(cache, "check", lecture, part);
  rmSync(dir, { recursive: true, force: true });
  mkdirSync(dir, { recursive: true });
  const inputProps = { lecture, part, check: true };
  const composition = await selectComposition({ serveUrl, id: `${lecture}-${part}`, inputProps, puppeteerInstance: browser });
  const shots = timing.scenes.flatMap((scene) =>
    scene.beats.map((beat) => ({ name: `${scene.id}.${beat.id}`, frame: scene.from + beat.end - 1 })),
  );
  const shoot = async ({ name, frame }, i) => {
    await renderStill({
      composition, serveUrl, inputProps, frame, scale: 0.5, puppeteerInstance: browser,
      output: path.join(dir, `${String(i + 1).padStart(2, "0")}-${name}.png`),
      onBrowserLog: (log) => log.text.startsWith("LAYOUT") && problems.add(`${part} ${log.text}`),
    });
  };
  const queue = shots.map((shot, i) => [shot, i]);
  await Promise.all(Array.from({ length: 4 }, async () => {
    for (let job = queue.shift(); job; job = queue.shift()) await shoot(...job);
  }));
  // 2 x 3 per sheet: still large enough to read the text.
  run("ffmpeg", ["-v", "error", "-y", "-pattern_type", "glob", "-framerate", "1", "-i", path.join(dir, "[0-9]*.png"),
    "-vf", "scale=800:-1,tile=2x3:padding=12:color=gray", path.join(dir, "sheet-%d.png")]);
  console.log(`${part}: ${shots.length} stills, ${Math.ceil(shots.length / 6)} sheet(s) in ${dir}`);
  shots.forEach((s, i) => console.log(`  ${i + 1} ${s.name}`));
}
await browser.close({ silent: true });
rmSync(serveUrl, { recursive: true, force: true });
if (problems.size) {
  console.error([...problems].join("\n"));
  process.exit(1);
}
console.log("layout ok");
