// Regenerates src/registry.gen.ts (used by Studio and tsc) from every finished part.
import { existsSync, readdirSync } from "node:fs";
import path from "node:path";
import { lectureDir, studio, writeRegistry } from "./lib.mjs";

const root = path.join(studio, "src/lectures");
const wanted = [];
for (const lecture of existsSync(root) ? readdirSync(root).sort() : []) {
  const timing = path.join(lectureDir(lecture), "timing");
  if (!existsSync(timing)) continue;
  for (const file of readdirSync(timing).sort()) {
    const part = file.replace(/\.json$/, "");
    if (existsSync(path.join(lectureDir(lecture), `${part}.tsx`))) wanted.push({ lecture, part });
  }
}
writeRegistry(path.join(studio, "src/registry.gen.ts"), wanted);
console.log(`registry: ${wanted.length} parts`);
