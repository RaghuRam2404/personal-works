import { Audio } from "@remotion/media";
import { registry } from "lecture-registry";
import { useLayoutEffect, useRef } from "react";
import { AbsoluteFill, Sequence, interpolate, staticFile, useCurrentFrame } from "remotion";
import { SceneContext } from "./beats";
import { Rich } from "./Rich";
import { accents, color, font, size, space } from "./theme";
import type { PartTiming, SceneTiming } from "./types";

/** In check mode, report layout faults to the console; tools/check.mjs fails on them. */
const useLayoutCheck = (on: boolean, scene: string) => {
  const ref = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    const root = ref.current;
    if (!on || !root) return;
    const measure = () => {
      const box = root.getBoundingClientRect();
      if (box.width === 0) return; // the page is still hidden; the observer fires again when it is shown
      // Elements come parent first, so the last fault found is the innermost one.
      let fault = "";
      for (const el of [root, ...root.querySelectorAll<HTMLElement | SVGElement>("*")]) {
        if (el.closest(".katex") && !el.classList.contains("katex")) continue;
        if (el.tagName === "SPAN" && !el.textContent?.trim()) continue; // line breaks inside code
        const r = el.getBoundingClientRect();
        const what = (el.textContent ?? "").trim().slice(0, 50) || el.tagName;
        if (r.left < box.left - 2 || r.right > box.right + 2 || r.top < box.top - 2 || r.bottom > box.bottom + 26) {
          fault = `outside the safe area: "${what}"`;
        }
        if (el instanceof HTMLElement && el.scrollWidth > el.clientWidth + 2 && getComputedStyle(el).display !== "inline") {
          fault = `content wider than its box: "${what}"`;
        }
        const ownText = [...el.childNodes].some((n) => n.nodeType === 3 && n.textContent?.trim());
        if (ownText && parseFloat(getComputedStyle(el).fontSize) < 25) {
          fault = `text too small to read: "${what}"`;
        }
      }
      if (fault) console.error(`LAYOUT ${scene}: ${fault}`);
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(root);
    return () => observer.disconnect();
  });
  return ref;
};

const SceneFrame: React.FC<{
  timing: PartTiming;
  scene: SceneTiming;
  check: boolean;
  children: React.ReactNode;
}> = ({ timing, scene, check, children }) => {
  const frame = useCurrentFrame();
  const accent = accents[timing.color];
  const body = useLayoutCheck(check, scene.id);
  return (
    <AbsoluteFill
      style={{
        padding: `${space.safeY}px ${space.safeX}px`,
        gap: space.l,
        fontFamily: font.sans,
        color: color.text,
        opacity: interpolate(frame, [0, 10, scene.durationInFrames - 8, scene.durationInFrames], [0, 1, 1, 0], {
          extrapolateLeft: "clamp",
          extrapolateRight: "clamp",
        }),
      }}
    >
      {scene.full ? null : (
        <div>
          <div style={{ fontSize: size.label, fontWeight: 500, color: accent.ink, marginBottom: space.xs }}>
            {timing.number === null ? null : `Part ${timing.number}: `}
            {timing.title.replace(/[`*$]/g, "")}
          </div>
          <div style={{ fontSize: size.title, fontWeight: 700, lineHeight: 1.15 }}><Rich>{scene.title}</Rich></div>
        </div>
      )}
      <div
        ref={body}
        style={{ flex: 1, minHeight: 0, display: "flex", flexDirection: "column", justifyContent: "center", gap: space.l }}
      >
        {children}
      </div>
    </AbsoluteFill>
  );
};

const Progress: React.FC<{ timing: PartTiming }> = ({ timing }) => {
  const frame = useCurrentFrame();
  return (
    <AbsoluteFill style={{ justifyContent: "flex-end" }}>
      <div style={{ height: 10, width: `${(frame / timing.durationInFrames) * 100}%`, background: accents[timing.color].brand }} />
    </AbsoluteFill>
  );
};

export const PartVideo: React.FC<{ lecture: string; part: string; check: boolean }> = ({ lecture, part, check }) => {
  const entry = registry.find((r) => r.lecture === lecture && r.timing.part === part);
  if (!entry) throw new Error(`No ${lecture} ${part} in the registry`);
  const { timing, scenes } = entry;
  return (
    <AbsoluteFill style={{ background: color.bg }}>
      {timing.scenes.map((scene) => {
        const Scene = scenes[scene.id];
        if (!Scene) throw new Error(`${part}.tsx exports no scene "${scene.id}"`);
        return (
          <Sequence key={scene.id} name={scene.id} from={scene.from} durationInFrames={scene.durationInFrames} premountFor={30}>
            <SceneContext.Provider value={scene}>
              <SceneFrame timing={timing} scene={scene} check={check}><Scene /></SceneFrame>
            </SceneContext.Provider>
            {scene.beats.map((beat) => (
              <Sequence key={beat.id} name={`voice ${beat.id}`} from={beat.from} durationInFrames={beat.end - beat.from} premountFor={30}>
                <Audio src={staticFile(beat.file)} />
              </Sequence>
            ))}
          </Sequence>
        );
      })}
      <Progress timing={timing} />
    </AbsoluteFill>
  );
};
