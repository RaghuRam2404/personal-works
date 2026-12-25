import { createContext, useContext } from "react";
import { Easing, interpolate, useCurrentFrame } from "remotion";
import type { SceneTiming } from "./types";

export const SceneContext = createContext<SceneTiming | null>(null);

export const useScene = () => {
  const scene = useContext(SceneContext);
  if (!scene) throw new Error("useScene() must be used inside a lecture scene");
  return scene;
};

const clamp = {
  extrapolateLeft: "clamp",
  extrapolateRight: "clamp",
  easing: Easing.bezier(0.16, 1, 0.3, 1),
} as const;

/**
 * Everything on screen is timed from what the voice is saying.
 *   const seed = useBeat("seed");
 *   seed.enter     0 -> 1 over the first 0.6s of the beat, then stays 1
 *   seed.progress  0 -> 1 linearly over the whole beat
 *   seed.active    the voice is on this beat now
 *   seed.started   the beat has begun
 * Do not call it inside a nested <Sequence>: that shifts the frame counter.
 */
export const useBeat = (id: string) => {
  const frame = useCurrentFrame();
  const scene = useScene();
  const beat = scene.beats.find((b) => b.id === id);
  if (!beat) {
    const known = scene.beats.map((b) => b.id).join(", ");
    throw new Error(`Scene "${scene.id}" has no beat "${id}". Known beats: ${known}`);
  }
  return {
    ...beat,
    enter: interpolate(frame, [beat.from, beat.from + 18], [0, 1], clamp),
    progress: interpolate(frame, [beat.from, beat.end], [0, 1], {
      extrapolateLeft: "clamp",
      extrapolateRight: "clamp",
    }),
    active: frame >= beat.from && frame < beat.end,
    started: frame >= beat.from,
  };
};

/** Id of the latest beat in `ids` that has started, or null. */
export const useLatestBeat = (ids: string[]) => {
  const frame = useCurrentFrame();
  const scene = useScene();
  let latest: string | null = null;
  for (const id of ids) {
    const beat = scene.beats.find((b) => b.id === id);
    if (!beat) throw new Error(`Scene "${scene.id}" has no beat "${id}"`);
    if (frame >= beat.from) latest = id;
  }
  return latest;
};

/** Holds its layout slot from the start; appears when beat `at` starts. */
export const Reveal: React.FC<{
  at: string;
  children: React.ReactNode;
  style?: React.CSSProperties;
}> = ({ at, children, style }) => {
  const { enter } = useBeat(at);
  return (
    <div style={{ ...style, opacity: enter, translate: `0px ${(1 - enter) * 24}px` }}>{children}</div>
  );
};
