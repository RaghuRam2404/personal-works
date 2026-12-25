export type BeatTiming = {
  id: string;
  from: number; // frame, relative to the scene
  speechEnd: number; // frame the voice stops
  end: number; // speechEnd + gap + hold
  file: string; // relative to public/
  text: string;
};

export type SceneTiming = {
  id: string;
  title: string;
  full: boolean; // true: no header, the scene owns the whole frame
  from: number;
  durationInFrames: number;
  beats: BeatTiming[];
};

export type PartTiming = {
  part: string;
  number: number | null; // null for the intro and the outro
  title: string;
  color: "blue" | "red" | "yellow" | "green";
  fps: number;
  durationInFrames: number;
  scenes: SceneTiming[];
};

export type RegistryEntry = {
  lecture: string;
  timing: PartTiming;
  scenes: Record<string, React.FC>;
};
