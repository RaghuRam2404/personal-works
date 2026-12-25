import { registry } from "lecture-registry";
import { Composition, Folder } from "remotion";
import { PartVideo } from "./kit/PartVideo";

const lectures = [...new Set(registry.map((r) => r.lecture))];

// One composition per Part, e.g. "Lecture3-part04". The full lecture is the
// Parts joined by tools/render.mjs, so one Part can be fixed and redone alone.
export const Root: React.FC = () => (
  <>
    {lectures.map((lecture) => (
      <Folder key={lecture} name={lecture}>
        {registry
          .filter((r) => r.lecture === lecture)
          .map((r) => (
            <Composition
              key={r.timing.part}
              id={`${lecture}-${r.timing.part}`}
              component={PartVideo}
              durationInFrames={r.timing.durationInFrames}
              fps={r.timing.fps}
              width={1920}
              height={1080}
              defaultProps={{ lecture, part: r.timing.part, check: false }}
            />
          ))}
      </Folder>
    ))}
  </>
);
