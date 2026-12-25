import { Img, interpolate, staticFile, useCurrentFrame, useVideoConfig } from "remotion";
import { Reveal, useBeat, useLatestBeat } from "./beats";
import { Rich } from "./Rich";
import { accents, color, font, size, space, type Accent } from "./theme";

/** One line per beat. Keep to 4 or fewer, and keep them short: the voice carries the detail. */
export const Points: React.FC<{ items: { at: string; text: string }[]; accent?: Accent }> = ({
  items,
  accent = "blue",
}) => (
  <div style={{ display: "flex", flexDirection: "column", gap: space.m }}>
    {items.map((item) => (
      <Reveal key={item.at} at={item.at} style={{ display: "flex", gap: space.m, fontSize: size.body, lineHeight: 1.35 }}>
        <span style={{ width: 16, height: 16, borderRadius: 8, marginTop: 20, flexShrink: 0, background: accents[accent].brand }} />
        <span><Rich>{item.text}</Rich></span>
      </Reveal>
    ))}
  </div>
);

export const Callout: React.FC<{ at: string; label: string; accent?: Accent; children: string }> = ({
  at,
  label,
  accent = "blue",
  children,
}) => (
  <Reveal
    at={at}
    style={{
      background: accents[accent].soft,
      borderLeft: `10px solid ${accents[accent].brand}`,
      borderRadius: 20,
      padding: "28px 36px",
      fontSize: size.body,
      lineHeight: 1.35,
    }}
  >
    <div style={{ fontSize: size.label, fontWeight: 700, color: accents[accent].ink, marginBottom: space.xs }}>{label}</div>
    <Rich>{children}</Rich>
  </Reveal>
);

/** `rowAt` gives each row's beat (rows without one show from the start). `focus` highlights rows, 0-based. */
export const DataTable: React.FC<{
  head: string[];
  rows: string[][];
  rowAt?: (string | undefined)[];
  focus?: Record<string, number[]>;
  accent?: Accent;
  fontSize?: number;
}> = ({ head, rows, rowAt = [], focus = {}, accent = "blue", fontSize = size.body - 4 }) => {
  const focusBeat = useLatestBeat(Object.keys(focus));
  const lit = focusBeat ? focus[focusBeat] : [];
  const grid: React.CSSProperties = { display: "grid", gridTemplateColumns: "subgrid", gridColumn: "1 / -1", alignItems: "center" };
  return (
    <div
      style={{
        display: "grid",
        gridTemplateColumns: `repeat(${head.length}, auto)`,
        border: `2px solid ${color.border}`,
        borderRadius: 20,
        overflow: "hidden",
        fontSize,
        lineHeight: 1.3,
      }}
    >
      <div style={{ ...grid, background: color.surface2, fontWeight: 700, color: color.text2 }}>
        {head.map((h, i) => <div key={i} style={{ padding: "18px 30px" }}><Rich>{h}</Rich></div>)}
      </div>
      {rows.map((row, r) => {
        const cells = row.map((cell, i) => <div key={i} style={{ padding: "18px 30px" }}><Rich>{cell}</Rich></div>);
        const style = { ...grid, borderTop: `2px solid ${color.border}`, background: lit.includes(r) ? accents[accent].soft : color.bg };
        const at = rowAt[r];
        return at ? <Reveal key={r} at={at} style={style}>{cells}</Reveal> : <div key={r} style={style}>{cells}</div>;
      })}
    </div>
  );
};

export const Figure: React.FC<{ lecture: string; file: string; maxHeight?: number }> = ({ lecture, file, maxHeight = 680 }) => (
  <Img
    src={staticFile(`lectures/${lecture}/${file}`)}
    style={{ maxWidth: "100%", maxHeight, objectFit: "contain", alignSelf: "center" }}
  />
);

/**
 * Active recall: question on beat `ask` (give that beat a "hold" of 3 to 5 seconds
 * in the script), a countdown while the voice is silent, the answer on beat `answer`.
 */
export const Recall: React.FC<{ ask: string; answer: string; question: string; reply: string; accent?: Accent }> = ({
  ask,
  answer,
  question,
  reply,
  accent = "blue",
}) => {
  const frame = useCurrentFrame();
  const { fps } = useVideoConfig();
  const q = useBeat(ask);
  const left = interpolate(frame, [q.speechEnd, q.end], [1, 0], { extrapolateLeft: "clamp", extrapolateRight: "clamp" });
  const thinking = frame >= q.speechEnd && frame < q.end;
  return (
    <div style={{ display: "flex", flexDirection: "column", gap: space.l }}>
      <Reveal at={ask} style={{ fontSize: size.title, fontWeight: 500, lineHeight: 1.25 }}><Rich>{question}</Rich></Reveal>
      <div style={{ height: 60, display: "flex", alignItems: "center", gap: space.m, opacity: thinking ? 1 : 0 }}>
        <div style={{ flex: 1, height: 12, borderRadius: 6, background: color.surface2 }}>
          <div style={{ width: `${left * 100}%`, height: 12, borderRadius: 6, background: accents[accent].brand }} />
        </div>
        <span style={{ fontFamily: font.mono, fontSize: size.body, color: color.muted, width: 60, textAlign: "right" }}>
          {Math.max(1, Math.ceil((q.end - frame) / fps))}
        </span>
      </div>
      <Callout at={answer} label="Answer" accent={accent}>{reply}</Callout>
    </div>
  );
};
