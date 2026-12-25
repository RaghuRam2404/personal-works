import { interpolate, useCurrentFrame } from "remotion";
import { useLatestBeat, useScene } from "./beats";
import { accents, color, font, size, type Accent } from "./theme";

const appear = (frame: number, from: number) =>
  interpolate(frame, [from, from + 18], [0, 1], { extrapolateLeft: "clamp", extrapolateRight: "clamp" });

const useStart = () => {
  const scene = useScene();
  return (at?: string) => {
    if (!at) return 0;
    const beat = scene.beats.find((b) => b.id === at);
    if (!beat) throw new Error(`Scene "${scene.id}" has no beat "${at}"`);
    return beat.from;
  };
};

export type GraphNode = { id: string; x: number; y: number; label: string; note?: string; at?: string; accent?: Accent };
export type GraphEdge = { from: string; to: string; label?: string; at?: string; accent?: Accent };

/**
 * Boxes and arrows drawn beat by beat. Coordinates are box centres in a
 * width x height canvas. A later edge from b back to a (with a color) shows
 * a gradient flowing the other way.
 */
export const Graph: React.FC<{
  nodes: GraphNode[];
  edges: GraphEdge[];
  focus?: Record<string, string[]>;
  width?: number;
  height?: number;
  boxWidth?: number;
}> = ({ nodes, edges, focus = {}, width = 1700, height = 640, boxWidth = 210 }) => {
  const frame = useCurrentFrame();
  const start = useStart();
  const beat = useLatestBeat(Object.keys(focus));
  const lit = beat ? focus[beat] : null;
  const w = boxWidth;
  const h = 110;
  const node = (id: string) => {
    const found = nodes.find((n) => n.id === id);
    if (!found) throw new Error(`Graph edge refers to unknown node "${id}"`);
    return found;
  };
  // Distance from a box centre to its border along a direction.
  const inset = (dx: number, dy: number) =>
    Math.min(dx ? (w / 2 + 10) / Math.abs(dx) : Infinity, dy ? (h / 2 + 10) / Math.abs(dy) : Infinity);
  return (
    <svg width={width} height={height} viewBox={`0 0 ${width} ${height}`} style={{ alignSelf: "center", flexShrink: 0 }}>
      {edges.map((e, i) => {
        const [a, b] = [node(e.from), node(e.to)];
        const len = Math.hypot(b.x - a.x, b.y - a.y);
        const [dx, dy] = [(b.x - a.x) / len, (b.y - a.y) / len];
        const gap = inset(dx, dy);
        // Shift sideways when the opposite edge exists, so the two do not overlap.
        const side = edges.some((o) => o.from === e.to && o.to === e.from) ? 16 : 0;
        const [ox, oy] = [-dy * side, dx * side];
        const p = appear(frame, start(e.at));
        const [x1, y1] = [a.x + dx * gap + ox, a.y + dy * gap + oy];
        const span = (len - 2 * gap) * p;
        const [x2, y2] = [x1 + dx * span, y1 + dy * span];
        const stroke = e.accent ? accents[e.accent].brand : color.muted;
        const angle = (Math.atan2(dy, dx) * 180) / Math.PI;
        return (
          <g key={i} opacity={p > 0 ? 1 : 0}>
            <line x1={x1} y1={y1} x2={x2 - dx * 12} y2={y2 - dy * 12} stroke={stroke} strokeWidth={5} />
            <path d="M0 0 L-22 -11 L-22 11 Z" fill={stroke} transform={`translate(${x2} ${y2}) rotate(${angle})`} />
            {e.label ? (
              <text
                x={(a.x + b.x) / 2 - dy * (side + 34)}
                y={(a.y + b.y) / 2 + dx * (side + 34)}
                textAnchor="middle"
                dominantBaseline="middle"
                opacity={p}
                fontFamily={font.mono}
                fontSize={size.label}
                fill={e.accent ? accents[e.accent].ink : color.text2}
                stroke={color.bg}
                strokeWidth={10}
                paintOrder="stroke"
              >
                {e.label}
              </text>
            ) : null}
          </g>
        );
      })}
      {nodes.map((n) => {
        const on = lit?.includes(n.id);
        const tint = accents[n.accent ?? "blue"];
        return (
          <g key={n.id} opacity={appear(frame, start(n.at)) * (lit && !on ? 0.45 : 1)}>
            <rect x={n.x - w / 2} y={n.y - h / 2} width={w} height={h} rx={22} fill={color.bg} />
            <rect x={n.x - w / 2} y={n.y - h / 2} width={w} height={h} rx={22}
              fill={on || n.accent ? tint.soft : color.surface} stroke={on || n.accent ? tint.brand : color.border} strokeWidth={4} />
            <text x={n.x} y={n.y + (n.note ? -18 : 2)} textAnchor="middle" dominantBaseline="middle"
              fontFamily={font.mono} fontWeight={700} fontSize={size.code} fill={color.text}>{n.label}</text>
            {n.note ? (
              <text x={n.x} y={n.y + 26} textAnchor="middle" dominantBaseline="middle"
                fontFamily={font.mono} fontSize={size.label} fill={color.muted}>{n.note}</text>
            ) : null}
          </g>
        );
      })}
    </svg>
  );
};

/**
 * A tensor as a grid of cells. `focus` lights whole rows ("r1"), columns ("c0")
 * or cells ("1,0") per beat.
 */
export const TensorGrid: React.FC<{
  values: (string | number)[][];
  name?: string;
  shape?: string;
  focus?: Record<string, string[]>;
  accent?: Accent;
  cell?: number;
}> = ({ values, name, shape, focus = {}, accent = "blue", cell = 110 }) => {
  const beat = useLatestBeat(Object.keys(focus));
  const lit = beat ? focus[beat] : [];
  return (
    <div style={{ display: "inline-flex", flexDirection: "column", alignItems: "center", gap: 14 }}>
      {name || shape ? (
        <div style={{ fontFamily: font.mono, fontSize: size.label }}>
          <strong>{name}</strong> <span style={{ color: color.muted }}>{shape}</span>
        </div>
      ) : null}
      <div style={{ display: "grid", gridTemplateColumns: `repeat(${values[0].length}, ${cell}px)`, gap: 8 }}>
        {values.flatMap((row, r) =>
          row.map((v, c) => {
            const on = [`r${r}`, `c${c}`, `${r},${c}`].some((k) => lit.includes(k));
            return (
              <div
                key={`${r},${c}`}
                style={{
                  height: cell * 0.7,
                  display: "flex",
                  alignItems: "center",
                  justifyContent: "center",
                  fontFamily: font.mono,
                  fontSize: size.label,
                  borderRadius: 12,
                  background: on ? accents[accent].soft : color.surface,
                  border: `3px solid ${on ? accents[accent].brand : color.border}`,
                }}
              >
                {v}
              </div>
            );
          }),
        )}
      </div>
    </div>
  );
};
