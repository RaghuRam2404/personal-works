import { Highlight, Prism, type PrismTheme } from "prism-react-renderer";
import { useLatestBeat } from "./beats";
import { accents, color, font, size, type Accent } from "./theme";

const theme: PrismTheme = {
  plain: { color: color.text, backgroundColor: "transparent" },
  styles: [
    { types: ["keyword", "boolean"], style: { color: "#1967d2" } },
    { types: ["string", "triple-quoted-string"], style: { color: "#188038" } },
    { types: ["number"], style: { color: "#c5221f" } },
    { types: ["comment"], style: { color: "#5f6368" } },
    { types: ["function"], style: { color: "#9334e6" } },
    { types: ["class-name", "decorator"], style: { color: "#b06000" } },
  ],
};

/**
 * `focus` maps a beat id to the 1-based lines the voice is on: {seed: [2], loop: [13, 14]}.
 * While a focus beat is the latest one, the other lines fade back.
 */
export const CodeBlock: React.FC<{
  code: string;
  lang?: string;
  focus?: Record<string, number[]>;
  accent?: Accent;
  fontSize?: number;
}> = ({ code, lang = "python", focus = {}, accent = "blue", fontSize = size.code }) => {
  const beat = useLatestBeat(Object.keys(focus));
  const lines = beat ? focus[beat] : [];
  return (
    <Highlight prism={Prism} theme={theme} code={code} language={lang}>
      {({ tokens, getTokenProps }) => (
        <pre
          style={{
            margin: 0,
            padding: "28px 0",
            fontFamily: font.mono,
            fontSize,
            lineHeight: 1.5,
            background: color.surface,
            border: `2px solid ${color.border}`,
            borderRadius: 20,
          }}
        >
          {tokens.map((line, i) => {
            const on = lines.includes(i + 1);
            return (
              <div
                key={i}
                style={{
                  padding: "0 32px 0 26px",
                  minHeight: "1.5em",
                  borderLeft: `6px solid ${on ? accents[accent].brand : "transparent"}`,
                  background: on ? accents[accent].soft : "transparent",
                  opacity: lines.length > 0 && !on ? 0.38 : 1,
                }}
              >
                {line.map((token, j) => (
                  <span key={j} {...getTokenProps({ token })} />
                ))}
              </div>
            );
          })}
        </pre>
      )}
    </Highlight>
  );
};
