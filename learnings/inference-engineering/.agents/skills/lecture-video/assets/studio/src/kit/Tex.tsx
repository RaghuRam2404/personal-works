import katex from "katex";
import "katex/dist/katex.min.css";
import { cancelRender, continueRender, delayRender } from "remotion";
import { size } from "./theme";

// Hold the render until the math fonts are in, or early frames use a fallback.
const handle = delayRender("Loading KaTeX fonts");
Promise.all(
  ["1em KaTeX_Main", "bold 1em KaTeX_Main", "italic 1em KaTeX_Math", "1em KaTeX_AMS",
   "1em KaTeX_Size1", "1em KaTeX_Size2", "1em KaTeX_Size3", "1em KaTeX_Size4"].map((f) => document.fonts.load(f)),
)
  .then(() => continueRender(handle))
  .catch((err) => cancelRender(err));

/** Write TeX with String.raw`...` so backslashes survive. */
export const Tex: React.FC<{ children: string; inline?: boolean; fontSize?: number }> = ({
  children,
  inline = false,
  fontSize = size.lead,
}) => {
  const html = katex.renderToString(children, { displayMode: !inline, throwOnError: true });
  return (
    <span
      style={inline ? undefined : { fontSize, display: "block" }}
      dangerouslySetInnerHTML={{ __html: html }}
    />
  );
};
