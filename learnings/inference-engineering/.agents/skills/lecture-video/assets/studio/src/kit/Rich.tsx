import { color, font } from "./theme";
import { Tex } from "./Tex";

/** Inline markdown: `code`, **bold**, $tex$. */
export const Rich: React.FC<{ children: string }> = ({ children }) => (
  <>
    {children.split(/(`[^`]+`|\*\*[^*]+\*\*|\$[^$]+\$)/g).map((piece, i) => {
      if (/^`.+`$/.test(piece)) {
        return (
          <code
            key={i}
            style={{
              fontFamily: font.mono,
              fontSize: "0.88em",
              background: color.surface2,
              borderRadius: 8,
              padding: "0.05em 0.25em",
            }}
          >
            {piece.slice(1, -1)}
          </code>
        );
      }
      if (/^\*\*.+\*\*$/.test(piece)) return <strong key={i}>{piece.slice(2, -2)}</strong>;
      if (/^\$.+\$$/.test(piece)) return <Tex key={i} inline>{piece.slice(1, -1)}</Tex>;
      return <span key={i}>{piece}</span>;
    })}
  </>
);
