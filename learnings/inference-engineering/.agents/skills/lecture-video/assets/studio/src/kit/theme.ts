import { loadFont as loadMono } from "@remotion/google-fonts/RobotoMono";
import { loadFont as loadSans } from "@remotion/google-fonts/Roboto";

const sans = loadSans("normal", { weights: ["400", "500", "700"], subsets: ["latin", "greek", "math"] });
const mono = loadMono("normal", { weights: ["400", "500", "700"], subsets: ["latin", "greek"] });

export const font = { sans: `${sans.fontFamily}, sans-serif`, mono: `${mono.fontFamily}, Menlo, monospace` };

// Same Google palette as "Notes/lectures html/lecture.css".
export const color = {
  bg: "#ffffff",
  surface: "#f8f9fa",
  surface2: "#f1f3f4",
  border: "#dadce0",
  text: "#202124",
  text2: "#3c4043",
  muted: "#5f6368",
};

export const accents = {
  blue: { ink: "#1a73e8", brand: "#4285f4", soft: "#e8f0fe" },
  red: { ink: "#d93025", brand: "#ea4335", soft: "#fce8e6" },
  yellow: { ink: "#b06000", brand: "#fbbc04", soft: "#fef7e0" },
  green: { ink: "#188038", brand: "#34a853", soft: "#e6f4ea" },
};
export type Accent = keyof typeof accents;

// For a 1920x1080 frame. Nothing meant to be read goes below `label`.
export const size = { hero: 104, title: 60, lead: 50, body: 42, code: 34, label: 30 };
export const space = { xs: 8, s: 16, m: 24, l: 40, xl: 64, safeX: 110, safeY: 70 };
