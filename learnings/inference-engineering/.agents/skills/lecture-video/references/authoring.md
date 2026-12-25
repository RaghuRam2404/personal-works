# Writing a Part: script, scenes, checks

Paths are relative to `Notes/lecture videos/studio/`. Work in this order: script, voice, scenes, check, look.

## The script: `src/lectures/LectureN/script/partNN.json`

```json
{
  "title": "Reverse-mode autodiff: `backward()`",
  "scenes": [
    {
      "id": "seed",
      "title": "Why does `backward()` start at 1?",
      "beats": [
        { "id": "ask", "say": "Every gradient is a product of local derivatives. So what must the very first number in that product be?" },
        { "id": "seed", "say": "One. The derivative of the output with respect to itself is one, and that is all line two says." }
      ]
    },
    {
      "id": "recall",
      "title": "Your turn",
      "beats": [
        { "id": "q", "say": "For y equals x plus x, what does the gradient of x come out as with plain assignment?", "hold": 4 },
        { "id": "a", "say": "One, which is wrong. The second edge overwrites the first. Accumulating gives two." }
      ]
    }
  ]
}
```

- A **scene** is one idea on one layout, about 15 to 45 seconds.
- A **beat** is one to three sentences during which one thing changes on screen. If nothing changes, merge it into its neighbour. If two things change, split it.
- `hold` adds silent seconds after a beat, for thinking or for watching an animation finish.
- `"full": true` on a scene removes the header, for intro cards and big moments.
- `title`s take `` `code` ``, `**bold**` and `$tex$`. `say` is plain words: no symbols, and 420 characters at most (the voice tool rejects both).

### Shape of a Part

1. **Open with the question** the Part answers, or the failure that made it necessary. Not "In this part we will".
2. **Build the answer from what the viewer already has**: the smallest concrete case first, with the lecture's real numbers, then the general rule.
3. **Show the code or formula as the thing just explained**, lighting up lines as the voice reaches them.
4. **Break it on purpose** where the source describes a failure (what happens with `=` instead of `+=`). It is the most memorable part of a refresher.
5. **End with one recall question**, a `hold` of 3 to 5, then the answer. Take it from the refresher questions in the source, choosing the one that tests the reason rather than a fact.

### Writing for the ear

- Talk to one person, in short sentences, with contractions.
- Say what a symbol means: `1 - tanh²` is "one minus tan h squared", `[8, 3]` is "eight by three", `W.grad` is "the gradient of W". Read out numbers only when the number is the point; round in speech ("about two point four five") and show the exact value on screen.
- Don't read code or tables aloud. Say why the line is there.
- Point at the screen: "the second row", "the red arrow".
- Every number and claim comes from `source/partNN.md`. Don't add facts, examples or caveats that aren't in it. If the source seems wrong, report it rather than quietly correcting it.
- Cut freely. Drop asides and repeated examples, and keep reasons, failures and results.

## Voice

```bash
npm run voice -- Lecture3 4        # or 4,5,intro ; no list means every scripted part
```

It speaks each beat, writes `timing/partNN.json` and prints the length. Run it after every script change: the scenes read their timing from it.

## The scenes: `src/lectures/LectureN/partNN.tsx`

Export `scenes`, one component per scene id. No frame numbers: ask for a beat by id.

```tsx
import { CodeBlock, Points, Recall } from "../../kit";
import content from "./content.json";

const Seed: React.FC = () => (
  <div style={{ display: "flex", gap: 48, alignItems: "center" }}>
    <CodeBlock code={content.blocks["p4-code1"].code} focus={{ seed: [2] }} accent="green" fontSize={30} />
    <div style={{ flex: 1 }}>
      <Points accent="green" items={[{ at: "ask", text: "A product needs a **first factor**" }]} />
    </div>
  </div>
);

export const scenes = { seed: Seed, recall: Ask };
```

**Take code, tables and formulas from `content.json`** by the block id shown in `source/` (`[p4-code1]`). Don't retype them. For an excerpt, slice lines: `.code.split("\n").slice(4, 9).join("\n")`.

### Kit

| Component | Use |
|---|---|
| `useBeat(id)` | `{ enter, progress, active, started, from, speechEnd, end }`. `enter` eases 0 to 1 as the beat starts; `progress` runs across the beat. The base of every custom animation. |
| `useLatestBeat(ids)` | the most recent of these beats, for switching states |
| `<Reveal at>` | fades its children in on a beat, with their space reserved from the start |
| `<CodeBlock code lang focus accent fontSize>` | `focus={{ beatId: [1, 2] }}` lights lines (1-based) |
| `<Graph nodes edges focus>` | boxes and arrows with `at` beats. An edge drawn back the other way, with an `accent`, is a gradient. |
| `<TensorGrid values name shape focus>` | `focus={{ beatId: ["r1", "c0", "1,0"] }}` lights rows, columns, cells |
| `<DataTable head rows rowAt focus>` | `rowAt` reveals rows on beats, `focus` lights rows (0-based) |
| `<Tex>` | `` <Tex>{String.raw`\frac{a}{b}`}</Tex> `` |
| `<Points>`, `<Callout at label>` | short text on beats |
| `<Recall ask answer question reply>` | question, countdown during `hold`, answer |
| `<Figure lecture file>` | an image from the lecture |
| `accents`, `color`, `size`, `space`, `font` | the only sizes and colours to use |

A Part's colour follows its number, as on the page: 1 blue, 2 red, 3 yellow, 4 green, repeat.

### Make it move

The kit covers the ordinary scenes. **Each Part's central idea deserves its own animation**, written with `useBeat` and SVG or plain divs: a window sliding along a name, probability mass draining as smoothing rises, a row lifting out of an embedding table, a loss curve drawing itself. Before writing a scene, ask what the viewer should *see happen*. If the answer is "text appears", look for a better scene. At most a third of a Part's scenes may be mainly bullet points.

- Animate only from `useCurrentFrame()` or `useBeat()`. CSS transitions, CSS animations, timers and `Math.random()` don't render correctly.
- Don't call the beat hooks inside a nested `<Sequence>`; it shifts the clock.
- Lay out with flex and grid inside the 1700 px wide body, which the frame centres vertically. Absolute positioning is for layers within one drawing.
- Show one focal point at a time. Code: 14 lines at most at size 30 or more; otherwise use an excerpt, or a scene per half.
- Plotted data must be the lecture's real numbers. Label a schematic curve as a sketch.

## Check

```bash
npm run check -- Lecture3 4
```

It takes a still at the end of every beat and fails on content outside the safe area, content wider than its box, and text under 25 px. It also prints where the contact sheets are (`.cache/check/Lecture3/part04/sheet-1.png`, ...), with numbered beat names.

**Open every sheet and look at it.** The tool cannot see a label sitting on an arrow, the wrong line lit, an unbalanced frame, or a picture that disagrees with the voice. For each still, read that beat's `say` and ask whether the frame shows it. For a still that looks doubtful, open the full-size PNG beside the sheet. Fix, check again, and repeat until nothing is wrong.
