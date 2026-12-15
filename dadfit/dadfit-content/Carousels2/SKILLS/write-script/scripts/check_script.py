#!/usr/bin/env python3
"""Check a DadFit carousel script (Scripts/*.md) written by the write-script skill.

Usage: python3 check_script.py Scripts/<file>.md [--final]

Flags: AI-looking symbols and emoji anywhere in the file, slides over 60 words, a cover that isn't
3-7 words with exactly one [box], unknown layouts, unhedged health claims, a missing CTA, and open
[RAGHU: ...] spots (a warning in draft mode, an error with --final). Exit code 1 if any error.
"""
import re
import sys
from pathlib import Path

# Same set as create-carousel's validate.py (Raghu's rule: plain keyboard characters only).
AI_SYMBOLS = re.compile("[§¶·•…—–→←↑↓↔⇒⟶➜➝≈×✓✔✕✗✦★☆※]")
SYMBOL_FIX = {"–": "hyphen (3-4) or 'to'", "—": "comma, colon or full stop", "…": "'...'",
              "→": "'to' or 'then'", "·": "comma or 'at'", "•": "'-' at line start", "≈": "'about'",
              "×": "'x' or 'times'"}
EMOJI = re.compile("[\U0001F300-\U0001FAFF☀-➿]")
HEALTH = re.compile(r"\bcures?\b|\bguarantee|\breverse[sd]? (diabetes|bp|disease)|"
                    r"lose \d+ ?kg in \d+ (days|weeks)|\bdetox\b", re.I)
RAGHU = re.compile(r"\[RAGHU:[^\]]*\]")
LAYOUTS = {"cover", "rehook", "body", "breath", "contrast", "stat", "recap", "bridge", "cta"}
# Published fields that count toward the 60-word slide limit.
COUNTED = {"kicker", "headline", "body", "closer", "text", "sub", "left", "right", "items",
           "qualifier", "action", "keyword", "payoff", "number", "unit"}
SLIDE_HEAD = re.compile(r"^###\s+(\d{2})\s*\|\s*([a-z]+)\s*(?:\|.*)?$", re.I)
FIELD = re.compile(r"^([A-Za-z ]+):\s*(.*)$")


def plain(s: str) -> str:
    return re.sub(r"\*\*|\*|~~|\[|\]", "", s)


def nwords(s: str) -> int:
    return len([w for w in re.split(r"[\s/]+", plain(s)) if w])


def parse_slides(text: str):
    slides, cur = [], None
    in_slides = False
    for line in text.splitlines():
        if line.startswith("## "):
            in_slides = line.strip().lower() == "## slides"
            cur = None
            continue
        if not in_slides:
            continue
        m = SLIDE_HEAD.match(line.strip())
        if m:
            cur = {"id": m.group(1), "layout": m.group(2).lower(), "fields": []}
            slides.append(cur)
            continue
        if cur is not None:
            f = FIELD.match(line.strip())
            if f:
                cur["fields"].append((f.group(1).strip().lower(), f.group(2).strip()))
    return slides


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    final = "--final" in sys.argv
    if not args:
        print(__doc__)
        sys.exit(2)
    path = Path(args[0])
    text = path.read_text(encoding="utf-8")
    errors, warns = [], []

    for i, line in enumerate(text.splitlines(), 1):
        found = sorted(set(AI_SYMBOLS.findall(line)))
        if found:
            tips = "; ".join(f"{c} -> {SYMBOL_FIX[c]}" for c in found if c in SYMBOL_FIX)
            errors.append(f"line {i}: AI-looking symbols {' '.join(found)}" + (f" ({tips})" if tips else ""))
        if EMOJI.search(line):
            errors.append(f"line {i}: emoji")

    spots = RAGHU.findall(text)
    if spots:
        msg = f"{len(spots)} open [RAGHU] spot(s): " + " | ".join(s[1:-1] for s in spots)
        (errors if final else warns).append(msg)

    if not re.search(r"^Status:\s*(draft|ready)", text, re.M):
        warns.append("no 'Status: draft' or 'Status: ready' line")

    slides = parse_slides(text)
    if not slides:
        errors.append("no slides found: expected '## Slides' then headings like '### 01 | cover | ...'")
    ids = [s["id"] for s in slides]
    if ids != [f"{n:02d}" for n in range(1, len(ids) + 1)]:
        warns.append(f"slide numbers aren't 01, 02, 03... in order: {', '.join(ids)}")

    for s in slides:
        sid, lay, fields = s["id"], s["layout"], s["fields"]
        if lay not in LAYOUTS:
            errors.append(f"slide {sid}: unknown layout '{lay}' (use {', '.join(sorted(LAYOUTS))})")
        pub = " ".join(v for k, v in fields if k in COUNTED or k in ("lines", "promise", "setup"))
        pub_no_spots = RAGHU.sub("", pub)
        if HEALTH.search(pub_no_spots):
            warns.append(f"slide {sid}: possible unhedged health claim (hedge, cite or frame as own experience)")
        if lay == "cover":
            lines = " ".join(v for k, v in fields if k == "lines")
            if not lines:
                errors.append(f"slide {sid}: cover has no 'Lines:'")
            else:
                n = nwords(RAGHU.sub("", lines))
                if not 3 <= n <= 7:
                    errors.append(f"slide {sid}: cover is {n} words (3-7)")
                boxes = re.findall(r"\[(?!RAGHU:)[^\]]+\]", lines)
                if len(boxes) != 1:
                    errors.append(f"slide {sid}: cover needs exactly one [box], found {len(boxes)}")
        else:
            n = sum(nwords(RAGHU.sub("", v)) for k, v in fields if k in COUNTED)
            if n > 60:
                errors.append(f"slide {sid}: {n} words (max 60)")
            if lay == "body" and not any(k == "closer" for k, _ in fields):
                warns.append(f"slide {sid}: body slide has no bold 'Closer:'")
        if lay == "rehook":
            closer = next((v for k, v in fields if k == "closer"), "")
            c = plain(closer).strip()
            if c and not (c.endswith(":") or c.endswith("...") or re.search(r"here are the", c, re.I)):
                warns.append(f"slide {sid}: re-hook closer should end on 'Here are the N...', a colon or '...'")

    if slides:
        if slides[0]["layout"] != "cover":
            errors.append("slide 01 isn't a cover")
        if slides[-1]["layout"] != "cta":
            errors.append("last slide isn't a cta")
        if len(slides) > 1 and slides[1]["layout"] != "rehook":
            warns.append("slide 02 isn't a rehook")
        cta = slides[-1]["fields"]
        kw = next((v for k, v in cta if k == "keyword"), "").strip().strip('"').upper()
        if kw and kw not in {"ASSESS", "PLAN", "DIET", "CALL"}:
            warns.append(f"CTA keyword '{kw}' isn't one of dadfit.md section 5's (ASSESS, PLAN, DIET, CALL once live)")
        if kw == "CALL":
            warns.append("CTA uses CALL: check dadfit.md section 5 marks it live")
        if not any(s["layout"] == "bridge" for s in slides):
            warns.append("no bridge slide: where does the answer depend on the person?")

    for e in errors:
        print(f"ERROR  {e}")
    for w in warns:
        print(f"warn   {w}")
    print(f"{path.name}: {len(slides)} slides, {len(errors)} error(s), {len(warns)} warning(s)")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
