"""Check a carousel's script.json against the brand kit's rules (§4.3, §6, §9, §10, §11).

  python validate.py N001          # human-readable
  python validate.py N001 --json   # list of warnings (used by the preview page)

Exit code 0 always: these are warnings for judgement, not hard failures. Layout problems that need
real measurements (text overflowing, headline past y≈760) are reported by the renderer instead.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import carousel_dir, load_config, read_json  # noqa: E402

TYPES = {"MYTH", "MISTAKES", "HOW-TO", "RULES", "LIST", "SCIENCE", "STORY", "SWAP", "PLAN", "TRUTH", "ESSAY", "ALERT"}
LAYOUTS = {"cover", "rehook", "body", "breath", "contrast", "stat", "recap", "bridge", "cta", "beforeafter"}
KEYWORDS = {"ASSESS", "PLAN", "DIET", "CALL"}  # START retired (DadFit Foundations dropped); live status: dadfit.md section 5
EMOJI = re.compile("[\U0001F300-\U0001FAFF\U00002600-\U000026FF\U00002700-\U000027BF]")
# Symbols that read as machine-written in DadFit copy (Raghu's rule). Plain keyboard characters only:
# hyphen for ranges (3-4), comma/full stop/colon instead of dashes, "..." not "…", "to"/"then" not arrows.
AI_SYMBOLS = re.compile("[§¶·•…—–→←↑↓↔⇒⟶➜➝≈×✓✔✦★☆※]")
SYMBOL_FIX = {"–": "hyphen (3-4) or 'to'", "—": "comma, colon or full stop", "…": "'...' or a full stop",
              "→": "'to' or 'then'", "·": "comma or 'at'", "•": "'-' at the start of the line", "≈": "'about'",
              "×": "'x' or 'times'"}


def symbol_warnings(where: str, text: str) -> list[str]:
    found = sorted(set(AI_SYMBOLS.findall(text or "")))
    if not found:
        return []
    tips = "; ".join(f"{c} -> {SYMBOL_FIX[c]}" for c in found if c in SYMBOL_FIX)
    return [f"{where}: AI-looking symbols {' '.join(found)} (use plain characters{': ' + tips if tips else ''})"]


HEALTH = re.compile(r"\bcures?\b|\bguarantee|\breverse[sd]? (diabetes|bp|disease)|lose \d+ ?kg in \d+ (days|weeks)|\bdetox\b", re.I)
TEXT_FIELDS = ("setup", "lines", "promise", "kicker", "headline", "body", "closer", "text", "sub", "line",
               "number", "unit", "items", "qualifier", "action", "keyword")


def plain(s) -> str:
    return re.sub(r"\*\*|\*|~~|\[|\]", "", str(s))


def words(s) -> int:
    return len(re.findall(r"[\w₹%’'-]+", plain(s)))


def gather(slide: dict) -> list[str]:
    out = []
    for f in TEXT_FIELDS:
        v = slide.get(f)
        if v is None:
            continue
        out += [str(x) for x in (v if isinstance(v, list) else [v])]
    for side in ("bad", "good"):
        if isinstance(slide.get(side), dict):
            out += [str(x) for x in slide[side].get("items", [])]
    for side in ("before", "after"):
        if isinstance(slide.get(side), dict) and slide[side].get("label"):
            out.append(str(slide[side]["label"]))
    for p in slide.get("pairs", []) or []:
        out += [str(p.get("bad", "")), str(p.get("good", ""))]
    t = slide.get("table") or {}
    for r in t.get("rows", []) or []:
        out += [str(c) for c in r]
    return out


def check(script: dict) -> list[str]:
    w: list[str] = []
    if not script:
        return ["script.json missing or empty"]
    if script.get("type") not in TYPES:
        w.append(f"type '{script.get('type')}' is not one of the §7 labels")
    slides = script.get("slides") or []
    if len(slides) < 3:
        return w + ["fewer than 3 slides"]
    ids = [s.get("id") for s in slides]
    if len(set(ids)) != len(ids):
        w.append("slide ids are not unique")
    if ids != [f"{i + 1:02d}" for i in range(len(ids))]:
        w.append("slide ids should run 01, 02, 03… in order")
    for s in slides:
        if s.get("layout") not in LAYOUTS:
            w.append(f"slide {s.get('id')}: unknown layout '{s.get('layout')}'")

    cover = slides[0]
    if cover.get("layout") != "cover":
        w.append("slide 01 must be the cover")
    else:
        lines = cover.get("lines") or []
        n = sum(words(l) for l in lines)
        if not 3 <= n <= 7:
            w.append(f"cover hook is {n} words (rule: 3–7)")
        if len(lines) > 4:
            w.append(f"cover has {len(lines)} headline lines (max 4)")
        boxes = sum(len(re.findall(r"\[.+?\]", l)) for l in lines)
        if boxes != 1:
            w.append(f"cover has {boxes} green boxes (exactly 1)")
        for l in lines:
            if re.search(r"\[.+?\]", l) and not re.fullmatch(r"\s*\[[^\]]+\]\s*", l):
                w.append(f"cover: the boxed phrase should sit on its own line (§4.1): '{l}'")
        if not (cover.get("image") or {}).get("prompt"):
            w.append("cover has no image prompt")
        if cover.get("promise") and len(lines) >= 4:
            w.append("cover: 4 headline lines + promise line will not fit above y≈760 — move the promise to slide 2")

    if len(slides) > 1:
        s2 = slides[1]
        if s2.get("layout") != "rehook":
            w.append("slide 02 should be the re-hook (layout 'rehook')")
        body = s2.get("body")
        last_body = body[-1] if isinstance(body, list) and body else body
        tail = plain(s2.get("closer") or last_body or s2.get("headline") or "").strip()
        if not (tail.endswith(("…", "...", ":")) or re.search(r"\bhere (are|is|'s)\b", tail, re.I)):
            w.append(f"slide 02 should end on 'Here are the N…', a colon or an ellipsis (ends: '{tail[-40:]}')")

    if slides[-1].get("layout") != "cta":
        w.append("last slide should be the CTA")
    if not any(s.get("layout") == "recap" for s in slides) and script.get("type") not in {"LIST", "ESSAY", "ALERT", "SWAP"}:
        w.append("no recap (save) slide")

    prev = None
    for s in slides:
        sid, lay = s.get("id"), s.get("layout")
        texts = gather(s)
        allt = " ".join(texts)
        n = sum(words(t) for t in texts)
        if lay not in ("cover",) and n > 60:
            w.append(f"slide {sid}: {n} words (max 60)")
        if lay in ("body", "contrast", "stat", "recap", "rehook") and not s.get("closer"):
            w.append(f"slide {sid}: no bold closer line")
        w += symbol_warnings(f"slide {sid}", allt + " " + str(s.get("alt") or "") + " " + str((s.get("image") or {}).get("alt") or "")
                             + " " + str((s.get("x") or {}) and json.dumps(s.get("x"), ensure_ascii=False)))
        if EMOJI.search(allt):
            w.append(f"slide {sid}: contains emoji")
        if HEALTH.search(allt):
            w.append(f"slide {sid}: possible unhedged health claim — hedge, cite or frame as own experience")
        if lay != "cover":
            head = str(s.get("headline") or s.get("text") or "")
            green_type = len(re.findall(r"\[.+?\]", allt)) + (1 if re.search(r"(?<!\*)\*[^*]+\*(?!\*)", head) else 0)
            if lay == "cta":
                green_type = 1  # the keyword box
            if lay == "beforeafter":
                green_type += 1  # the "after" label sits in the green box
            if green_type > 1:
                w.append(f"slide {sid}: {green_type} green moments in the type (max 1: a box OR a Green Ink payoff)")
        img = s.get("image") or {}
        if img.get("prompt"):
            p = img["prompt"]
            if "green" not in p.lower():
                w.append(f"slide {sid}: image prompt names no green object")
            if re.search(r"\b(text|label|sign|caption|words?)\b(?! *-?free)", p, re.I) and "no text" not in p.lower():
                w.append(f"slide {sid}: image prompt mentions text/labels — generated images must carry no text")
        cur = (s.get("bg") or ("deep" if lay in ("rehook", "breath") else "paper"), bool(img.get("prompt")), (img.get("position") or "bottom"))
        if prev and cur == prev and lay not in ("cta",):
            w.append(f"slide {sid}: nothing alternates from the previous slide (same background, same image/text pattern)")
        prev = cur

    budget = load_config().get("inner_images", {"min": 2, "max": 4})
    inner = [s.get("id") for s in slides[1:] if (s.get("image") or {}).get("prompt") or s.get("layout") == "beforeafter"]
    if not budget["min"] <= len(inner) <= budget["max"]:
        w.append(f"{len(inner)} inner images ({', '.join(inner) or 'none'}): the budget is {budget['min']}–{budget['max']} "
                 f"besides the cover")

    cta = slides[-1]
    if cta.get("layout") == "cta":
        kw = (cta.get("keyword") or "").upper()
        if kw and kw not in KEYWORDS:
            w.append(f"CTA keyword '{kw}' is not one of the confirmed ladder words {sorted(KEYWORDS)}")
        if not cta.get("x"):
            w.append("CTA has no 'x' override (X needs Reply/Repost/Bookmark wording, §10.3)")

    cut = script.get("x_cut") or []
    if len(cut) != 4 or any(c not in ids for c in cut):
        w.append(f"x_cut must list 4 existing slide ids (got {cut})")
    elif cut[0] != ids[0] or cut[-1] != ids[-1]:
        w.append("x_cut should start with the cover and end with the CTA")
    tw = script.get("tweet")
    for i, t in enumerate(tw if isinstance(tw, list) else [tw] if tw else []):
        if len(t) > 280:
            w.append(f"tweet {i + 1} is {len(t)} characters (max 280)")
    if not tw:
        w.append("no tweet text")
    w += symbol_warnings("caption", script.get("caption") or "")
    for i, t in enumerate(tw if isinstance(tw, list) else [tw] if tw else []):
        w += symbol_warnings(f"tweet {i + 1}", t)
    if not script.get("caption"):
        w.append("no Instagram caption")
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("carousel")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    cdir = carousel_dir(a.carousel)
    warns = check(read_json(cdir / "script.json", {}))
    if a.json:
        print(json.dumps(warns, ensure_ascii=False))
    else:
        print("\n".join("! " + x for x in warns) if warns else "All script checks pass.")


if __name__ == "__main__":
    main()
