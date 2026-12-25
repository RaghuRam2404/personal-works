#!/usr/bin/env python3
"""Split MonthN.md into an overview plus "Month N/MonthNCurrSessionK.md" files.

Text is moved, never rewritten. Only these things change:
  - heading levels, so every session file starts at "## Session K"
  - relative links and #anchors, so they still work from the new location
  - session numbers in the session map table become links
  - each session file gets a nav line; the overview gets one pointer line
  - "---" separators around sessions are dropped

Usage:
  split_month.py "<path>/Month6.md"            dry run: report only, writes nothing
  split_month.py "<path>/Month6.md" --apply    write the files
"""
import argparse
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from urllib.parse import unquote

HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*$")
SESSION = re.compile(r"^Session\s+(\d+)\b")
FENCE = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")
# [text](target) or [text](<target>), with an optional "title"
LINK = re.compile(r"(\]\()(<[^>]*>|[^)\s]+)((?:\s+\"[^\"]*\")?\))")
THIN_WORDS = 80


def die(msg):
    sys.exit(f"STOP: {msg}")


def fence_mask(lines):
    """True for every line that is inside (or delimits) a fenced code block."""
    mask, opener = [], None
    for line in lines:
        m = FENCE.match(line)
        if opener is None:
            if m:
                opener = m.group(1)
            mask.append(bool(m))
        else:
            mask.append(True)
            if m and m.group(1)[0] == opener[0] and len(m.group(1)) >= len(opener) and not m.group(2).strip():
                opener = None
    if opener is not None:
        die("a code fence is never closed, so session boundaries can't be trusted")
    return mask


def slug(title):
    """GitHub-style heading anchor."""
    title = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", title)
    return re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-")


def sub_links(line, fn):
    """Apply fn(target) to link targets, leaving inline code alone."""
    pieces = re.split(r"(`+[^`]*`+)", line)
    # A link's text may itself contain inline code, so protect only code holding "](".
    if not any(p.startswith("`") and "](" in p for p in pieces):
        pieces = [line]

    def repl(m):
        raw = m.group(2)
        old = raw[1:-1] if raw.startswith("<") else raw
        new = fn(old)
        if new == old:
            return m.group(0)
        return m.group(1) + (f"<{new}>" if raw.startswith("<") or " " in new else new) + m.group(3)

    return "".join(p if p.startswith("`") and "](" in p else LINK.sub(repl, p) for p in pieces)


def is_local(target):
    return not re.match(r"^([a-z][a-z0-9+.\-]*:|/)", target, re.I)


def normalise(line):
    """Reduce a line to what must survive the split: no heading level, no link target."""
    line = re.sub(r"^#{1,6}\s+", "# ", line.strip())
    return re.sub(r"\[([^\]]*)\]\((?:<[^>]*>|[^)]*)\)", r"\1", line)


def content(lines):
    return Counter(normalise(l) for l in lines if l.strip() and l.strip() != "---")


def broken_links(lines, folder, known):
    out = set()
    for line, code in zip(lines, fence_mask(lines)):
        if code:
            continue
        def look(t):
            path = unquote(t.split("#")[0])
            if is_local(t) and path:
                full = (folder / path).resolve()
                if full not in known and not full.exists():
                    out.add(t)
            return t
        sub_links(line, look)
    return out


def git_problem(path):
    def run(*a):
        return subprocess.run(["git", "-C", str(path.parent), *a], capture_output=True, text=True)
    if run("ls-files", "--error-unmatch", path.name).returncode:
        return f"{path.name} is not committed to git"
    if run("status", "--porcelain", "--", path.name).stdout.strip():
        return f"{path.name} has uncommitted changes"
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("month_file", type=Path)
    ap.add_argument("--apply", action="store_true", help="write the files (default is a dry run)")
    args = ap.parse_args()

    src = args.month_file.resolve()
    m = re.fullmatch(r"Month(\d+)\.md", src.name)
    if not m:
        die("expected a file named MonthN.md")
    if not src.is_file():
        die(f"{src} does not exist")
    n = m.group(1)
    folder = src.parent / f"Month {n}"
    fname = lambda k: f"Month{n}CurrSession{k}.md"

    lines = src.read_text(encoding="utf-8").splitlines()
    fenced = fence_mask(lines)
    heads = []  # (line index, level, title)
    for i, line in enumerate(lines):
        h = None if fenced[i] else HEADING.match(line)
        if h:
            heads.append((i, len(h.group(1)), h.group(2)))

    # --- find sessions: each runs to the next heading of the same or higher level
    sessions = []  # dicts in file order
    for pos, (i, level, title) in enumerate(heads):
        s = SESSION.match(title)
        if not s or level not in (2, 3):
            continue
        end = next((j for j, lv, _ in heads[pos + 1:] if lv <= level), len(lines))
        while end > i and lines[end - 1].strip() in ("", "---"):
            end -= 1
        sessions.append(dict(id=int(s.group(1)), start=i, end=end, level=level, title=title))
    if not sessions:
        die(f"no '## Session K' or '### Session K' headings in {src.name} (already split, or only an outline?)")
    ids = [s["id"] for s in sessions]
    dup = [k for k, c in Counter(ids).items() if c > 1]
    if dup:
        die(f"session number(s) used twice: {dup}")
    if ids != list(range(ids[0], ids[0] + len(ids))):
        die(f"session numbers are not consecutive and in order: {ids}")

    owner = {}  # line index -> session id
    for s in sessions:
        for i in range(s["start"], s["end"]):
            owner[i] = s["id"]

    anchors = {}  # slug -> session id, or None for the overview
    seen = Counter()
    for i, _, title in heads:
        base = slug(title)
        anchors[base if not seen[base] else f"{base}-{seen[base]}"] = owner.get(i)
        seen[base] += 1

    warnings = []

    def relink(target, here):
        """here is a session id, or None for the overview."""
        if target.startswith("#"):
            name = target[1:]
            if name not in anchors:
                warnings.append(f"link to unknown heading {target}")
                return target
            to = anchors[name]
            if to == here:
                return target
            if to is None:
                return f"../{src.name}{target}"
            return (f"Month {n}/" if here is None else "") + fname(to) + target
        if here is None or not is_local(target):
            return target
        return "../" + target

    # --- session files
    outputs, added = {}, Counter()
    for pos, s in enumerate(sessions):
        shift = s["level"] - 2
        body = []
        for i in range(s["start"], s["end"]):
            line = lines[i]
            if not fenced[i]:
                if shift and HEADING.match(line):
                    line = line[shift:]
                line = sub_links(line, lambda t: relink(t, s["id"]))
                if re.match(r"^\s*(\[[^\]]+\]:\s+(?!\S+:)|<img\s)", line):
                    warnings.append(f"Session {s['id']}: check this link by hand: {line.strip()[:80]}")
            body.append(line)
        def label(o):
            return f"Session {o['id']}" + (" (optional)" if "optional" in o["title"].lower() else "")
        nav = [f"[← Month {n} overview](<../{src.name}>)"]
        if pos:
            nav.append(f"[← {label(sessions[pos-1])}](<{fname(ids[pos-1])}>)")
        if pos + 1 < len(sessions):
            nav.append(f"[{label(sessions[pos+1])} →](<{fname(ids[pos+1])}>)")
        nav = " · ".join(nav)
        added[normalise(nav)] += 1
        outputs[folder / fname(s["id"])] = [nav, ""] + body
        s["words"] = len(" ".join(body).split())

    # --- overview
    kept = [i for i in range(len(lines)) if i not in owner]
    over, map_ids, in_map, map_at = [], [], False, None
    for i in kept:
        line = lines[i]
        if not fenced[i]:
            line = sub_links(line, lambda t: relink(t, None))
            if re.match(r"^\|\s*Session\s*\|", line):
                in_map = map_at is None
                if in_map:
                    map_at = len(over)
            elif not line.startswith("|"):
                in_map = False
            elif in_map:
                row = re.match(r"^\|\s*(\d+)\s*(\|.*)$", line)
                if row and int(row.group(1)) in ids:
                    k = int(row.group(1))
                    map_ids.append(k)
                    line = f"| [{k}](<Month {n}/{fname(k)}>) {row.group(2)}"
        prev = next((l for l in reversed(over) if l.strip()), "")
        if fenced[i]:
            over.append(line)
            continue
        if line.strip() == "---" and prev.strip() == "---":
            continue
        if not line.strip() and over and not over[-1].strip():
            continue
        over.append(line)
    if map_at is None:
        warnings.append("no session map table found; add one to the overview by hand")
    elif map_ids != ids:
        warnings.append(f"session map lists {map_ids}, but the sessions are {ids}")

    pointer = (f"Each session lives in its own file under [Month {n}/](<Month {n}/>). "
               "This file holds the month-level plan.")
    added[normalise(pointer)] += 1
    # Prefer a heading like "## 4. Sessions" that the split just emptied; else sit above the map.
    first_start = sessions[0]["start"]
    parent = [t for i, lv, t in heads if i < first_start and lv < sessions[0]["level"] and i not in owner]
    spot = None
    if sessions[0]["level"] == 3 and parent and re.search(r"\bsessions\b", parent[-1], re.I):
        spot = next(i for i, l in enumerate(over) if HEADING.match(l) and HEADING.match(l).group(2) == parent[-1]) + 1
        over[spot:spot] = ["", pointer]
    elif map_at is not None:
        over[map_at:map_at] = [pointer, ""]
    else:
        over[1:1] = ["", pointer]
    while over and over[-1].strip() in ("", "---"):
        over.pop()
    outputs[src] = over

    # --- verify: nothing lost, nothing invented
    result = Counter()
    for out in outputs.values():
        result += content(out)
    lost = content(lines) - result
    extra = result - content(lines) - added
    if lost or extra:
        for tag, c in (("LOST", lost), ("EXTRA", extra)):
            for l in list(c)[:10]:
                print(f"{tag}: {l[:120]}")
        die("the split does not match the original; nothing was written")

    known = {p.resolve() for p in outputs} | {folder.resolve()}
    already = {t for t in broken_links(lines, src.parent, set())}
    for p, out in outputs.items():
        for t in sorted(broken_links(out, p.parent, known)):
            why = "already broken in the original" if t in already or t.removeprefix("../") in already else "BROKEN BY SPLIT"
            warnings.append(f"{p.name}: link target not found ({why}): {t}")

    # --- report
    print(f"{src.name}: {len(lines)} lines -> overview {len(over)} lines + {len(sessions)} session files in '{folder.name}/'")
    for s in sessions:
        thin = "   <-- THIN: outline only?" if s["words"] < THIN_WORDS else ""
        print(f"  {fname(s['id']):28} {s['words']:5} words  {s['title']}{thin}")
    print("Content check: every original line is in exactly one place.")
    for w in dict.fromkeys(warnings):
        print(f"WARNING: {w}")

    blockers = []
    exists = [p.name for p in outputs if p != src and p.exists()]
    if exists:
        blockers.append(f"these session files already exist: {', '.join(exists)}")
    g = git_problem(src)
    if g:
        blockers.append(f"{g}, so the original could not be recovered")
    for b in blockers:
        print(f"BLOCKER: {b}")
    if not args.apply:
        print("Dry run: nothing written.")
        return
    if blockers:
        die("nothing was written")
    folder.mkdir(exist_ok=True)
    for p, out in outputs.items():  # the overview is last, so a failure leaves the original intact
        p.write_text("\n".join(out) + "\n", encoding="utf-8")
    print("Written.")


if __name__ == "__main__":
    main()
