#!/usr/bin/env python3
"""Build a single-file, Google-themed study HTML from a lecture markdown file.

Usage (from the project root):
    python3 .agents/skills/lecture-html/scripts/build_lecture_html.py Notes/lectures/Lecture4.md [more.md ...]
    python3 .agents/skills/lecture-html/scripts/build_lecture_html.py --all

Inputs
    Notes/lectures/LectureN.md                 the lecture (never modified)
    Notes/lectures html/qa/LectureN.qa.json    refresher Q&A per Part (optional, written by Claude)
Outputs
    Notes/lectures html/LectureN.html          the page (links lecture.css / lecture.js, KaTeX from CDN)
    Notes/lectures html/index.html             list of every built lecture (regenerated on every run)
    Notes/lectures html/lecture.css, lecture.js  shared look and behaviour for all pages
    Notes/lectures html/images/<file>          every image the lecture references, copied

The live lecture.css / lecture.js are the ones in "Notes/lectures html/". Every page links to them,
so editing them restyles all lectures at once without a rebuild. The copies in ../assets/ are only
the seed: they are copied in when the live files are missing, or when --reset-assets is given.
Never hand-edit a generated HTML file: change this script and rebuild.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import re
import shutil
import sys
from pathlib import Path
from urllib.parse import quote, unquote

try:
    from pygments import highlight
    from pygments.formatters import HtmlFormatter
    from pygments.lexers import get_lexer_by_name, guess_lexer
    from pygments.util import ClassNotFound
    HAVE_PYGMENTS = True
except ImportError:  # still produces a readable page, just without colours in code
    HAVE_PYGMENTS = False

SKILL_DIR = Path(__file__).resolve().parent.parent
ASSETS = SKILL_DIR / "assets"
KATEX = "https://cdn.jsdelivr.net/npm/katex@0.16.11/dist"
PART_COLORS = ["blue", "red", "yellow", "green"]
SHARED_ASSETS = ("lecture.css", "lecture.js")

warnings: list[str] = []


def warn(msg: str) -> None:
    warnings.append(msg)


# --------------------------------------------------------------------------- inline markdown

class Inline:
    """Render inline markdown. Code spans and math are protected before anything else runs."""

    def __init__(self, ctx: "Context"):
        self.ctx = ctx

    def __call__(self, text: str) -> str:
        store: list[str] = []

        def keep(fragment: str) -> str:
            store.append(fragment)
            return f"\x00{len(store) - 1}\x00"

        # code spans: `x` or ``x``
        text = re.sub(r"(`+)(.+?)\1", lambda m: keep(f"<code>{html.escape(m.group(2).strip())}</code>"), text)
        # display math written inline, then inline math $x$ (no space just inside the dollars)
        text = re.sub(r"\$\$(.+?)\$\$", lambda m: keep(f'<span class="math" data-display="1">{html.escape(m.group(1))}</span>'), text)
        text = re.sub(r"(?<![\\$\w])\$(?=\S)([^$\n]+?)(?<=\S)\$(?![\w$])", lambda m: keep(f'<span class="math">{html.escape(m.group(1))}</span>'), text)
        # backslash escapes
        text = re.sub(r"\\([\\`*_{}\[\]()#+\-.!|>$])", lambda m: keep(html.escape(m.group(1))), text)

        text = html.escape(text, quote=False)

        # images then links (urls may contain spaces encoded as %20; allow optional "title")
        text = re.sub(r"!\[([^\]]*)\]\(([^)\s]+)(?:\s+&quot;[^)]*&quot;|\s+\"[^)]*\")?\)",
                      lambda m: keep(self.ctx.image_tag(html.unescape(m.group(2)), html.unescape(m.group(1)))), text)
        text = re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)",
                      lambda m: keep(self.ctx.link_tag(html.unescape(m.group(2)), m.group(1))), text)
        text = re.sub(r"&lt;(https?://[^\s&]+)&gt;", lambda m: keep(f'<a href="{m.group(1)}">{m.group(1)}</a>'), text)

        text = re.sub(r"\*\*(?=\S)(.+?)(?<=\S)\*\*", r"<strong>\1</strong>", text)
        text = re.sub(r"__(?=\S)(.+?)(?<=\S)__", r"<strong>\1</strong>", text)
        text = re.sub(r"(?<![\w*])\*(?=\S)(.+?)(?<=\S)\*(?![\w*])", r"<em>\1</em>", text)
        text = re.sub(r"(?<![\w_])_(?=\S)(.+?)(?<=\S)_(?![\w_])", r"<em>\1</em>", text)

        # restore (placeholders can nest: a link label may contain code)
        for _ in range(3):
            text = re.sub(r"\x00(\d+)\x00", lambda m: store[int(m.group(1))], text)
        return text


# --------------------------------------------------------------------------- context (paths)

class Context:
    def __init__(self, md_path: Path, out_dir: Path):
        self.md_dir = md_path.parent.resolve()
        self.out_dir = out_dir.resolve()
        self.img_dir = self.out_dir / "images"
        self.images: list[str] = []
        self.inline = Inline(self)

    def _local(self, url: str) -> bool:
        return not re.match(r"^[a-z][a-z0-9+.-]*:|^#|^//", url, re.I)

    def image_tag(self, src: str, alt: str) -> str:
        if self._local(src):
            path = src.split("#")[0].split("?")[0]
            source = (self.md_dir / unquote(path)).resolve()
            if not source.exists():
                warn(f"image not found: {src}")
            else:
                self.img_dir.mkdir(parents=True, exist_ok=True)
                target = self.img_dir / source.name
                if target.exists() and _digest(target) != _digest(source):
                    target = self.img_dir / f"{source.parent.name.replace(' ', '_')}__{source.name}"
                if not target.exists() or _digest(target) != _digest(source):
                    shutil.copy2(source, target)
                self.images.append(target.name)
                src = "images/" + quote(target.name)
        alt_h = html.escape(alt, quote=True)
        size = _png_size(self.img_dir / unquote(src[7:])) if src.startswith("images/") else None
        dims = f' width="{size[0]}" height="{size[1]}"' if size else ""
        return f'<img src="{html.escape(src, quote=True)}" alt="{alt_h}"{dims} loading="lazy">'

    def link_tag(self, href: str, label_html: str) -> str:
        ext = ""
        if self._local(href):
            path, _, frag = href.partition("#")
            if path:
                target = (self.md_dir / unquote(path)).resolve()
                if not target.exists():
                    warn(f"link target not found: {href}")
                # sibling lecture .md -> its html, if built
                if target.suffix == ".md" and target.parent == self.md_dir and (self.out_dir / (target.stem + ".html")).exists():
                    href = quote(target.stem + ".html") + (f"#{frag}" if frag else "")
                else:
                    rel = os.path.relpath(target, self.out_dir)
                    href = quote(rel.replace(os.sep, "/")) + (f"#{frag}" if frag else "")
        else:
            ext = ' target="_blank" rel="noopener"'
        return f'<a href="{html.escape(href, quote=True)}"{ext}>{label_html}</a>'


def _png_size(p: Path):
    """(width, height) of a PNG, so the page reserves space and anchors do not jump."""
    try:
        with open(p, "rb") as fh:
            head = fh.read(24)
        if head[:8] == b"\x89PNG\r\n\x1a\n":
            return int.from_bytes(head[16:20], "big"), int.from_bytes(head[20:24], "big")
    except OSError:
        pass
    return None


def _digest(p: Path) -> str:
    return hashlib.sha1(p.read_bytes()).hexdigest()


# --------------------------------------------------------------------------- block parsing

FENCE = re.compile(r"^(\s*)(`{3,}|~{3,})\s*([\w+#.-]*)")
HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
HR = re.compile(r"^\s{0,3}([-*_])(\s*\1){2,}\s*$")
LIST_ITEM = re.compile(r"^(\s*)([-*+]|\d+[.)])\s+(.*)$")
TABLE_SEP = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$")


def parse_blocks(lines: list[str]) -> list[dict]:
    blocks: list[dict] = []
    i, n = 0, len(lines)

    def starts_block(line: str, nxt: str | None) -> bool:
        return bool(FENCE.match(line) or HEADING.match(line) or HR.match(line) or line.lstrip().startswith(">")
                    or line.strip().startswith("$$") or LIST_ITEM.match(line)
                    or (line.strip().startswith("|") and nxt is not None and TABLE_SEP.match(nxt)))

    while i < n:
        line = lines[i]
        if not line.strip():
            i += 1
            continue

        m = FENCE.match(line)
        if m:
            fence, lang = m.group(2), m.group(3).lower()
            indent = len(m.group(1))
            body = []
            i += 1
            while i < n and not lines[i].strip().startswith(fence):
                body.append(lines[i][indent:] if lines[i][:indent].strip() == "" else lines[i])
                i += 1
            i += 1
            blocks.append({"t": "code", "lang": lang, "text": "\n".join(body)})
            continue

        if line.strip().startswith("$$"):
            s = line.strip()
            if s.endswith("$$") and len(s) > 4:
                blocks.append({"t": "math", "text": s[2:-2].strip()})
                i += 1
                continue
            body = [s[2:]]
            i += 1
            while i < n and "$$" not in lines[i]:
                body.append(lines[i])
                i += 1
            if i < n:
                body.append(lines[i].split("$$")[0])
            i += 1
            blocks.append({"t": "math", "text": "\n".join(body).strip()})
            continue

        m = HEADING.match(line)
        if m:
            blocks.append({"t": "h", "level": len(m.group(1)), "text": m.group(2)})
            i += 1
            continue

        if HR.match(line):
            blocks.append({"t": "hr"})
            i += 1
            continue

        if line.strip().startswith("|") and i + 1 < n and TABLE_SEP.match(lines[i + 1]):
            rows = [line]
            sep = lines[i + 1]
            i += 2
            while i < n and lines[i].strip().startswith("|"):
                rows.append(lines[i])
                i += 1
            aligns = []
            for cell in split_row(sep):
                c = cell.strip()
                aligns.append("center" if c.startswith(":") and c.endswith(":") else "right" if c.endswith(":") else "left" if c.startswith(":") else "")
            blocks.append({"t": "table", "head": split_row(rows[0]), "rows": [split_row(r) for r in rows[1:]], "align": aligns})
            continue

        if line.lstrip().startswith(">"):
            body = []
            while i < n and lines[i].lstrip().startswith(">"):
                body.append(re.sub(r"^\s*>\s?", "", lines[i]))
                i += 1
            blocks.append({"t": "quote", "children": parse_blocks(body)})
            continue

        if LIST_ITEM.match(line):
            body = []
            while i < n:
                cur = lines[i]
                if not cur.strip():
                    # a blank line continues the list only if the next line is an item or indented
                    if i + 1 < n and (LIST_ITEM.match(lines[i + 1]) or lines[i + 1].startswith(("  ", "\t"))):
                        body.append("")
                        i += 1
                        continue
                    break
                if body and not LIST_ITEM.match(cur) and not cur.startswith((" ", "\t")) and starts_block(cur, lines[i + 1] if i + 1 < n else None):
                    break
                body.append(cur)
                i += 1
            blocks.append(parse_list(body))
            continue

        # paragraph
        body = [line]
        i += 1
        while i < n and lines[i].strip() and not starts_block(lines[i], lines[i + 1] if i + 1 < n else None):
            body.append(lines[i])
            i += 1
        blocks.append({"t": "p", "lines": body})
    return blocks


def split_row(row: str) -> list[str]:
    row = row.strip()
    if row.startswith("|"):
        row = row[1:]
    if row.endswith("|") and not row.endswith("\\|"):
        row = row[:-1]
    cells, cur, in_code = [], "", False
    k = 0
    while k < len(row):
        ch = row[k]
        if ch == "\\" and k + 1 < len(row) and row[k + 1] == "|":
            cur += "|"
            k += 2
            continue
        if ch == "`":
            in_code = not in_code
        if ch == "|" and not in_code:
            cells.append(cur.strip())
            cur = ""
        else:
            cur += ch
        k += 1
    cells.append(cur.strip())
    return cells


def parse_list(lines: list[str]) -> dict:
    first = LIST_ITEM.match(lines[0])
    base = len(first.group(1))
    ordered = first.group(2)[0].isdigit()
    start = int(re.match(r"\d+", first.group(2)).group()) if ordered else 1
    items: list[list[str]] = []
    for line in lines:
        m = LIST_ITEM.match(line)
        if m and len(m.group(1)) <= base + 1:
            items.append([m.group(3)])
        elif items:
            # strip the continuation indent (up to the content column)
            items[-1].append(re.sub(r"^\s{1,%d}" % (base + 4), "", line) if line.strip() else "")
    return {"t": "list", "ordered": ordered, "start": start, "items": [parse_blocks(it) for it in items],
            "tight": all("" not in it for it in items)}


# --------------------------------------------------------------------------- rendering

def slugify(text: str) -> str:
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(r"[`*_$\\]", "", text).lower()
    text = re.sub(r"[^a-z0-9]+", "-", text).strip("-")
    return text or "section"


class Renderer:
    def __init__(self, ctx: Context):
        self.ctx = ctx
        self.ids: set[str] = set()

    def uid(self, base: str) -> str:
        cand, k = base, 2
        while cand in self.ids:
            cand = f"{base}-{k}"
            k += 1
        self.ids.add(cand)
        return cand

    def blocks(self, blocks: list[dict], tight: bool = False) -> str:
        return "\n".join(self.block(b, tight) for b in blocks)

    def block(self, b: dict, tight: bool = False) -> str:
        t = b["t"]
        il = self.ctx.inline
        if t == "p":
            text = "\n".join(l.strip() for l in b["lines"])
            m = re.fullmatch(r"!\[([^\]]*)\]\(([^)\s]+)\)", text.strip())
            if m:  # an image on its own line is a figure
                cap = f"<figcaption>{il(m.group(1))}</figcaption>" if m.group(1) else ""
                return f'<figure>{self.ctx.image_tag(m.group(2), m.group(1))}{cap}</figure>'
            text = re.sub(r"(  |\\)\n", "<br>\n", text)
            body = il(text)
            return body if tight else f"<p>{body}</p>"
        if t == "h":
            level = b["level"]
            hid = f' id="{b["id"]}"' if b.get("id") else ""
            return f"<h{level}{hid}>{il(b['text'])}</h{level}>"
        if t == "hr":
            return '<hr>'
        if t == "math":
            return f'<div class="math-block"><span class="math" data-display="1">{html.escape(b["text"])}</span></div>'
        if t == "code":
            return render_code(b["text"], b["lang"])
        if t == "table":
            def cell(tag, txt, k):
                al = b["align"][k] if k < len(b["align"]) and b["align"][k] else ""
                st = f' style="text-align:{al}"' if al else ""
                return f"<{tag}{st}>{il(txt)}</{tag}>"
            head = "".join(cell("th", c, k) for k, c in enumerate(b["head"]))
            rows = "".join("<tr>" + "".join(cell("td", c, k) for k, c in enumerate(r)) + "</tr>" for r in b["rows"])
            return f'<div class="table-wrap"><table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table></div>'
        if t == "quote":
            return self.callout(b["children"])
        if t == "list":
            tag = "ol" if b["ordered"] else "ul"
            start = f' start="{b["start"]}"' if b["ordered"] and b["start"] != 1 else ""
            items = "".join(f"<li>{self.blocks(it, tight=b['tight'])}</li>" for it in b["items"])
            return f"<{tag}{start}>{items}</{tag}>"
        return ""

    def callout(self, children: list[dict]) -> str:
        kind, label = "note", ""
        if children and children[0]["t"] == "p":
            m = re.match(r"^\*\*(.+?)\*\*\s*", children[0]["lines"][0])
            if m:
                label = m.group(1).rstrip(":.").strip()
                low = label.lower()
                kind = ("rule" if "rule" in low or "remember" in low or "key" in low else
                        "warn" if any(w in low for w in ("gotcha", "bug", "mistake", "careful", "warning", "trap", "pitfall")) else
                        "check" if any(w in low for w in ("check", "verify", "test")) else "tip")
        return f'<aside class="callout callout-{kind}">{self.blocks(children)}</aside>'


def render_code(text: str, lang: str) -> str:
    label = lang or "text"
    code_html = html.escape(text)
    if HAVE_PYGMENTS and lang not in ("", "text", "txt", "plain", "plaintext"):
        try:
            lexer = get_lexer_by_name(lang, stripnl=False, ensurenl=False)
            code_html = highlight(text, lexer, HtmlFormatter(nowrap=True))
        except ClassNotFound:
            pass
    return ('<div class="code-block">'
            f'<div class="code-head"><span class="code-lang">{html.escape(label)}</span>'
            '<button class="copy-btn" type="button" aria-label="Copy code">Copy</button></div>'
            f'<pre><code class="language-{html.escape(label)}">{code_html.rstrip()}</code></pre></div>')


# --------------------------------------------------------------------------- page assembly

PART_RE = re.compile(r"^Part\s+(\d+)\s*[—–:-]\s*(.*)$")
SELF_CHECK_RE = re.compile(r"self[- ]?check", re.I)
QNUM_RE = re.compile(r"^\*\*\s*(?:Q?\d+[.)]\s*)(.+?)\*\*\s*$")


def section_key(title: str) -> str:
    m = PART_RE.match(title)
    return m.group(1) if m else slugify(title)


def split_sections(blocks: list[dict]):
    """Return (title_block, intro_blocks, [ {title, blocks} ... ]) split at level-2 headings."""
    title = None
    intro: list[dict] = []
    sections: list[dict] = []
    for b in blocks:
        if b["t"] == "h" and b["level"] == 1 and title is None and not sections:
            title = b["text"]
            continue
        if b["t"] == "h" and b["level"] <= 2:
            sections.append({"title": b["text"], "blocks": []})
            continue
        (sections[-1]["blocks"] if sections else intro).append(b)
    # drop horizontal rules that only separate sections
    for s in [{"blocks": intro}] + sections:
        while s["blocks"] and s["blocks"][-1]["t"] == "hr":
            s["blocks"].pop()
    return title, intro, sections


def render_self_check(r: Renderer, blocks: list[dict], start_no: int = 1) -> tuple[str, int]:
    """Turn `**N. question**` paragraphs (answer = following lines/blocks) into reveal cards."""
    out: list[str] = []
    cards: list[str] = []
    count = 0
    pending: dict | None = None

    def flush_card():
        nonlocal pending, count
        if pending:
            count += 1
            cards.append(qa_card(pending["q"], r.blocks(pending["a"]), pending["no"]))
            pending = None

    def flush_group():
        flush_card()
        if cards:
            out.append('<div class="qa-list">' + "".join(cards) + "</div>")
            cards.clear()

    for b in blocks:
        if b["t"] == "p":
            m = QNUM_RE.match(b["lines"][0].strip())
            if m:
                flush_card()
                no = re.match(r"^\*\*\s*Q?(\d+)", b["lines"][0].strip()).group(1)
                rest = b["lines"][1:]
                pending = {"q": r.ctx.inline(m.group(1)), "a": [{"t": "p", "lines": rest}] if rest else [], "no": no}
                continue
        if b["t"] == "h":
            flush_group()
            out.append(r.block(b))
            continue
        if pending is not None:
            pending["a"].append(b)
        else:
            flush_group()
            out.append(r.block(b))
    flush_group()
    return "\n".join(out), count


def qa_card(question_html: str, answer_html: str, no) -> str:
    return ('<details class="qa">'
            f'<summary><span class="qa-no">Q{no}</span><span class="qa-q">{question_html}</span>'
            '<span class="qa-toggle" aria-hidden="true"></span></summary>'
            f'<div class="qa-a">{answer_html}</div></details>')


def refresher(r: Renderer, items: list[dict], label: str) -> str:
    cards = []
    for k, item in enumerate(items, 1):
        q = r.ctx.inline(item["q"])
        a = r.blocks(parse_blocks(item["a"].split("\n")))
        cards.append(qa_card(q, a, k))
    return ('<section class="refresher">'
            '<div class="refresher-head">'
            f'<span class="refresher-title">Refresher · {html.escape(label)}</span>'
            f'<span class="refresher-count">{len(items)} questions</span>'
            '<button class="reveal-all" type="button">Show all</button></div>'
            f'<div class="qa-list">{"".join(cards)}</div></section>')


def build(md_path: Path, out_dir: Path, write: bool = True) -> dict:
    global warnings
    warnings = []
    md_path = md_path.resolve()
    ctx = Context(md_path, out_dir)
    r = Renderer(ctx)
    lines = md_path.read_text(encoding="utf-8").replace("\r\n", "\n").split("\n")
    title, intro, sections = split_sections(parse_blocks(lines))
    title = title or md_path.stem

    qa_path = out_dir / "qa" / f"{md_path.stem}.qa.json"
    qa: dict = {}
    if qa_path.exists():
        qa = json.loads(qa_path.read_text(encoding="utf-8")).get("parts", {})
    else:
        warn(f"no Q&A file at {qa_path} (sections will have no refresher)")

    toc: list[str] = []
    body: list[str] = []
    report = {"sections": 0, "refresher_q": 0, "selfcheck_q": 0}
    used_keys = set()

    for idx, sec in enumerate(sections):
        key = section_key(sec["title"])
        m = PART_RE.match(sec["title"])
        sid = r.uid(f"part-{key}" if m else slugify(sec["title"]))
        color = PART_COLORS[(int(key) - 1) % 4] if m else PART_COLORS[idx % 4]
        num = m.group(1) if m else ""
        name = m.group(2) if m else sec["title"]
        is_check = bool(SELF_CHECK_RE.search(sec["title"]))

        # subsection ids + toc
        sub_toc = []
        content_blocks = sec["blocks"]
        sub_html_blocks = []
        for b in content_blocks:
            if b["t"] == "h" and b["level"] == 3:
                hid = r.uid(f"{sid}-{slugify(b['text'])}")
                b = dict(b, id=hid)
                sub_toc.append(f'<li><a href="#{hid}">{ctx.inline(b["text"])}</a></li>')
            sub_html_blocks.append(b)

        if is_check:
            inner, nq = render_self_check(r, sub_html_blocks)
            report["selfcheck_q"] += nq
        else:
            inner = r.blocks(sub_html_blocks)

        items = qa.get(key) or qa.get(sec["title"]) or []
        if items:
            used_keys.add(key if key in qa else sec["title"])
        if not is_check and not items and qa:
            warn(f"no refresher Q&A for section '{sec['title']}' (key '{key}')")
        ref = refresher(r, items, f"Part {num}" if num else name) if items and not is_check else ""
        report["refresher_q"] += len(items) if not is_check else 0
        report["sections"] += 1

        chip = f'<span class="part-chip chip-{color}">{html.escape(num)}</span>' if num else f'<span class="part-chip chip-{color} chip-dot"></span>'
        kicker = f'<span class="part-kicker">Part {html.escape(num)}</span>' if num else ""
        body.append(f'<section class="part" id="{sid}" data-color="{color}">'
                    f'<header class="part-head">{chip}<div><div>{kicker}</div><h2>{ctx.inline(name)}</h2></div></header>'
                    f'{inner}{ref}</section>')
        toc.append(f'<li class="toc-part"><a href="#{sid}"><span class="toc-no toc-{color}">{html.escape(num) or "•"}</span>'
                   f'<span class="toc-name">{ctx.inline(name)}</span></a>'
                   + (f'<ul class="toc-sub">{"".join(sub_toc)}</ul>' if sub_toc else "") + "</li>")

    for k in qa:
        if k not in used_keys:
            warn(f"Q&A key '{k}' matches no section heading")

    plain_title = re.sub(r"<[^>]+>", "", ctx.inline(title))
    m = re.match(r"^(Lecture\s*\d+)\s*[—–:-]\s*(.*)$", html.unescape(plain_title))
    eyebrow, headline = (m.group(1), m.group(2)) if m else ("Lecture notes", html.unescape(plain_title))

    intro_text = next((" ".join(b["lines"]) for b in intro if b["t"] == "p"), "")
    report.update(
        stem=md_path.stem, eyebrow=eyebrow, headline=headline, summary=_summary(intro_text),
        parts=[{"id": re.search(r'id="([^"]+)"', b).group(1),
                "label": re.sub(r"<[^>]+>", "", re.search(r'<h2>(.*?)</h2>', b).group(1)),
                "num": (re.search(r'class="part-kicker">Part ([^<]+)<', b) or [None, ""])[1]} for b in body],
    )
    if not write:
        report.update(out=None, images=[], warnings=list(warnings))
        return report
    page = TEMPLATE.format(
        title=html.escape(eyebrow if m else headline),
        description=html.escape(headline),
        assets=asset_links(out_dir), katex=KATEX,
        eyebrow=html.escape(eyebrow), headline=html.escape(headline),
        intro=r.blocks(intro),
        toc="".join(toc),
        body="\n".join(body),
        source=html.escape(os.path.relpath(md_path, out_dir.resolve()).replace(os.sep, "/")),
        total_q=report["refresher_q"] + report["selfcheck_q"],
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{md_path.stem}.html"
    out_path.write_text(page, encoding="utf-8")
    report.update(out=str(out_path), images=sorted(set(ctx.images)), warnings=list(warnings))
    return report


TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="color-scheme" content="light dark">
<meta name="description" content="{description}">
<title>{title}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Roboto:ital,wght@0,400;0,500;0,700;1,400&family=Roboto+Mono:wght@400;500&display=swap">
<link rel="stylesheet" href="{katex}/katex.min.css">
<link rel="stylesheet" href="lecture.css?v={assets[css]}">
</head>
<body>
<div class="progress" aria-hidden="true"><div class="progress-bar"></div></div>
<header class="topbar">
  <button class="toc-btn" type="button" aria-label="Open contents" aria-expanded="false" aria-controls="toc">
    <svg viewBox="0 0 24 24" width="24" height="24" aria-hidden="true"><path d="M3 6h18v2H3zm0 5h18v2H3zm0 5h18v2H3z" fill="currentColor"/></svg>
  </button>
  <a class="topbar-title" href="index.html" title="All lectures"><span class="dots" aria-hidden="true"><i></i><i></i><i></i><i></i></span><span class="topbar-text">{eyebrow}</span></a>
  <div class="topbar-current" aria-live="polite"></div>
</header>
<div class="scrim" hidden></div>
<div class="layout">
  <nav class="toc" id="toc" aria-label="Contents">
    <div class="toc-head">Contents</div>
    <ol class="toc-list">{toc}</ol>
  </nav>
  <main class="content">
    <header class="hero">
      <nav class="eyebrow" aria-label="Breadcrumb"><a href="index.html">All lectures</a><span aria-hidden="true">›</span><span>{eyebrow}</span></nav>
      <h1>{headline}</h1>
      <div class="hero-meta"><span>{total_q} questions to self-test</span><span>Source: <code>{source}</code></span></div>
    </header>
    <div class="intro">
{intro}
    </div>
{body}
    <footer class="page-foot">End of {eyebrow}. Tap any question to check yourself again.<br><a href="index.html">← All lectures</a></footer>
  </main>
</div>
<button class="to-top" type="button" aria-label="Back to top" hidden>
  <svg viewBox="0 0 24 24" width="22" height="22" aria-hidden="true"><path d="M12 8l-6 6 1.4 1.4L12 10.8l4.6 4.6L18 14z" fill="currentColor"/></svg>
</button>
<script defer src="{katex}/katex.min.js"></script>
<script src="lecture.js?v={assets[js]}"></script>
</body>
</html>
"""


def ensure_assets(out_dir: Path, reset: bool = False) -> list[str]:
    """Copy the seed lecture.css / lecture.js into the output folder if missing (or on reset)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    copied = []
    for name in SHARED_ASSETS:
        target = out_dir / name
        if reset or not target.exists():
            shutil.copy2(ASSETS / name, target)
            copied.append(name)
    return copied


def asset_links(out_dir: Path) -> dict:
    """Short content hashes, appended as ?v= so browsers reload after the shared files change."""
    return {name.split(".")[-1]: _digest(out_dir / name)[:8] for name in SHARED_ASSETS}


def _summary(text: str, limit: int = 240) -> str:
    plain = re.sub(r"\*\*|`|\[([^\]]+)\]\([^)]+\)", lambda m: m.group(1) or "", text).strip()
    if len(plain) <= limit:
        return plain
    cut = plain[:limit]
    end = max(cut.rfind(". "), cut.rfind("? "))
    return cut[: end + 1] if end > 80 else cut.rsplit(" ", 1)[0] + "…"


def _lecture_no(stem: str) -> tuple:
    m = re.search(r"(\d+)", stem)
    return (int(m.group(1)) if m else 10**6, stem)


def reader_source(md: Path) -> Path:
    """The page is built from Notes/lectures/reader/<name>.md when it exists: the same lecture with
    local file links and session numbers rewritten out. The original .md stays the user's own record."""
    md = Path(md)
    if md.parent.name == "reader":
        return md
    alt = md.parent / "reader" / md.name
    return alt if alt.exists() else md


def build_index(root: Path, out_dir: Path) -> list[dict]:
    """Regenerate index.html from every lecture .md that has a built .html next to the others."""
    global warnings
    lectures = []
    for md in sorted((root / "Notes" / "lectures").glob("*.md"), key=lambda p: _lecture_no(p.stem)):
        if (out_dir / f"{md.stem}.html").exists():
            saved = warnings
            lectures.append(build(reader_source(md), out_dir, write=False))
            warnings = saved
    cards = []
    for k, lec in enumerate(lectures):
        color = PART_COLORS[k % 4]
        no = re.search(r"\d+", lec["eyebrow"])
        chip = no.group() if no else "•"
        nq = lec["refresher_q"] + lec["selfcheck_q"]
        href = quote(lec["stem"] + ".html")
        parts = "".join(
            f'<li><a href="{href}#{p["id"]}"><span class="toc-no toc-{PART_COLORS[(int(p["num"]) - 1) % 4] if p["num"].isdigit() else color}">'
            f'{html.escape(p["num"]) or "•"}</span><span>{html.escape(p["label"])}</span></a></li>'
            for p in lec["parts"])
        cards.append(
            f'<article class="lecture-card">'
            f'<a class="lecture-link" href="{href}">'
            f'<span class="part-chip chip-{color}">{html.escape(chip)}</span>'
            f'<span class="lecture-text"><span class="part-kicker">{html.escape(lec["eyebrow"])}</span>'
            f'<span class="lecture-title">{html.escape(lec["headline"])}</span></span></a>'
            f'<p class="lecture-summary">{html.escape(lec["summary"])}</p>'
            f'<div class="lecture-meta"><span>{len(lec["parts"])} parts</span><span>{nq} questions</span></div>'
            f'<details class="lecture-parts"><summary>Jump to a part</summary><ol class="toc-list">{parts}</ol></details>'
            f'</article>')
    total_q = sum(l["refresher_q"] + l["selfcheck_q"] for l in lectures)
    page = INDEX_TEMPLATE.format(
        assets=asset_links(out_dir),
        count=len(lectures), s="" if len(lectures) == 1 else "s", total_q=total_q,
        cards="\n".join(cards) or '<p class="lecture-summary">No lectures built yet.</p>',
    )
    (out_dir / "index.html").write_text(page, encoding="utf-8")
    return lectures


INDEX_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="color-scheme" content="light dark">
<meta name="description" content="Every lecture, read top to bottom with click-to-reveal refreshers.">
<title>Lecture Notes</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Roboto:ital,wght@0,400;0,500;0,700;1,400&family=Roboto+Mono:wght@400;500&display=swap">
<link rel="stylesheet" href="lecture.css?v={assets[css]}">
</head>
<body class="index-page">
<header class="topbar">
  <a class="topbar-title" href="index.html"><span class="dots" aria-hidden="true"><i></i><i></i><i></i><i></i></span><span class="topbar-text">Lecture notes</span></a>
</header>
<div class="layout">
  <main class="content content-wide">
    <header class="hero">
      <div class="eyebrow">Study notes</div>
      <h1>Lectures</h1>
      <div class="hero-meta"><span>{count} lecture{s}</span><span>{total_q} questions to self-test</span></div>
    </header>
    <div class="lecture-grid">
{cards}
    </div>
    <footer class="page-foot">Open a lecture and read top to bottom. Each part ends with a refresher.</footer>
  </main>
</div>
</body>
</html>
"""


def find_root(start: Path) -> Path:
    for p in [start, *start.parents]:
        if (p / "Notes" / "lectures").is_dir():
            return p
    return start


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", help="lecture .md files")
    ap.add_argument("--all", action="store_true", help="build every Notes/lectures/*.md")
    ap.add_argument("--out", help="output folder (default: <root>/Notes/lectures html)")
    ap.add_argument("--index-only", action="store_true", help="only regenerate index.html")
    ap.add_argument("--reset-assets", action="store_true",
                    help="overwrite the live lecture.css / lecture.js with the skill's seed copies")
    args = ap.parse_args()

    root = find_root(Path.cwd())
    out_dir = Path(args.out) if args.out else root / "Notes" / "lectures html"
    files = [Path(f) for f in args.files]
    if args.all:
        files += sorted((root / "Notes" / "lectures").glob("*.md"))
    if not files and not args.index_only:
        ap.error("give one or more lecture .md files, --all, or --index-only")
    if not HAVE_PYGMENTS:
        print("note: pygments not installed, code blocks will not be coloured (pip install pygments)")

    copied = ensure_assets(out_dir, reset=args.reset_assets)
    if copied:
        print(f"shared assets copied into {out_dir}: {', '.join(copied)}")
    status = 0
    for f in files:
        if not f.exists():
            print(f"missing: {f}")
            status = 1
            continue
        src = reader_source(f)
        rep = build(src, out_dir)
        print(f"\n{f.name} -> {rep['out']}" + (f"  (from {src.parent.name}/{src.name})" if src != f else ""))
        print(f"  sections: {rep['sections']}  refresher Q&A: {rep['refresher_q']}  self-check Q&A: {rep['selfcheck_q']}")
        if rep["images"]:
            print(f"  images copied to images/: {', '.join(rep['images'])}")
        for w in rep["warnings"]:
            print(f"  WARNING: {w}")
    lectures = build_index(root, out_dir)
    print(f"\nindex.html -> {', '.join(l['stem'] for l in lectures) or '(no lectures)'}")
    for name in SHARED_ASSETS:
        print(f"  shared: {out_dir / name}")
    return status


if __name__ == "__main__":
    sys.exit(main())
