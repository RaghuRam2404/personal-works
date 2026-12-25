#!/usr/bin/env python3
"""Prepare a lecture page for the lecture-video skill. Standard library only.

    python3 prepare_lecture.py "Notes/lectures html/Lecture3.html"

1. Creates the Remotion project (Notes/lecture videos/studio) from the skill's
   seed if it does not exist. An existing project is never overwritten.
2. Splits the lecture into studio/src/lectures/LectureN/:
     source/intro.md, source/part04.md ...  what a writer reads, one file a Part
     content.json                           exact code/tables/math by block id
3. Copies the lecture's images to studio/public/lectures/LectureN/.
"""
import argparse
import json
import re
import shutil
import sys
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote

SEED = Path(__file__).resolve().parent.parent / "assets" / "studio"
CHROME = {"part-chip", "part-kicker", "code-head"}  # page furniture, not content
VOID = {"img", "br", "hr", "meta", "link", "input", "path"}


class Node:
    def __init__(self, tag, attrs=()):
        self.tag, self.attrs, self.kids = tag, dict(attrs), []

    @property
    def classes(self):
        return (self.attrs.get("class") or "").split()

    def text(self):
        return "".join(k if isinstance(k, str) else k.text() for k in self.kids)

    def walk(self):
        for k in self.kids:
            if isinstance(k, Node):
                yield k
                yield from k.walk()

    def find(self, tag=None, cls=None):
        return next(self.all(tag, cls), None)

    def all(self, tag=None, cls=None):
        return (n for n in self.walk()
                if (tag is None or n.tag == tag) and (cls is None or cls in n.classes))


class Tree(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.root = Node("root")
        self.stack = [self.root]

    def handle_starttag(self, tag, attrs):
        node = Node(tag, attrs)
        self.stack[-1].kids.append(node)
        if tag not in VOID:
            self.stack.append(node)

    def handle_startendtag(self, tag, attrs):
        self.stack[-1].kids.append(Node(tag, attrs))

    def handle_endtag(self, tag):
        for i in range(len(self.stack) - 1, 0, -1):
            if self.stack[i].tag == tag:
                del self.stack[i:]
                return

    def handle_data(self, data):
        self.stack[-1].kids.append(data)


def inline(node):
    """Inline HTML -> compact markdown."""
    out = []
    for k in node.kids:
        if isinstance(k, str):
            out.append(re.sub(r"\s+", " ", k))
        elif k.tag == "code":
            out.append(f"`{k.text()}`")
        elif k.tag == "strong":
            out.append(f"**{inline(k)}**")
        elif k.tag == "em":
            out.append(f"*{inline(k)}*")
        elif "math" in k.classes:
            out.append(f"${k.text().strip()}$")
        elif k.tag == "br":
            out.append("\n")
        else:
            out.append(inline(k))
    return "".join(out)


class PartWriter:
    def __init__(self, prefix, images):
        self.prefix, self.images = prefix, images
        self.md, self.blocks, self.counts = [], {}, {}

    def add(self, kind, block):
        self.counts[kind] = self.counts.get(kind, 0) + 1
        block_id = f"{self.prefix}-{kind}{self.counts[kind]}"
        self.blocks[block_id] = {"type": kind, **block}
        return block_id

    def items(self, node, depth=0):
        for n, li in enumerate((k for k in node.kids if isinstance(k, Node) and k.tag == "li"), 1):
            head = Node("li")
            head.kids = [k for k in li.kids if isinstance(k, str) or k.tag not in ("ul", "ol")]
            mark = f"{n}." if node.tag == "ol" else "-"
            self.md.append("  " * depth + f"{mark} {inline(head).strip()}")
            for sub in li.kids:
                if isinstance(sub, Node) and sub.tag in ("ul", "ol"):
                    self.items(sub, depth + 1)

    def block(self, n):
        if n.tag in ("h1", "h2", "h3", "h4"):
            self.md.append(f"\n{'#' * int(n.tag[1])} {inline(n).strip()}\n")
        elif n.tag == "p":
            self.md.append(inline(n).strip() + "\n")
        elif n.tag in ("ul", "ol"):
            self.items(n)
            self.md.append("")
        elif n.tag == "pre":
            code = n.find("code") or n
            lang = next((c[9:] for c in code.classes if c.startswith("language-")), "text")
            source = code.text().rstrip("\n")
            block_id = self.add("code", {"lang": lang, "code": source})
            self.md.append(f"[{block_id}]\n```{lang}\n{source}\n```\n")
        elif n.tag == "table":
            rows = [[inline(c).strip() for c in tr.kids if isinstance(c, Node)] for tr in n.all("tr")]
            block_id = self.add("table", {"head": rows[0], "rows": rows[1:]})
            lines = ["| " + " | ".join(r) + " |" for r in rows]
            lines.insert(1, "|" + "---|" * len(rows[0]))
            self.md.append(f"[{block_id}]\n" + "\n".join(lines) + "\n")
        elif "math-block" in n.classes:
            tex = (n.find(cls="math") or n).text().strip()
            block_id = self.add("math", {"tex": tex})
            self.md.append(f"[{block_id}]\n$$\n{tex}\n$$\n")
        elif n.tag == "figure":
            img, cap = n.find("img"), n.find("figcaption")
            src = unquote(img.attrs["src"])
            alt = (cap.text() if cap else img.attrs.get("alt", "")).strip()
            name = Path(src).name
            self.images.append((src, name))
            block_id = self.add("figure", {"file": name, "alt": alt})
            self.md.append(f"[{block_id}] image `{name}`: {alt}\n")
        elif n.tag == "aside":
            kind = next((c[8:] for c in n.classes if c.startswith("callout-")), "note")
            self.md.append(f"> [{kind}] " + " ".join(inline(p).strip() for p in n.all("p")) + "\n")
        elif n.tag == "details" and "qa" in n.classes:
            q, a = inline(n.find(cls="qa-q")).strip(), inline(n.find(cls="qa-a")).strip()
            self.md.append(f"- Q: {q}\n  A: {a}")
        elif "refresher-head" in n.classes:
            self.md.append("\n## Refresher questions\n")
        elif n.tag != "button" and not CHROME.intersection(n.classes):
            loose = "".join(k for k in n.kids if isinstance(k, str)).strip()
            if loose:
                print(f"warning: {self.prefix}: text outside a known block: {loose[:80]!r}", file=sys.stderr)
            for k in n.kids:
                if isinstance(k, Node):
                    self.block(k)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("html", type=Path)
    ap.add_argument("--studio", type=Path, help="default: '<Notes>/lecture videos/studio'")
    args = ap.parse_args()
    page = args.html.resolve()
    if not page.is_file():
        sys.exit(f"No such lecture: {page}")
    studio = (args.studio or page.parent.parent / "lecture videos" / "studio").resolve()

    if not (studio / "package.json").exists():
        shutil.copytree(SEED, studio, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns("node_modules", ".cache", ".DS_Store"))
        print(f"created {studio}\n  next: (cd '{studio}' && npm install)")

    tree = Tree()
    tree.feed(page.read_text(encoding="utf-8"))
    main_el = tree.root.find("main")
    sections = list(main_el.all("section", "part")) if main_el else []
    if not sections:
        sys.exit("No <section class='part'> found. Is this a page built by lecture-html?")

    lecture = page.stem
    out = studio / "src" / "lectures" / lecture
    source = out / "source"
    source.mkdir(parents=True, exist_ok=True)
    images, blocks, parts = [], {}, []

    intro = PartWriter("intro", images)
    intro.block(main_el.find(cls="intro") or Node("div"))
    blocks.update(intro.blocks)
    title = main_el.find("h1").text().strip()
    (source / "intro.md").write_text(f"# {title}\n\n" + "\n".join(intro.md), encoding="utf-8")

    for sec in sections:
        number = int(sec.attrs["id"].split("-")[1])
        part_id = f"part{number:02d}"
        w = PartWriter(f"p{number}", images)
        w.block(sec)
        blocks.update(w.blocks)
        text = "\n".join(w.md)
        (source / f"{part_id}.md").write_text(text, encoding="utf-8")
        parts.append({"id": part_id, "number": number, "title": inline(sec.find("h2")).strip(),
                      "words": len(text.split())})

    (out / "content.json").write_text(json.dumps(
        {"lecture": lecture, "title": title, "parts": parts, "blocks": blocks},
        ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    for src, name in images:
        found, dest = page.parent / src, studio / "public" / "lectures" / lecture / name
        if not found.is_file():
            sys.exit(f"Image missing: {found}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(found, dest)

    print(f"{lecture}: {title}")
    for p in parts:
        print(f"  {p['id']}  {p['words']:>5} words  {p['title']}")
    print(f"{len(blocks)} blocks, {len(images)} images -> {out}")


if __name__ == "__main__":
    main()
