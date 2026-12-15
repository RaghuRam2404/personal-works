"""Export a carousel to PNGs with the installed Google Chrome (via Playwright, no browser download).

  python export.py N001                    # Instagram set + X cut  -> posts/<folder>/export/
  python export.py N001 --target ig|x|all
  python export.py N001 --out /tmp/qa      # QA render somewhere else (e.g. to look at the slides)
  python export.py N001 --out /tmp/qa --sheet   # + contact-sheet.jpg of every slide, for a visual check

Also writes export/x/alt-text.md, export/instagram/alt-text.md, and caption.md / tweet.md at the
carousel root from script.json. Prints any layout warnings the renderer measured.
"""
from __future__ import annotations

import argparse
import sys
import threading
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import carousel_dir, read_json  # noqa: E402


def ensure_base(base: str | None) -> tuple[str, object]:
    if base:
        return base, None
    from server import make_server
    srv = make_server(0)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return f"http://127.0.0.1:{srv.server_address[1]}", srv


def shoot(page, url: str, path: Path) -> tuple[list[str], str]:
    page.goto(url)
    page.wait_for_function("window.__done === true", timeout=60000)
    err = page.evaluate("window.__error || ''")
    if err:
        raise RuntimeError(err)
    path.parent.mkdir(parents=True, exist_ok=True)
    page.locator(".slide").screenshot(path=str(path))
    return page.evaluate("window.__warnings || []"), page.evaluate("window.__alt || ''")


def contact_sheet(files: list[Path], dest: Path, per_row: int = 5) -> Path:
    from PIL import Image, ImageDraw
    W, H, g = 432, 540, 12
    rows = (len(files) + per_row - 1) // per_row
    sheet = Image.new("RGB", (per_row * (W + g) + g, rows * (H + g + 26) + g), "white")
    d = ImageDraw.Draw(sheet)
    for k, f in enumerate(files):
        x, y = g + (k % per_row) * (W + g), g + (k // per_row) * (H + g + 26)
        sheet.paste(Image.open(f).convert("RGB").resize((W, H)), (x, y + 26))
        d.text((x, y + 6), f.stem, fill=(90, 90, 90))
    sheet.save(dest, quality=85)
    return dest


def write_texts(cdir: Path, script: dict) -> None:
    if script.get("caption"):
        (cdir / "caption.md").write_text(script["caption"].strip() + "\n")
    tw = script.get("tweet")
    if tw:
        tweets = tw if isinstance(tw, list) else [tw]
        body = "\n\n---\n\n".join(t.strip() for t in tweets)
        (cdir / "tweet.md").write_text(body + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("carousel")
    ap.add_argument("--target", default="all", choices=["ig", "x", "all"])
    ap.add_argument("--out")
    ap.add_argument("--base", help="URL of a running server (default: start a private one)")
    ap.add_argument("--sheet", action="store_true", help="also write contact-sheet.jpg (all IG slides)")
    a = ap.parse_args()

    cdir = carousel_dir(a.carousel)
    script = read_json(cdir / "script.json")
    out = Path(a.out) if a.out else cdir / "export"
    base, _srv = ensure_base(a.base)
    ids = [s["id"] for s in script["slides"]]

    from playwright.sync_api import sync_playwright
    all_warn: list[str] = []
    with sync_playwright() as p:
        try:
            browser = p.chromium.launch(channel="chrome")
        except Exception:
            browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1080, "height": 1350}, device_scale_factor=1)

        if a.target in ("ig", "all"):
            d = out / "instagram"
            d.mkdir(parents=True, exist_ok=True)
            for f in d.glob("*.png"):
                f.unlink()
            alts = []
            for i, sid in enumerate(ids):
                w, alt = shoot(page, f"{base}/render?c={cdir.name}&i={i}&mode=ig", d / f"{i + 1:02d}.png")
                all_warn += w
                alts.append(f"{i + 1:02d}.png: {alt}")
            (d / "alt-text.md").write_text("\n\n".join(alts) + "\n")
            print(f"instagram: {len(ids)} slides -> {d}")

        if a.target in ("x", "all"):
            cut = script.get("x_cut") or []
            if len(cut) != 4 or any(c not in ids for c in cut):
                print(f"! x_cut must list 4 existing slide ids, got {cut}; skipping X export")
            else:
                d = out / "x"
                d.mkdir(parents=True, exist_ok=True)
                for f in d.glob("*.png"):
                    f.unlink()
                alts = []
                for k, sid in enumerate(cut, 1):
                    w, alt = shoot(page, f"{base}/render?c={cdir.name}&i={ids.index(sid)}&mode=x&xi={k}", d / f"{k}.png")
                    all_warn += w
                    alts.append(f"{k}.png: {alt}")
                (d / "alt-text.md").write_text("\n\n".join(alts) + "\n")
                print(f"x: 4 images -> {d}")
        browser.close()

    if a.out is None:
        write_texts(cdir, script)
    if a.sheet and (out / "instagram").exists():
        sheet = contact_sheet(sorted((out / "instagram").glob("*.png")), out / "contact-sheet.jpg")
        print(f"contact sheet -> {sheet}")
    for w in dict.fromkeys(all_warn):
        print("! " + w)


if __name__ == "__main__":
    main()
