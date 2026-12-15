"""Generate the sketches for a carousel with Gemini (Nano Banana), then post-process them.

  python generate_images.py N001                     # every image slide that has no variant yet
  python generate_images.py N001 --slides 01,04      # (re)generate these slides (adds new variants)
  python generate_images.py N001 --variants 3        # override variants per slide
  python generate_images.py N001 --cheap             # use the cheaper model from config.json
  python generate_images.py N001 --import sketch.png --slides 03          # register your own sketch
  python generate_images.py N001 --import me.jpg --slides 11-before --photo [--crop x0,y0,x1,y1]
                                   # real photo (§8.6): cut out on-device, cropped, B&W + grain
  python generate_images.py --dad-sheet              # one-time: DadFit Dad reference candidates

Order of work (brand kit §8.1 step 6): the cover is generated first; its selected variant then
goes in as the style reference for every inner slide. The DadFit Dad reference sheet
(assets/cast/dad.png) goes in whenever a prompt features the dad.

Writes images/raw/<id>-vN.png, images/final/<id>-vN.png (+ -mask.png), images/manifest.json,
images/status.json (for the preview page) and appends to posts/cost-log.csv.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import os
import re
import shutil
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import (  # noqa: E402
    CAST_DIR, COST_LOG, DAD_REF, STYLE_BLOCK_FILE, carousel_dir, load_config, load_env,
    load_manifest, read_json, save_manifest, write_json,
)
from process_image import process, process_photo  # noqa: E402

DAD_SHEET_PROMPT = (
    "Character reference sheet of one recurring illustrated character, 'the DadFit Dad': "
    "an Indian man in his mid-30s, short black hair, short trimmed beard, slightly soft belly, "
    "plain crew-neck t-shirt in flat green (#34C363), dark track pants, white sneakers. "
    "Show the SAME man three times side by side, full body, standing: seen from behind, "
    "three-quarter view from behind, and side profile. Face never detailed. Even spacing, "
    "all three figures in the lower two-thirds of the canvas, same scale. His t-shirt is the only green."
)

DAD_WORDS = re.compile(r"dadfit dad|green t-?shirt|green-shirted|the dad\b", re.I)


def client_and_types():
    load_env()
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise SystemExit("GEMINI_API_KEY missing in Carousels2/.env")
    from google import genai
    from google.genai import types
    return genai.Client(api_key=key), types


def style_block() -> str:
    return STYLE_BLOCK_FILE.read_text().strip()


def build_prompt(subject: str, with_dad: bool, with_style: bool) -> str:
    refs = []
    n = 1
    if with_dad:
        refs.append(f"Reference image {n} is the character sheet of the recurring character 'the DadFit Dad': "
                    "keep his build, hair, beard and clothes exactly; his green t-shirt is the only green.")
        n += 1
    if with_style:
        refs.append(f"Reference image {n} is the cover of this same carousel: match its pencil and charcoal "
                    "technique, line weight, shading, paper colour and level of detail. Do NOT copy its "
                    "composition, subject or objects.")
    head = (" ".join(refs) + "\n\n") if refs else ""
    return f"{head}Draw: {subject.strip()}\n\nStyle: {style_block()}"


def sniff_ext(data: bytes) -> str:
    if data[:3] == b"\xff\xd8\xff":
        return ".jpg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    return ".png"


def mime_of(path: Path) -> str:
    return {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}.get(sniff_ext(path.read_bytes()[:16]), "image/png")


def call_gemini(client, types, model: str, prompt: str, refs: list[Path], cfg: dict) -> bytes:
    parts = [types.Part.from_text(text=prompt)]
    for r in refs:
        parts.append(types.Part.from_bytes(data=r.read_bytes(), mime_type=mime_of(r)))
    config = types.GenerateContentConfig(
        response_modalities=["IMAGE"],
        image_config=types.ImageConfig(aspect_ratio=cfg["aspect_ratio"], image_size=cfg["image_size"]),
    )
    last = None
    for attempt in range(4):
        try:
            resp = client.models.generate_content(model=model, contents=parts, config=config)
            for cand in resp.candidates or []:
                for part in (cand.content.parts if cand.content else []) or []:
                    if part.inline_data and part.inline_data.data:
                        return part.inline_data.data
            reason = resp.candidates[0].finish_reason if resp.candidates else getattr(resp, "prompt_feedback", None)
            last = RuntimeError(f"no image returned ({reason})")
        except Exception as e:  # network / quota / 5xx
            last = e
        time.sleep(4 * (attempt + 1))
    raise last


def log_cost(carousel: str, slide: str, model: str, cfg: dict) -> None:
    COST_LOG.parent.mkdir(parents=True, exist_ok=True)
    new = not COST_LOG.exists()
    with COST_LOG.open("a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "carousel", "slide", "model", "est_usd"])
        w.writerow([dt.datetime.now().isoformat(timespec="seconds"), carousel, slide, model,
                    cfg["price_per_image_usd"].get(model, "")])


def next_index(raw_dir: Path, sid: str) -> int:
    nums = [int(m.group(1)) for p in raw_dir.glob(f"{sid}-v*.*") if (m := re.search(r"-v(\d+)$", p.stem))]
    return max(nums, default=0) + 1


class Status:
    def __init__(self, cdir: Path, total: int):
        self.path = cdir / "images" / "status.json"
        self.s = {"running": True, "done": 0, "total": total, "errors": [], "started": time.time()}
        write_json(self.path, self.s)

    def tick(self, err: str | None = None):
        self.s["done"] += 1
        if err:
            self.s["errors"].append(err)
        write_json(self.path, self.s)

    def finish(self):
        self.s["running"] = False
        write_json(self.path, self.s)


def register_variant(cdir: Path, sid: str, raw: Path, prompt: str, model: str, photo: bool = False) -> dict:
    info = (process_photo if photo else process)(raw, cdir / "images" / "final")
    info.update({"raw": raw.name, "prompt": prompt, "model": model,
                 "created": dt.datetime.now().isoformat(timespec="seconds")})
    m = load_manifest(cdir)
    entry = m["slides"].setdefault(sid, {"variants": [], "selected": 0})
    keep = entry["variants"][entry["selected"]]["file"] if entry["variants"] else None
    entry["variants"].append(info)
    # parallel requests finish in any order: keep variants sorted by vN, and the selection on the same file
    vnum = lambda v: int(re.search(r"-v(\d+)", v["file"]).group(1))
    entry["variants"].sort(key=vnum)
    if keep:
        entry["selected"] = next(i for i, v in enumerate(entry["variants"]) if v["file"] == keep)
    save_manifest(cdir, m)
    return info


def prepare_photo(src: Path, dst: Path, crop: str | None, cutout: bool = True) -> None:
    """Real photo -> person cut out (Apple Vision, on-device, pixels untouched) -> optional crop -> PNG.
    Cut out the full frame first (segmentation needs context), then crop."""
    import subprocess
    import tempfile
    from PIL import Image, ImageOps
    with tempfile.TemporaryDirectory() as td:
        upright = Path(td) / "upright.png"
        ImageOps.exif_transpose(Image.open(src)).convert("RGBA").save(upright)
        im = Image.open(upright)
        if cutout and im.getextrema()[3][0] == 255:  # fully opaque -> needs a cutout
            cut = Path(td) / "cut.png"
            r = subprocess.run(["swift", str(Path(__file__).with_name("cutout.swift")), str(upright), str(cut)],
                               capture_output=True, text=True)
            if r.returncode != 0:
                raise SystemExit(f"cutout failed: {r.stderr.strip()}")
            im = Image.open(cut)
        if crop:
            x0, y0, x1, y1 = (int(v) for v in crop.split(","))
            im = im.crop((x0, y0, x1, y1))
        im.save(dst)


def selected_raw(cdir: Path, sid: str) -> Path | None:
    e = load_manifest(cdir)["slides"].get(sid)
    if not e or not e["variants"]:
        return None
    v = e["variants"][min(e.get("selected", 0), len(e["variants"]) - 1)]
    return cdir / "images" / "raw" / v["raw"]


def gen_slide(client, types, cdir, sid, subject, n, model, cfg, style_ref, status) -> list[str]:
    raw_dir = cdir / "images" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    with_dad = bool(DAD_WORDS.search(subject)) and DAD_REF.exists()
    refs = ([DAD_REF] if with_dad else []) + ([style_ref] if style_ref else [])
    prompt = build_prompt(subject, with_dad, bool(style_ref))
    out = []

    def one(k):
        data = call_gemini(client, types, model, prompt, refs, cfg)
        p = raw_dir / f"{sid}-v{k}{sniff_ext(data)}"
        p.write_bytes(data)
        log_cost(cdir.name, sid, model, cfg)
        return p

    start = next_index(raw_dir, sid)
    with ThreadPoolExecutor(max_workers=min(n, cfg["parallel_requests"])) as ex:
        futs = {ex.submit(one, start + i): start + i for i in range(n)}
        for f in as_completed(futs):
            try:
                p = f.result()
                register_variant(cdir, sid, p, subject, model)
                out.append(p.name)
                status.tick()
            except Exception as e:
                status.tick(f"slide {sid} v{futs[f]}: {e}")
                traceback.print_exc()
    return out


def run_carousel(args, cfg):
    cdir = carousel_dir(args.carousel)
    script = read_json(cdir / "script.json")
    if not script:
        raise SystemExit(f"No script.json in {cdir}")
    model = cfg["cheap_image_model"] if args.cheap else (args.model or cfg["image_model"])
    slides = [s for s in script["slides"] if (s.get("image") or {}).get("prompt")]
    wanted = set(args.slides.split(",")) if args.slides else None
    manifest = load_manifest(cdir)

    if args.import_path:
        if not wanted or len(wanted) != 1:
            raise SystemExit("--import needs exactly one --slides id")
        sid = next(iter(wanted))
        raw_dir = cdir / "images" / "raw"
        raw_dir.mkdir(parents=True, exist_ok=True)
        src = Path(args.import_path)
        if args.photo:
            dst = raw_dir / f"{sid}-v{next_index(raw_dir, sid)}.png"
            prepare_photo(src, dst, args.crop, cutout=not args.no_cutout)
        else:
            dst = raw_dir / f"{sid}-v{next_index(raw_dir, sid)}{src.suffix.lower()}"
            shutil.copy(src, dst)
        info = register_variant(cdir, sid, dst, "(imported)", "photo" if args.photo else "manual", args.photo)
        print(f"imported {dst.name} -> {info['file']}")
        return

    # Image budget: cover + 2–4 inner images (config inner_images). Refuse before spending money.
    inner = [s["id"] for s in slides if s.get("layout") != "cover"]
    cap = cfg.get("inner_images", {}).get("max", 4)
    if len(inner) > cap and not args.allow_over_budget:
        raise SystemExit(f"script.json has {len(inner)} inner image slides ({', '.join(inner)}); the budget is "
                         f"{cap} besides the cover. Remove image prompts from the weakest slides, or pass "
                         f"--allow-over-budget if Raghu approved the extra cost.")

    todo = []
    for s in slides:
        sid = s["id"]
        if wanted is not None:
            if sid in wanted:
                todo.append(s)
        elif not manifest["slides"].get(sid, {}).get("variants"):
            todo.append(s)
    if not todo:
        print("Nothing to generate (every image slide already has variants). Use --slides to add more.")
        return

    def n_for(s):
        if args.variants:
            return args.variants
        return cfg["variants"]["cover"] if s.get("layout") == "cover" else cfg["variants"]["default"]

    total = sum(n_for(s) for s in todo)
    est = total * cfg["price_per_image_usd"].get(model, 0)
    print(f"Generating {total} images with {model} (about ${est:.2f})")
    client, types = client_and_types()
    status = Status(cdir, total)
    try:
        cover = [s for s in todo if s.get("layout") == "cover"]
        rest = [s for s in todo if s.get("layout") != "cover"]
        for s in cover:
            print(f"  cover {s['id']} …", flush=True)
            gen_slide(client, types, cdir, s["id"], s["image"]["prompt"], n_for(s), model, cfg, None, status)
        cover_id = next((s["id"] for s in script["slides"] if s.get("layout") == "cover"), None)
        style_ref = selected_raw(cdir, cover_id) if cover_id else None
        with ThreadPoolExecutor(max_workers=max(1, cfg["parallel_requests"] // 2)) as ex:
            futs = [ex.submit(gen_slide, client, types, cdir, s["id"], s["image"]["prompt"], n_for(s), model,
                              cfg, style_ref, status) for s in rest]
            for f in as_completed(futs):
                f.result()
    finally:
        status.finish()
    errs = status.s["errors"]
    print(f"Done: {status.s['done'] - len(errs)} ok, {len(errs)} failed")
    for e in errs:
        print("  !", e)


def run_dad_sheet(args, cfg):
    model = args.model or cfg["image_model"]
    n = args.variants or cfg["variants"]["dad_sheet"]
    cand = CAST_DIR / "candidates"
    cand.mkdir(parents=True, exist_ok=True)
    client, types = client_and_types()
    prompt = build_prompt(DAD_SHEET_PROMPT, False, False).replace(
        "subject in the lower half of a 4:5 portrait canvas, top half completely empty for text, ", "")
    start = max([int(m.group(1)) for p in cand.glob("dad-v*.*") if (m := re.search(r"v(\d+)", p.stem))], default=0) + 1

    def one(k):
        data = call_gemini(client, types, model, prompt, [], cfg)
        p = cand / f"dad-v{k}{sniff_ext(data)}"
        p.write_bytes(data)
        log_cost("_cast", "dad", model, cfg)
        return p

    with ThreadPoolExecutor(max_workers=n) as ex:
        for f in as_completed([ex.submit(one, start + i) for i in range(n)]):
            try:
                print("  wrote", f.result().name)
            except Exception as e:
                print("  ! failed:", e)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("carousel", nargs="?")
    ap.add_argument("--slides")
    ap.add_argument("--variants", type=int)
    ap.add_argument("--model")
    ap.add_argument("--cheap", action="store_true")
    ap.add_argument("--import", dest="import_path")
    ap.add_argument("--photo", action="store_true", help="with --import: real photo (cut out, B&W, no recolour)")
    ap.add_argument("--crop", help="with --photo: x0,y0,x1,y1 in the upright original's pixels, applied after the cutout")
    ap.add_argument("--no-cutout", action="store_true", help="with --photo: keep the photo's background")
    ap.add_argument("--dad-sheet", action="store_true")
    ap.add_argument("--allow-over-budget", action="store_true", help="more inner images than config allows (Raghu approved)")
    a = ap.parse_args()
    c = load_config()
    if a.dad_sheet:
        run_dad_sheet(a, c)
    elif a.carousel:
        run_carousel(a, c)
    else:
        ap.error("give a carousel or --dad-sheet")
