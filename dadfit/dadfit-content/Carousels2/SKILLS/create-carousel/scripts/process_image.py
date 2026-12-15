"""Turn a raw generated sketch into brand-exact layers.

Input : any RGB(A) image of a pencil sketch on a light paper background.
Output: <stem>.png       transparent "ink layer": grey shading -> Ink #141414 with alpha,
                          green object -> DadFit Green #34C363 (shaded, never lime/teal).
        <stem>-mask.png  filled silhouette (white = subject), used by the renderer to make
                          the subject opaque when it overlaps the headline.
        returns bbox     subject bounding box (ignoring stray specks) in output pixels.

Because the background becomes transparent, the slide's own Paper / Paper Deep colour shows
through, so the background is always the exact brand hex (brand kit §8.1 step 3).

Usage: python process_image.py RAW.png OUT_DIR [--max-width 1400]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).parent))
from common import GREEN, INK  # noqa: E402


def _hsv(rgb: np.ndarray):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx = rgb.max(-1)
    mn = rgb.min(-1)
    d = mx - mn
    s = np.where(mx > 0, d / np.maximum(mx, 1e-6), 0)
    h = np.zeros_like(mx)
    m = d > 1e-6
    rm = m & (mx == r)
    gm = m & (mx == g) & ~rm
    bm = m & ~rm & ~gm
    h[rm] = ((g - b)[rm] / d[rm]) % 6
    h[gm] = (b - r)[gm] / d[gm] + 2
    h[bm] = (r - g)[bm] / d[bm] + 4
    return h * 60.0, s, mx


def paper_surface(lum: np.ndarray, deg: int = 4) -> np.ndarray:
    """Robust smooth fit of the paper brightness (handles vignettes and uneven lighting)."""
    H, W = lum.shape
    f = max(1, min(H, W) // 160)
    small = lum[: H // f * f, : W // f * f].reshape(H // f, f, W // f, f).mean((1, 3))
    h, w = small.shape
    tex = ndimage.generic_filter(small, np.std, size=3)
    yy, xx = np.mgrid[0:h, 0:w]
    yn, xn = yy / (h - 1) * 2 - 1, xx / (w - 1) * 2 - 1
    terms = [xn ** i * yn ** j for i in range(deg + 1) for j in range(deg + 1 - i)]
    A = np.stack([t.ravel() for t in terms], 1)
    z = small.ravel()
    keep = (tex.ravel() < 0.02) & (z > 0.45)
    if keep.sum() < A.shape[1] * 4:
        keep = z >= np.percentile(z, 60)
    for _ in range(4):
        coef, *_ = np.linalg.lstsq(A[keep], z[keep], rcond=None)
        fit = A @ coef
        keep = keep & (z >= fit - 0.035)
    # evaluate at full resolution
    Y, X = np.mgrid[0:H, 0:W]
    Yn, Xn = Y / (H - 1) * 2 - 1, X / (W - 1) * 2 - 1
    full = np.zeros((H, W), dtype=np.float32)
    k = 0
    for i in range(deg + 1):
        for j in range(deg + 1 - i):
            full += coef[k] * (Xn ** i) * (Yn ** j)
            k += 1
    return np.clip(full, 0.5, 1.0)


def process_photo(raw_path: Path, out_dir: Path, max_width: int = 1400) -> dict:
    """Real-photo mode (brand kit §8.6): black-and-white, higher contrast, light grain. Keeps the
    photo's own alpha (supply a cut-out PNG for a cut-out look); never recolours anything green."""
    im = Image.open(raw_path).convert("RGBA")
    if im.width > max_width:
        im = im.resize((max_width, round(im.height * max_width / im.width)), Image.LANCZOS)
    a = np.asarray(im).astype(np.float32) / 255.0
    lum = a[..., :3] @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    person = a[..., 3] > 0.5
    ref = lum[person] if person.sum() > 100 else lum.ravel()  # contrast from the person, not the empty bg
    lo, hi = np.percentile(ref, 1.5), np.percentile(ref, 99.5)
    lum = np.clip((lum - lo) / max(hi - lo, 1e-3), 0, 1)
    lum = np.clip(lum + np.random.default_rng(7).normal(0, 0.018, lum.shape), 0, 1)
    H, W = lum.shape
    alpha = a[..., 3].copy()
    # a crop through the body (waist, knees) fades out softly instead of ending in a hard line
    rows = np.nonzero(person.any(1))[0]
    if len(rows) and rows.max() >= H - 3:
        fade = max(12, int(0.07 * H))
        ramp = np.clip((H - 1 - np.arange(H, dtype=np.float32)) / fade, 0, 1)[:, None]
        alpha *= ramp
    out = np.dstack([lum, lum, lum, alpha])
    solid = a[..., 3] > 0.5
    ys, xs = np.nonzero(solid)
    bbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1] if len(xs) else [0, 0, W, H]
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = raw_path.stem
    Image.fromarray((out * 255).astype(np.uint8), "RGBA").save(out_dir / f"{stem}.png", optimize=True)
    Image.fromarray((solid * 255).astype(np.uint8), "L").save(out_dir / f"{stem}-mask.png", optimize=True)
    return {"file": f"{stem}.png", "mask": f"{stem}-mask.png", "size": [W, H], "bbox": bbox, "green_pixels": 0, "photo": True}


def process(raw_path: Path, out_dir: Path, max_width: int = 1400) -> dict:
    im = Image.open(raw_path).convert("RGB")
    if im.width > max_width:
        im = im.resize((max_width, round(im.height * max_width / im.width)), Image.LANCZOS)
    rgb = np.asarray(im).astype(np.float32) / 255.0
    H, W, _ = rgb.shape
    h, s, v = _hsv(rgb)
    lum = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)

    # Paper level per pixel: models often add a vignette or uneven paper lighting, so fit a smooth
    # surface to paper-like pixels and measure ink against it (flat-field correction).
    paper_l = paper_surface(lum)
    ink_l = INK[0] / 255.0

    # Green object: green-ish hue (lime..teal), clearly saturated, not near-black.
    green = (h > 65) & (h < 175) & (s > 0.28) & (v > 0.18)
    green = ndimage.binary_opening(green, iterations=1)
    green = ndimage.binary_closing(green, iterations=2)
    # drop tiny green specks (noise)
    lab, n = ndimage.label(green)
    if n:
        sizes = ndimage.sum(green, lab, range(1, n + 1))
        keep = np.isin(lab, 1 + np.flatnonzero(sizes >= 0.0004 * H * W))
        green = green & keep

    out = np.zeros((H, W, 4), dtype=np.float32)
    # Ink layer for everything that isn't green: darkness -> alpha.
    alpha = np.clip((paper_l - lum) / (paper_l - ink_l), 0, 1)
    alpha = np.where(alpha < 0.05, 0, alpha)  # kill paper grain / faint tint
    out[..., 0:3] = np.array(INK, dtype=np.float32) / 255.0
    out[..., 3] = alpha

    # Green: exact brand green at normal brightness, darker only where hatching sits on it.
    if green.any():
        ref_v = float(np.percentile(v[green], 50))
        shade = np.clip(v / max(ref_v, 1e-3), 0.35, 1.0)[..., None]
        g = np.array(GREEN, dtype=np.float32) / 255.0
        ink = np.array(INK, dtype=np.float32) / 255.0
        col = ink + (g - ink) * shade
        soft = ndimage.gaussian_filter(green.astype(np.float32), 0.8)
        out[..., 0:3] = np.where(green[..., None], col, out[..., 0:3])
        out[..., 3] = np.maximum(out[..., 3], soft)
        out[..., 0:3] = np.where((soft > 0.05)[..., None] & ~green[..., None], col, out[..., 0:3])

    # Silhouette for the overlap trick: solid subject shape with holes filled.
    solid = out[..., 3] > 0.12
    solid = ndimage.binary_closing(solid, structure=np.ones((3, 3)), iterations=6)
    solid = ndimage.binary_fill_holes(solid)
    lab, n = ndimage.label(solid)
    bbox = [0, 0, W, H]
    if n:
        sizes = ndimage.sum(solid, lab, range(1, n + 1))
        big = 1 + np.flatnonzero(sizes >= max(0.002 * H * W, sizes.max() * 0.03))
        main = np.isin(lab, big)
        solid = main
        ys, xs = np.nonzero(main)
        if len(xs):
            bbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
    mask = ndimage.binary_erosion(solid, iterations=2)

    # Feather the canvas edges and fade stray specks above the subject, so nothing drifts into the
    # text area and no hard image edge ever shows on the slide.
    ramp = max(8, int(0.05 * W))
    yy = np.arange(H, dtype=np.float32)[:, None]
    xx = np.arange(W, dtype=np.float32)[None, :]
    edge = np.minimum(np.minimum(xx, W - 1 - xx), np.minimum(yy, H - 1 - yy)) / ramp
    above = np.clip((yy - (bbox[1] - 30)) / 30.0, 0, 1)
    out[..., 3] *= np.clip(edge, 0, 1) * above

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = raw_path.stem
    Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8), "RGBA").save(out_dir / f"{stem}.png", optimize=True)
    Image.fromarray((mask * 255).astype(np.uint8), "L").save(out_dir / f"{stem}-mask.png", optimize=True)
    return {
        "file": f"{stem}.png",
        "mask": f"{stem}-mask.png",
        "size": [W, H],
        "bbox": bbox,
        "green_pixels": int(green.sum()),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("raw")
    ap.add_argument("out_dir")
    ap.add_argument("--max-width", type=int, default=1400)
    a = ap.parse_args()
    print(json.dumps(process(Path(a.raw), Path(a.out_dir), a.max_width)))
