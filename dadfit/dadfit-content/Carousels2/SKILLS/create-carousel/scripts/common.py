"""Shared paths, config and small helpers for the create-carousel skill."""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

SKILL_DIR = Path(__file__).resolve().parents[1]
ROOT = SKILL_DIR.parents[1]  # .../Carousels2
POSTS = ROOT / "posts"
ASSETS = SKILL_DIR / "assets"
CAST_DIR = ASSETS / "cast"
DAD_REF = CAST_DIR / "dad.png"
STYLE_BLOCK_FILE = ASSETS / "style_block.txt"
VENV_PY = ROOT / ".venv" / "bin" / "python"
COST_LOG = POSTS / "cost-log.csv"

PAPER = (0xF2, 0xEF, 0xE8)
PAPER_DEEP = (0xE7, 0xE2, 0xD8)
INK = (0x14, 0x14, 0x14)
GREEN = (0x34, 0xC3, 0x63)


def load_config() -> dict:
    return json.loads((SKILL_DIR / "config.json").read_text())


def load_env() -> None:
    """Read Carousels2/.env into os.environ without printing anything."""
    env = ROOT / ".env"
    if not env.exists():
        return
    for line in env.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def carousel_dir(name: str) -> Path:
    """Accept a folder name (N001-myth-...), a number (1 / 001) or a path."""
    p = Path(name)
    if p.is_absolute() and p.exists():
        return p
    if (POSTS / name).exists():
        return POSTS / name
    m = re.fullmatch(r"N?0*(\d+)", name.strip())
    if m:
        for d in sorted(POSTS.glob("N*")):
            if d.is_dir() and re.match(rf"N0*{int(m.group(1))}-", d.name):
                return d
    raise SystemExit(f"Carousel not found: {name}")


def list_carousels() -> list[Path]:
    if not POSTS.exists():
        return []
    return sorted(
        (d for d in POSTS.iterdir() if d.is_dir() and re.match(r"N\d+-", d.name)),
        key=lambda d: d.name,
    )


def read_json(path: Path, default=None):
    if not path.exists():
        return default
    return json.loads(path.read_text())


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def manifest_path(cdir: Path) -> Path:
    return cdir / "images" / "manifest.json"


def load_manifest(cdir: Path) -> dict:
    return read_json(manifest_path(cdir), {"slides": {}})


def save_manifest(cdir: Path, m: dict) -> None:
    write_json(manifest_path(cdir), m)
