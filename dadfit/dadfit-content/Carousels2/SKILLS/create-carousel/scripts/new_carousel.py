"""Create the folder for a new carousel with the next running number.

  python new_carousel.py --type MYTH --slug desk-dads-gym
  -> posts/N001-myth-desk-dads-gym/  (prints the folder name and number as JSON)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import POSTS, list_carousels, load_config  # noqa: E402

TYPES = ["MYTH", "MISTAKES", "HOW-TO", "RULES", "LIST", "SCIENCE", "STORY", "SWAP", "PLAN", "TRUTH", "ESSAY", "ALERT"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--type", required=True, choices=TYPES)
    ap.add_argument("--slug", required=True, help="2-5 words, e.g. desk-dads-gym")
    a = ap.parse_args()
    slug = re.sub(r"[^a-z0-9]+", "-", a.slug.lower()).strip("-")[:48]
    nums = [int(m.group(1)) for d in list_carousels() if (m := re.match(r"N(\d+)-", d.name))]
    n = max(nums) + 1 if nums else load_config()["start_number"]
    folder = f"N{n:03d}-{a.type.lower()}-{slug}"
    d = POSTS / folder
    (d / "images" / "raw").mkdir(parents=True, exist_ok=True)
    (d / "images" / "final").mkdir(parents=True, exist_ok=True)
    print(json.dumps({"folder": folder, "number": n, "path": str(d)}))


if __name__ == "__main__":
    main()
