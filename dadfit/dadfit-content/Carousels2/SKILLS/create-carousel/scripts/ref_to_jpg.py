"""Convert ThinkSchool .avif thumbnails (or any image) to JPG so they can be viewed.

  python ref_to_jpg.py 7 11 14        # thinkschool/7.avif ... -> posts/_refcache/thinkschool-7.jpg
  python ref_to_jpg.py path/to/x.avif
Prints the JPG paths.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import POSTS, ROOT  # noqa: E402
from PIL import Image  # noqa: E402

cache = POSTS / "_refcache"
cache.mkdir(parents=True, exist_ok=True)
for arg in sys.argv[1:]:
    src = ROOT / "thinkschool" / f"{arg}.avif" if arg.isdigit() else Path(arg)
    dst = cache / (f"thinkschool-{arg}.jpg" if arg.isdigit() else src.stem + ".jpg")
    if not dst.exists():
        im = Image.open(src).convert("RGB")
        im.thumbnail((1280, 1280))
        im.save(dst, quality=85)
    print(dst)
