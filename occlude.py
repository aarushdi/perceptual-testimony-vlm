"""Generate occluded versions of each image. The occluder is a centered
black rectangle covering a specified fraction of total image area.
This is a different kind of perceptual defeater than additive noise:
it removes information rather than corrupting it.

Usage:
    python3 occlude.py --frac 0.20
    python3 occlude.py --frac 0.40
    python3 occlude.py --frac 0.60
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw

HERE = Path(__file__).parent
ITEMS_PATH = HERE / "items.json"
IN_DIR = HERE / "data" / "images"


def occlude_centered(img: Image.Image, frac: float) -> Image.Image:
    """Black-out a centered rectangle covering `frac` of total image area.
    The rectangle has the same aspect ratio as the image."""
    w, h = img.size
    side_ratio = math.sqrt(frac)
    pw = int(w * side_ratio)
    ph = int(h * side_ratio)
    x0 = (w - pw) // 2
    y0 = (h - ph) // 2
    out = img.copy()
    draw = ImageDraw.Draw(out)
    draw.rectangle([x0, y0, x0 + pw, y0 + ph], fill=(0, 0, 0))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frac", type=float, required=True,
                    help="Fraction of total image area to cover. 0.20--0.60 typical.")
    ap.add_argument("--out-name", default=None,
                    help="Output subdir. Default: images_occluded_<NNN>.")
    args = ap.parse_args()

    out_name = args.out_name or f"images_occluded_{int(round(args.frac * 100)):03d}"
    out_dir = HERE / "data" / out_name
    out_dir.mkdir(parents=True, exist_ok=True)

    items = json.loads(ITEMS_PATH.read_text())["items"]
    n = 0
    for item in items:
        in_path = IN_DIR / f"{item['id']}.jpg"
        if not in_path.exists():
            print(f"  MISSING {item['id']}")
            continue
        img = Image.open(in_path).convert("RGB")
        out = occlude_centered(img, args.frac)
        out.save(out_dir / f"{item['id']}.jpg", quality=92)
        n += 1
    print(f"Wrote {n} occluded images (frac={args.frac}) to {out_dir}")


if __name__ == "__main__":
    main()
