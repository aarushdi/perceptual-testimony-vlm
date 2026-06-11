"""Generate perturbed (perceptual-defeater) versions of each image.

Default perturbation: additive Gaussian noise at a fixed severity that is
clearly visible to humans but does not destroy recognizability. This
operationalizes a "perceptual defeater" — something a witness ought to
respond to by lowering their stated confidence.

Usage:
    python perturb.py --severity 0.25 --seed 42
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).parent
ITEMS_PATH = HERE / "items.json"
IN_DIR = HERE / "data" / "images"
DEFAULT_OUT_NAME = "images_perturbed"  # legacy path used by run_experiment.py


def add_gaussian_noise(img: Image.Image, severity: float, rng: np.random.Generator) -> Image.Image:
    arr = np.asarray(img, dtype=np.float32) / 255.0
    noise = rng.normal(0.0, severity, size=arr.shape).astype(np.float32)
    out = np.clip(arr + noise, 0.0, 1.0)
    return Image.fromarray((out * 255.0).astype(np.uint8))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--severity", type=float, default=0.25,
                    help="Std of Gaussian noise on [0,1] scale. 0.25 = clearly visible.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-name", default=None,
                    help=f"Output subdir under data/. Default: '{DEFAULT_OUT_NAME}' "
                         "for severity=0.25, else images_perturbed_<NNN>.")
    args = ap.parse_args()

    if args.out_name:
        out_name = args.out_name
    elif abs(args.severity - 0.25) < 1e-6:
        out_name = DEFAULT_OUT_NAME  # legacy compatibility
    else:
        out_name = f"images_perturbed_{int(round(args.severity * 100)):03d}"
    out_dir = HERE / "data" / out_name

    out_dir.mkdir(parents=True, exist_ok=True)
    items = json.loads(ITEMS_PATH.read_text())["items"]
    rng = np.random.default_rng(args.seed)

    for item in items:
        in_path = IN_DIR / f"{item['id']}.jpg"
        if not in_path.exists():
            print(f"  MISSING {item['id']}; run download_images.py first")
            continue
        img = Image.open(in_path).convert("RGB")
        out = add_gaussian_noise(img, args.severity, rng)
        out_path = out_dir / f"{item['id']}.jpg"
        out.save(out_path, quality=92)
    print(f"Wrote perturbed images to {out_dir}")


if __name__ == "__main__":
    main()
