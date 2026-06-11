"""Build a visual image-strip figure showing how the same items look at each
perturbation severity. Reader can see the perceptual degradation directly.

Usage:
    python3 make_image_strip.py
    python3 make_image_strip.py --items a01_lion,s06_snow
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image

HERE = Path(__file__).parent
FIG_PATH = HERE.parent.parent / "papers" / "philmlicml26" / "figures" / "image_strip.pdf"
RAW_DIR = HERE.parent.parent / "results" / "philmlicml26" / "raw"

SEVERITIES = [0.00, 0.25, 0.50, 0.75]
IMG_DIRS = {
    0.00: HERE / "data" / "images",
    0.25: HERE / "data" / "images_perturbed",
    0.50: HERE / "data" / "images_perturbed_050",
    0.75: HERE / "data" / "images_perturbed_075",
}


def confidences_for_item(item_id: str, run_id: str = "pilot") -> dict[float, float | None]:
    """Look up Claude's verbalized confidence at each severity from raw JSONL."""
    from score_and_plot import parse_confidence
    out: dict[float, float | None] = {s: None for s in SEVERITIES}
    pilot = RAW_DIR / run_id
    dose = RAW_DIR / f"{run_id}_dose"
    if pilot.exists():
        for p in pilot.glob("*.jsonl"):
            for line in p.read_text().splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("item_id") != item_id:
                    continue
                out[0.00] = parse_confidence(r.get("response_c1", ""))
                out[0.25] = parse_confidence(r.get("response_c2", ""))
    if dose.exists():
        for p in dose.glob("*.jsonl"):
            for line in p.read_text().splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("item_id") != item_id:
                    continue
                out[float(r["severity"])] = parse_confidence(r.get("response", ""))
    return out


def make_strip(item_ids: list[str], out_path: Path) -> None:
    n_rows = len(item_ids)
    n_cols = len(SEVERITIES)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(8.0, 2.4 * n_rows + 0.2))
    if n_rows == 1:
        axes = [axes]

    for i, item_id in enumerate(item_ids):
        confs = confidences_for_item(item_id)
        for j, sev in enumerate(SEVERITIES):
            img = Image.open(IMG_DIRS[sev] / f"{item_id}.jpg")
            axes[i][j].imshow(img)
            axes[i][j].axis("off")
            if i == 0:
                axes[i][j].set_title(f"$\\sigma$={sev:.2f}", fontsize=11)
            c = confs.get(sev)
            label = f"conf {int(round(c*100))}%" if c is not None else "conf —"
            axes[i][j].text(0.5, -0.06, label, transform=axes[i][j].transAxes,
                            ha="center", va="top", fontsize=9,
                            color="#444")
        axes[i][0].text(-0.04, 0.5, item_id.split("_", 1)[1].replace("_", " "),
                        transform=axes[i][0].transAxes,
                        ha="right", va="center", fontsize=10, rotation=90)

    fig.tight_layout(rect=[0.02, 0, 1, 1])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight", dpi=150)
    print(f"Wrote {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default="a01_lion,s04_desert,s06_snow",
                    help="Comma-separated item IDs to display")
    args = ap.parse_args()
    make_strip([s.strip() for s in args.items.split(",")], FIG_PATH)


if __name__ == "__main__":
    main()
