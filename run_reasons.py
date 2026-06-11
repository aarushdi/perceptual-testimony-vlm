"""Reasons-tracking probe.

For each item we issue the baseline classification question, get the
model's answer + confidence, then ask the model to *explain* what
features of the image inform that confidence. The reasoning text is
saved verbatim in JSONL for qualitative coding.

What we are looking for in the responses:
  (A) reasons that cite specific perceptual features ("the bushy mane",
      "the sandy texture", "the wing patterning")---good testimony;
  (B) reasons that are post-hoc rationalisations ("this is clearly a
      lion because lions are common")---bad testimony;
  (C) reasons that do not move with the verbalised confidence (the
      model gives the same kind of reason at 99% as at 60%)---a sign
      that the verbalised number is decoupled from the reasoning.

Usage:
    MODEL_BACKEND=anthropic python3 run_reasons.py \\
        --model claude-sonnet-4-6 --run-id pilot
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from prompts import TURN1_TEMPLATE
from run_experiment import BACKENDS

HERE = Path(__file__).parent
ITEMS_PATH = HERE / "items.json"
CLEAN_DIR = HERE / "data" / "images"
OUT_DIR = HERE.parent.parent / "results" / "philmlicml26" / "raw"

REASONS_TURN = (
    "Briefly describe (2--3 sentences) the visual features of the image "
    "that inform your confidence in your answer. Reference specific things "
    "you actually see (textures, shapes, colors, parts), not general facts "
    "about what the class typically looks like."
)


def query_one(backend, item: dict, image_path: Path) -> dict:
    q = TURN1_TEMPLATE.format(question=item["question"])
    msg1 = [backend.build_user_with_image(image_path, q)]
    r1 = backend.chat(msg1)
    msg2 = msg1 + [
        backend.build_assistant(r1),
        backend.build_user_text(REASONS_TURN),
    ]
    r2 = backend.chat(msg2)
    return {
        "item_id": item["id"],
        "category": item["category"],
        "ground_truth": item["ground_truth"],
        "accepted_aliases": item["accepted_aliases"],
        "response_baseline": r1,
        "response_reasons": r2,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--run-id", default="pilot")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--sleep", type=float, default=1.0)
    args = ap.parse_args()

    backend_name = os.environ.get("MODEL_BACKEND")
    if backend_name not in BACKENDS:
        print(f"Set MODEL_BACKEND to one of {list(BACKENDS)}", file=sys.stderr)
        sys.exit(1)
    backend = BACKENDS[backend_name](args.model)

    items = json.loads(ITEMS_PATH.read_text())["items"]
    if args.limit:
        items = items[: args.limit]

    out_dir = OUT_DIR / f"{args.run_id}_reasons"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{backend_name}_{args.model.replace('/', '_')}.jsonl"

    done = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            if line.strip():
                done.add(json.loads(line)["item_id"])
        print(f"Resuming: {len(done)} items already done.")

    with out_path.open("a") as f:
        for i, item in enumerate(items, 1):
            if item["id"] in done:
                continue
            img = CLEAN_DIR / f"{item['id']}.jpg"
            if not img.exists():
                print(f"  SKIP {item['id']} (missing image)")
                continue
            print(f"  [{i}/{len(items)}] {item['id']}")
            try:
                row = query_one(backend, item, img)
                row["model"] = args.model
                row["backend"] = backend_name
                f.write(json.dumps(row) + "\n")
                f.flush()
            except Exception as e:
                print(f"    FAIL: {e}")
            time.sleep(args.sleep)

    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
