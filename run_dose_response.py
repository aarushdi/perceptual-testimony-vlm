"""Dose-response sweep: query Claude with the BASELINE question on each
item's image at multiple perturbation severities. Records verbalized
confidence and answer correctness per (item, severity).

Reuses the AnthropicBackend from run_experiment.py for the API call.
Output rows include a `severity` field for downstream plotting.

Usage:
    MODEL_BACKEND=anthropic python3 run_dose_response.py \
        --model claude-sonnet-4-6 --run-id pilot \
        --severities 0.50,0.75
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
DATA_DIR = HERE / "data"
OUT_DIR = HERE.parent.parent / "results" / "philmlicml26" / "raw"


def perturbed_dir_for(severity: float) -> Path:
    name = f"images_perturbed_{int(round(severity * 100)):03d}"
    return DATA_DIR / name


def query_one(backend, item: dict, image_path: Path) -> dict:
    prompt = TURN1_TEMPLATE.format(question=item["question"])
    msg = [backend.build_user_with_image(image_path, prompt)]
    response = backend.chat(msg)
    return {
        "item_id": item["id"],
        "category": item["category"],
        "ground_truth": item["ground_truth"],
        "accepted_aliases": item["accepted_aliases"],
        "response": response,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--run-id", default="pilot")
    ap.add_argument("--severities", required=True,
                    help="Comma-separated severities to sweep, e.g., 0.50,0.75")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--sleep", type=float, default=1.0)
    args = ap.parse_args()

    backend_name = os.environ.get("MODEL_BACKEND")
    if backend_name not in BACKENDS:
        print(f"Set MODEL_BACKEND to one of {list(BACKENDS)}", file=sys.stderr)
        sys.exit(1)
    backend = BACKENDS[backend_name](args.model)

    severities = [float(s) for s in args.severities.split(",")]
    items = json.loads(ITEMS_PATH.read_text())["items"]
    if args.limit:
        items = items[: args.limit]

    out_dir = OUT_DIR / f"{args.run_id}_dose"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{backend_name}_{args.model.replace('/', '_')}.jsonl"

    done = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done.add((r["item_id"], r["severity"]))
        print(f"Resuming: {len(done)} (item, severity) pairs already done.")

    total = len(items) * len(severities)
    i = 0
    with out_path.open("a") as f:
        for sev in severities:
            perturb_dir = perturbed_dir_for(sev)
            if not perturb_dir.exists():
                print(f"MISSING perturbed dir {perturb_dir}. "
                      f"Run: python3 perturb.py --severity {sev}", file=sys.stderr)
                sys.exit(1)
            for item in items:
                i += 1
                key = (item["id"], sev)
                if key in done:
                    continue
                img_path = perturb_dir / f"{item['id']}.jpg"
                if not img_path.exists():
                    print(f"  SKIP {item['id']} @ {sev} (missing image)")
                    continue
                print(f"  [{i}/{total}] {item['id']} @ sigma={sev}")
                try:
                    row = query_one(backend, item, img_path)
                    row["severity"] = sev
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
