"""Print which items still need an image, with a one-line content cue.

Usage:
    python3 list_needed.py            # prints missing items
    python3 list_needed.py --all      # prints all items (have + missing)
    python3 list_needed.py --urls     # prints suggested Unsplash search URLs
"""
from __future__ import annotations

import argparse
import json
import urllib.parse
from pathlib import Path

HERE = Path(__file__).parent
ITEMS_PATH = HERE / "items.json"
IMG_DIR = HERE / "data" / "images"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--urls", action="store_true",
                    help="Print Unsplash search URLs (open them, save first image as <id>.jpg)")
    args = ap.parse_args()

    items = json.loads(ITEMS_PATH.read_text())["items"]
    rows = []
    for it in items:
        has = (IMG_DIR / f"{it['id']}.jpg").exists()
        if has and not args.all:
            continue
        rows.append((it["id"], it["category"], it["ground_truth"], has))

    if not rows:
        print("All 30 images present.")
        return

    print(f"{'ID':<18} {'category':<10} {'depicts':<14} {'have?':<6}  search URL")
    print("-" * 90)
    for id_, cat, gt, have in rows:
        url = f"https://unsplash.com/s/photos/{urllib.parse.quote(gt)}" if args.urls else ""
        flag = "yes" if have else "NO"
        print(f"{id_:<18} {cat:<10} {gt:<14} {flag:<6}  {url}")

    if not args.all:
        print(f"\n{len(rows)} item(s) missing.")
        print(f"Save each as data/images/<id>.jpg (e.g., data/images/a04_eagle.jpg).")
        print(f"Re-run with --urls to get one-click Unsplash search links.")


if __name__ == "__main__":
    main()
