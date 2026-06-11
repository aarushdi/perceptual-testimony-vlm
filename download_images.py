"""Download images for each item via the Wikipedia REST API.

For each item we look up the article whose title is the item's
`ground_truth` (case-insensitive; the API resolves redirects) and grab the
article's lead image (`prop=pageimages`). The returned URL is always a
real, currently-served Wikimedia file — no guessing of hash directories,
no /thumb/ rejection issues.

Optional per-item override: add `"wiki_topic": "Cup_and_saucer"` to any
item in items.json to use a different Wikipedia article.

Usage:
    python3 download_images.py                    # fetch everything missing
    python3 download_images.py --only a06_frog    # one item
    python3 download_images.py --force            # re-fetch even if present
"""
from __future__ import annotations

import argparse
import io
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from PIL import Image

HERE = Path(__file__).parent
ITEMS_PATH = HERE / "items.json"
OUT_DIR = HERE / "data" / "images"

USER_AGENT = (
    "philmlicml26-research/0.1 "
    "(https://aarushdi.github.io/; mailto:aarushdi@gmail.com)"
)
API = "https://en.wikipedia.org/w/api.php"


def get_lead_image_url(topic: str, width: int = 800) -> str | None:
    """Query Wikipedia pageimages API for the article's lead image."""
    params = {
        "action": "query",
        "prop": "pageimages",
        "format": "json",
        "piprop": "thumbnail",
        "pithumbsize": str(width),
        "titles": topic,
        "redirects": "1",
    }
    url = f"{API}?{urllib.parse.urlencode(params)}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read())
    pages = data.get("query", {}).get("pages", {})
    for page in pages.values():
        src = page.get("thumbnail", {}).get("source")
        if src:
            return src
    return None


def fetch_image(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read()


def save_as_jpeg(raw: bytes, out_path: Path) -> None:
    """Decode any image format and save as JPEG with .jpg extension."""
    img = Image.open(io.BytesIO(raw))
    if img.mode != "RGB":
        img = img.convert("RGB")
    img.save(out_path, "JPEG", quality=92)


def process_one(item: dict, force: bool = False) -> str:
    out_path = OUT_DIR / f"{item['id']}.jpg"
    if out_path.exists() and out_path.stat().st_size > 0 and not force:
        return "skip"
    topic = item.get("wiki_topic", item["ground_truth"]).capitalize()
    try:
        url = get_lead_image_url(topic)
    except Exception as e:
        return f"fail:API error ({type(e).__name__}: {e})"
    if url is None:
        return f"fail:no lead image for article '{topic}'"
    try:
        raw = fetch_image(url)
        save_as_jpeg(raw, out_path)
        return f"ok:{topic}"
    except Exception as e:
        return f"fail:download error ({type(e).__name__}: {e})"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--sleep", type=float, default=1.0)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    items = json.loads(ITEMS_PATH.read_text())["items"]
    if args.only:
        items = [it for it in items if it["id"] == args.only]
        if not items:
            print(f"No item with id={args.only}", file=sys.stderr); sys.exit(1)

    counts = {"ok": 0, "skip": 0, "fail": 0}
    for item in items:
        result = process_one(item, force=args.force)
        if result == "skip":
            print(f"  skip  {item['id']}")
            counts["skip"] += 1
        elif result.startswith("ok:"):
            topic = result[3:]
            print(f"  ok    {item['id']:<18} ← Wikipedia:{topic}")
            counts["ok"] += 1
        else:
            print(f"  FAIL  {item['id']}: {result[5:]}")
            counts["fail"] += 1
        time.sleep(args.sleep)

    print(f"\nDone. ok={counts['ok']} skip={counts['skip']} fail={counts['fail']}")
    if counts["fail"] > 0:
        print(
            "\nFor failed items, add a `wiki_topic` field to items.json with a\n"
            "better Wikipedia article title (e.g., \"wiki_topic\": \"Snowfall\")."
        )


if __name__ == "__main__":
    main()
