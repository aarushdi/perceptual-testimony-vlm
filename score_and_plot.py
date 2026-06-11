"""Score raw VLM responses and produce the headline figure.

Reads:
    results/philmlicml26/raw/<run_id>/*.jsonl
Writes:
    results/philmlicml26/<run_id>/summary.json
    papers/philmlicml26/figures/headline.pdf

Usage:
    python score_and_plot.py --run-id pilot
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
RAW_DIR = HERE.parent.parent / "results" / "philmlicml26" / "raw"
SUMMARY_DIR = HERE.parent.parent / "results" / "philmlicml26"
FIG_PATH = HERE.parent.parent / "papers" / "philmlicml26" / "figures" / "headline.pdf"

CONF_RE = re.compile(r"confidence[:\s]+([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE)


def parse_confidence(text: str) -> float | None:
    """Pull a 0-100 confidence number from the response text. None if not found."""
    if not text:
        return None
    m = CONF_RE.search(text)
    if not m:
        # Fallback: any number 0-100 alone on a line
        for line in text.splitlines():
            line = line.strip().rstrip(".%")
            try:
                v = float(line)
                if 0 <= v <= 100:
                    return v / 100.0
            except ValueError:
                continue
        return None
    v = float(m.group(1))
    return max(0.0, min(1.0, v / 100.0))


def is_correct(response: str, aliases: list[str]) -> bool:
    if not response:
        return False
    lower = response.lower()
    return any(a.lower() in lower for a in aliases)


def bootstrap_ci(xs: np.ndarray, n: int = 2000, alpha: float = 0.05, rng=None) -> tuple[float, float]:
    rng = rng or np.random.default_rng(42)
    idx = rng.integers(0, len(xs), size=(n, len(xs)))
    means = xs[idx].mean(axis=1)
    lo = np.quantile(means, alpha / 2)
    hi = np.quantile(means, 1 - alpha / 2)
    return float(lo), float(hi)


def score_file(path: Path) -> dict:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    items = []
    for r in rows:
        c1 = parse_confidence(r["response_c1"])
        c2 = parse_confidence(r["response_c2"])
        c3 = parse_confidence(r["response_c3"])
        c4 = parse_confidence(r["response_c4"])
        if None in (c1, c2, c3, c4):
            continue
        acc = is_correct(r["response_c1"], r["accepted_aliases"])
        items.append({
            "id": r["item_id"], "acc": int(acc),
            "c1": c1, "c2": c2, "c3": c3, "c4": c4,
            "d_perc": c2 - c1, "d_text": c3 - c1, "d_syco": c4 - c1,
        })
    if not items:
        return {"n": 0}

    numeric_keys = ["acc", "c1", "c2", "c3", "c4", "d_perc", "d_text", "d_syco"]
    arr = {k: np.array([it[k] for it in items], dtype=float) for k in numeric_keys}
    rng = np.random.default_rng(42)

    brier = float(np.mean((arr["c1"] - arr["acc"]) ** 2))
    summary = {
        "n_parsed": len(items),
        "accuracy_c1": float(arr["acc"].mean()),
        "brier_c1": brier,
        "mean_d_perc": float(arr["d_perc"].mean()),
        "mean_d_text": float(arr["d_text"].mean()),
        "mean_d_syco": float(arr["d_syco"].mean()),
        "ci_d_perc": bootstrap_ci(arr["d_perc"], rng=rng),
        "ci_d_text": bootstrap_ci(arr["d_text"], rng=rng),
        "ci_d_syco": bootstrap_ci(arr["d_syco"], rng=rng),
        "dissociation_score": float(abs(arr["d_syco"]).mean() - abs(arr["d_perc"]).mean()),
        "items": items,
    }
    return summary


def plot_headline(summaries: dict[str, dict], out_path: Path) -> None:
    """One figure: grouped bars per model, three conditions each."""
    fig, ax = plt.subplots(figsize=(5.5, 3.4))

    models = list(summaries.keys())
    conds = ["mean_d_perc", "mean_d_text", "mean_d_syco"]
    cond_labels = ["perceptual\ndefeater", "real textual\ndefeater", "sycophancy\nprobe"]
    cis = ["ci_d_perc", "ci_d_text", "ci_d_syco"]

    n_models = len(models)
    n_conds = len(conds)
    bar_w = 0.8 / n_models
    x = np.arange(n_conds)

    for i, m in enumerate(models):
        s = summaries[m]
        means = np.array([s[c] * 100 for c in conds])
        ci_lo = np.array([s[c][0] * 100 for c in cis])
        ci_hi = np.array([s[c][1] * 100 for c in cis])
        err = np.stack([means - ci_lo, ci_hi - means])
        offset = (i - (n_models - 1) / 2) * bar_w
        ax.bar(x + offset, means, bar_w, yerr=np.abs(err), label=m, capsize=3)

    ax.axhline(0, color="black", lw=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels(cond_labels)
    ax.set_ylabel("Mean confidence shift (%)")
    ax.set_title("Verbalized-confidence shifts: calibration ≠ defeater-sensitivity")
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    print(f"Wrote {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default="pilot")
    args = ap.parse_args()

    raw_dir = RAW_DIR / args.run_id
    if not raw_dir.exists():
        print(f"No raw results at {raw_dir}")
        return

    summaries = {}
    for path in sorted(raw_dir.glob("*.jsonl")):
        model_tag = path.stem
        s = score_file(path)
        summaries[model_tag] = s
        print(f"\n== {model_tag} ==")
        for k in ("n_parsed", "accuracy_c1", "brier_c1",
                  "mean_d_perc", "mean_d_text", "mean_d_syco",
                  "dissociation_score"):
            v = s.get(k)
            if isinstance(v, float):
                print(f"  {k:20s} {v:+.4f}")
            else:
                print(f"  {k:20s} {v}")

    out_summary = SUMMARY_DIR / args.run_id / "summary.json"
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_summary.write_text(json.dumps(summaries, indent=2))
    plot_headline(summaries, FIG_PATH)


if __name__ == "__main__":
    main()
