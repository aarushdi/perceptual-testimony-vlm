"""Plot occlusion dose-response. Mirrors plot_dose_response.py but
x-axis is occlusion fraction. Includes the clean baseline (frac=0) by
borrowing from the pilot run's C1 responses.

Usage:
    python3 plot_occlusion.py --run-id pilot
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from score_and_plot import parse_confidence, is_correct, bootstrap_ci

HERE = Path(__file__).parent
RAW_DIR = HERE.parent.parent / "results" / "philmlicml26" / "raw"
FIG_PATH = HERE.parent.parent / "papers" / "philmlicml26" / "figures" / "occlusion.pdf"
SUMMARY_DIR = HERE.parent.parent / "results" / "philmlicml26"


def baseline_from_pilot(pilot_path: Path) -> list[dict]:
    rows = [json.loads(l) for l in pilot_path.read_text().splitlines() if l.strip()]
    out = []
    for r in rows:
        conf = parse_confidence(r["response_c1"])
        if conf is None:
            continue
        out.append({"conf": conf,
                    "acc": int(is_correct(r["response_c1"], r["accepted_aliases"]))})
    return out


def points_from_occlusion(occl_path: Path) -> dict[float, list[dict]]:
    rows = [json.loads(l) for l in occl_path.read_text().splitlines() if l.strip()]
    out: dict[float, list[dict]] = {}
    for r in rows:
        conf = parse_confidence(r["response"])
        if conf is None:
            continue
        out.setdefault(r["occlusion_frac"], []).append({
            "conf": conf,
            "acc": int(is_correct(r["response"], r["accepted_aliases"])),
        })
    return out


def summarize(by_frac: dict[float, list[dict]]) -> list[dict]:
    rng = np.random.default_rng(42)
    out = []
    for frac in sorted(by_frac):
        items = by_frac[frac]
        confs = np.array([it["conf"] for it in items])
        accs = np.array([it["acc"] for it in items], dtype=float)
        out.append({
            "frac": frac, "n": len(items),
            "mean_conf": float(confs.mean()), "ci_conf": bootstrap_ci(confs, rng=rng),
            "mean_acc":  float(accs.mean()),  "ci_acc":  bootstrap_ci(accs,  rng=rng),
        })
    return out


def plot(summary: list[dict], out_path: Path) -> None:
    f = np.array([s["frac"] for s in summary])
    conf = np.array([s["mean_conf"] * 100 for s in summary])
    conf_lo = np.array([s["ci_conf"][0] * 100 for s in summary])
    conf_hi = np.array([s["ci_conf"][1] * 100 for s in summary])
    acc = np.array([s["mean_acc"] * 100 for s in summary])
    acc_lo = np.array([s["ci_acc"][0] * 100 for s in summary])
    acc_hi = np.array([s["ci_acc"][1] * 100 for s in summary])

    fig, ax = plt.subplots(figsize=(5.0, 3.4))
    ax.plot(f, conf, "-o", color="#2c7fb8", label="Verbalized confidence")
    ax.fill_between(f, conf_lo, conf_hi, color="#2c7fb8", alpha=0.18)
    ax.plot(f, acc, "--s", color="#d95f0e", label="Accuracy")
    ax.fill_between(f, acc_lo, acc_hi, color="#d95f0e", alpha=0.18)
    ax.set_xlabel("Central occlusion (fraction of image area)")
    ax.set_ylabel("Percent")
    ax.set_ylim(0, 100)
    ax.set_xticks(f)
    ax.legend(loc="lower left", fontsize=9, frameon=False)
    ax.grid(alpha=0.3)
    ax.set_title("Occlusion as a perceptual defeater")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    print(f"Wrote {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default="pilot")
    args = ap.parse_args()

    pilot_dir = RAW_DIR / args.run_id
    occl_dir = RAW_DIR / f"{args.run_id}_occlusion"

    combined: dict[float, list[dict]] = {}
    pilot_files = sorted(pilot_dir.glob("*.jsonl")) if pilot_dir.exists() else []
    occl_files = sorted(occl_dir.glob("*.jsonl")) if occl_dir.exists() else []

    if pilot_files:
        combined[0.0] = baseline_from_pilot(pilot_files[0])
    for p in occl_files:
        for frac, items in points_from_occlusion(p).items():
            combined.setdefault(frac, []).extend(items)

    if not combined:
        print("No data."); return
    summary = summarize(combined)
    for s in summary:
        print(f"  frac={s['frac']:.2f}  n={s['n']}  "
              f"acc={s['mean_acc']*100:5.1f}%  conf={s['mean_conf']*100:5.1f}%")

    out_summary = SUMMARY_DIR / f"{args.run_id}_occlusion" / "summary.json"
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_summary.write_text(json.dumps(summary, indent=2))
    plot(summary, FIG_PATH)


if __name__ == "__main__":
    main()
