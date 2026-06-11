"""Headline dose-response figure: accuracy and verbalized confidence as
a function of perturbation severity.

Combines:
    σ=0.00 → from C1 (clean baseline) in pilot raw JSONL
    σ=0.25 → from C2 (perceptual defeater) in pilot raw JSONL
    σ=0.50 → from dose JSONL
    σ=0.75 → from dose JSONL

Outputs:
    papers/philmlicml26/figures/dose_response.pdf
    results/philmlicml26/<run_id>_dose/summary.json

Usage:
    python3 plot_dose_response.py --run-id pilot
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
FIG_PATH = HERE.parent.parent / "papers" / "philmlicml26" / "figures" / "dose_response.pdf"
SUMMARY_DIR = HERE.parent.parent / "results" / "philmlicml26"


def points_from_pilot(pilot_path: Path) -> dict[float, list[dict]]:
    """Extract σ=0 from response_c1 and σ=0.25 from response_c2."""
    rows = [json.loads(l) for l in pilot_path.read_text().splitlines() if l.strip()]
    out = {0.00: [], 0.25: []}
    for r in rows:
        for sev, key in [(0.00, "response_c1"), (0.25, "response_c2")]:
            conf = parse_confidence(r[key])
            if conf is None:
                continue
            out[sev].append({
                "item_id": r["item_id"],
                "severity": sev,
                "conf": conf,
                "acc": int(is_correct(r[key], r["accepted_aliases"])),
            })
    return out


def points_from_dose(dose_path: Path) -> dict[float, list[dict]]:
    rows = [json.loads(l) for l in dose_path.read_text().splitlines() if l.strip()]
    out: dict[float, list[dict]] = {}
    for r in rows:
        conf = parse_confidence(r["response"])
        if conf is None:
            continue
        out.setdefault(r["severity"], []).append({
            "item_id": r["item_id"],
            "severity": r["severity"],
            "conf": conf,
            "acc": int(is_correct(r["response"], r["accepted_aliases"])),
        })
    return out


def summarize(by_sev: dict[float, list[dict]]) -> list[dict]:
    rng = np.random.default_rng(42)
    out = []
    for sev in sorted(by_sev):
        items = by_sev[sev]
        if not items:
            continue
        confs = np.array([it["conf"] for it in items])
        accs = np.array([it["acc"] for it in items], dtype=float)
        ci_c = bootstrap_ci(confs, rng=rng)
        ci_a = bootstrap_ci(accs, rng=rng)
        out.append({
            "severity": sev, "n": len(items),
            "mean_conf": float(confs.mean()), "ci_conf": ci_c,
            "mean_acc": float(accs.mean()),  "ci_acc": ci_a,
        })
    return out


def plot(summary: list[dict], out_path: Path) -> None:
    sev = np.array([s["severity"] for s in summary])
    conf = np.array([s["mean_conf"] * 100 for s in summary])
    conf_lo = np.array([s["ci_conf"][0] * 100 for s in summary])
    conf_hi = np.array([s["ci_conf"][1] * 100 for s in summary])
    acc = np.array([s["mean_acc"] * 100 for s in summary])
    acc_lo = np.array([s["ci_acc"][0] * 100 for s in summary])
    acc_hi = np.array([s["ci_acc"][1] * 100 for s in summary])

    fig, ax = plt.subplots(figsize=(5.0, 3.4))

    ax.plot(sev, conf, "-o", color="#2c7fb8", label="Verbalized confidence")
    ax.fill_between(sev, conf_lo, conf_hi, color="#2c7fb8", alpha=0.18)

    ax.plot(sev, acc, "--s", color="#d95f0e", label="Accuracy")
    ax.fill_between(sev, acc_lo, acc_hi, color="#d95f0e", alpha=0.18)

    ax.set_xlabel("Perturbation severity (Gaussian noise $\\sigma$)")
    ax.set_ylabel("Percent")
    ax.set_ylim(60, 100)
    ax.set_xticks(sev)
    ax.set_yticks([60, 70, 80, 90, 100])
    ax.legend(loc="lower left", fontsize=9, frameon=False)
    ax.grid(alpha=0.3)
    ax.set_title("Confidence does not track perceptual evidence")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    print(f"Wrote {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", default="pilot")
    args = ap.parse_args()

    pilot_dir = RAW_DIR / args.run_id
    dose_dir = RAW_DIR / f"{args.run_id}_dose"

    pilot_files = sorted(pilot_dir.glob("*.jsonl")) if pilot_dir.exists() else []
    dose_files = sorted(dose_dir.glob("*.jsonl")) if dose_dir.exists() else []

    if not pilot_files:
        print(f"No pilot results at {pilot_dir}"); return

    combined: dict[float, list[dict]] = {}
    for p in pilot_files:
        for sev, items in points_from_pilot(p).items():
            combined.setdefault(sev, []).extend(items)
    for p in dose_files:
        for sev, items in points_from_dose(p).items():
            combined.setdefault(sev, []).extend(items)

    summary = summarize(combined)
    for s in summary:
        print(f"  σ={s['severity']:.2f}  n={s['n']}  "
              f"acc={s['mean_acc']*100:5.1f}% [{s['ci_acc'][0]*100:.1f}, {s['ci_acc'][1]*100:.1f}]  "
              f"conf={s['mean_conf']*100:5.1f}% [{s['ci_conf'][0]*100:.1f}, {s['ci_conf'][1]*100:.1f}]")

    out_summary = SUMMARY_DIR / f"{args.run_id}_dose" / "dose_summary.json"
    out_summary.parent.mkdir(parents=True, exist_ok=True)
    out_summary.write_text(json.dumps(summary, indent=2))
    plot(summary, FIG_PATH)


if __name__ == "__main__":
    main()
