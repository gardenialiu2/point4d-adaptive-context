#!/usr/bin/env python3
"""Build report figures from saved development summaries; no tracker or GT access."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "figures"
SOURCE = ROOT / "results" / "five-scene-sweep-summary.json"
LENGTHS = [32, 48, 64, 80, 96, 128]
SCENES = {
    "animal_ani10": "Animal 10",
    "animal_ani14": "Animal 14",
    "human_cnb0215": "Human cnb0215",
    "human_egobody": "Human egobody",
    "robot_r1": "Robot 1",
}


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", dpi=200)
    plt.close(fig)


def baseline_plot(summary):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.65))
    spans = []
    styles = zip(SCENES.items(), ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#6B5B00"], ["o", "s", "^", "D", "v"])
    for (scene, label), color, marker in styles:
        rows = sorted([r for r in summary["results"] if r["clip"] == scene], key=lambda r: r["length"])
        assert [r["length"] for r in rows] == LENGTHS
        assert all(r["status"] == "completed" for r in rows)
        reference = next(r for r in rows if r["length"] == 48)
        axes[0].plot(LENGTHS, [r["mean_epe"] / reference["mean_epe"] for r in rows],
                     marker=marker, color=color, label=label, markersize=3.5, linewidth=1.1)
        times = np.asarray([r["tracking_seconds_per_repeat"] for r in rows])
        assert times.shape == (6, 3) and np.isfinite(times).all() and (times > 0).all()
        medians = np.median(times, axis=1)
        assert np.allclose(medians, [r["median_tracking_seconds"] for r in rows])
        denominator = reference["median_tracking_seconds"]
        errors = np.stack([medians - times.min(axis=1), times.max(axis=1) - medians]) / denominator
        axes[1].errorbar(LENGTHS, medians / denominator, yerr=errors,
                         marker=marker, color=color, markersize=3.5, linewidth=1.1, capsize=2)
        spans.extend((100 * np.ptp(times, axis=1) / medians).tolist())
    for ax in axes:
        ax.axhline(1, color="#555555", linestyle=":", linewidth=0.8)
        ax.set_xticks(LENGTHS)
        ax.set_xlabel("Chunk length (frames)")
        ax.grid(alpha=0.16)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("EPE / same-scene fixed 48")
    axes[1].set_ylabel("Tracking time / fixed-48 median")
    axes[0].set_title("(a) Per-scene error", loc="left", fontsize=9)
    axes[1].set_title("(b) Median and observed min-max", loc="left", fontsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.015), ncol=5,
               frameon=False, fontsize=7, handlelength=1.5, columnspacing=1.3)
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.28, top=0.9, wspace=0.36)
    save(fig, "baseline_sweep")
    return {"range_percent_of_setting_median": {"min": min(spans), "max": max(spans), "median": float(np.median(spans))},
            "all_epe_repeats_identical": all(len(set(r["epe_per_repeat"])) == 1 for r in summary["results"]),
            "error_bars": "observed min/max of three tracking repetitions; no confidence interval"}


def method_diagram():
    fig, ax = plt.subplots(figsize=(7.0, 2.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 3.2)
    ax.axis("off")

    def box(x, y, w, h, text, face="#EAF2F7", edge="#356078", size=8):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05,rounding_size=0.07",
                                   linewidth=0.9, edgecolor=edge, facecolor=face))
        ax.text(x+w/2, y+h/2, text, ha="center", va="center", fontsize=size, linespacing=1.3)

    def arrow(start, end, dashed=False):
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=10,
                                    linewidth=1, color="#356078", linestyle="--" if dashed else "-"))

    box(0.10, 1.25, 1.65, 0.95, "Accepted chunk\n+ up to two\nprior chunks")
    box(2.08, 1.25, 1.65, 0.95, "Causal confidence\nfeatures\n(no annotations)")
    box(4.06, 1.25, 1.65, 0.95, "Error predictor\n6 estimates\n32 / 48 / 64 /\n80 / 96 / 128", size=7.6)
    box(6.04, 1.25, 1.65, 0.95, "Choose length\nmin(predicted error\n+ runtime penalty)", size=7.6)
    box(8.02, 1.25, 1.85, 0.95, "Frozen Point4D\nnext chunk\noverlap = 8")
    for x1, x2 in [(1.75, 2.08), (3.73, 4.06), (5.71, 6.04), (7.69, 8.02)]:
        arrow((x1, 1.72), (x2, 1.72))
    box(5.85, 0.05, 2.05, 0.7, "Training-only median\ncandidate runtimes", face="#F8F3E4", edge="#8C7335", size=7.8)
    arrow((6.87, 0.8), (6.87, 1.21))
    ax.plot([8.95, 8.95, 0.9, 0.9], [2.25, 2.85, 2.85, 2.25], color="#356078", linewidth=0.9)
    arrow((0.9, 2.28), (0.9, 2.20))
    ax.text(4.9, 2.98, "Accept and update history; first chunk is fixed 48", ha="center", fontsize=8, color="#29485B")
    ax.text(2.9, 0.55, "Offline: annotations supply error targets.\nFull-video validation freezes model and runtime penalty.",
            ha="center", va="center", fontsize=7.5, color="#555555")
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.02, top=0.98)
    save(fig, "scheduler_method")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8,
                         "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    data = json.loads(SOURCE.read_text())
    assert data["all_30_settings_completed"] and data["measured_repetitions"] == 90
    timing = baseline_plot(data)
    method_diagram()
    receipt = {"source": str(SOURCE.relative_to(ROOT)), "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
               "timing_variability": timing, "no_new_scoring_or_inference": True,
               "outputs": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in sorted(OUT.iterdir()) if p.suffix in (".pdf", ".png")}}
    (OUT / "generation.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(timing, indent=2))


if __name__ == "__main__":
    main()
