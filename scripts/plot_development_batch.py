"""Export descriptive development figures from audited JSON; no inference or fitting."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

LENGTHS = (32, 48, 64)
COLORS = {32: "#9AA4AE", 48: "#536273", 64: "#126B99"}
CLIPS = (("r4", "Robot"), ("d78", "Person"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(figure, output, stem):
    figure.savefig(output / f"{stem}.png", dpi=180)
    figure.savefig(output / f"{stem}.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(figure)


def generate(summary_path, output):
    summary_path, output = Path(summary_path).resolve(), Path(output).resolve()
    summary = json.loads(summary_path.read_text())
    if (summary.get("status") != "completed" or len(summary["baselines"]) != 6
            or len(summary["triples"]) != 6 or summary["scope"]["held_out_evaluation"]):
        raise ValueError("These figures require the completed two-scene development batch")
    baselines = {(row["clip"], row["length"]): row for row in summary["baselines"]}
    triples = {(row["clip"], row["boundary"]): row for row in summary["triples"]}
    if (set(baselines) != {(clip, length) for clip, _ in CLIPS for length in LENGTHS}
            or set(triples) != {(clip, boundary) for clip, _ in CLIPS for boundary in (40, 80, 120)}):
        raise ValueError("Missing, duplicate or unexpected clip/action/boundary")
    output.mkdir(parents=True, exist_ok=False)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42})
    legend = [Patch(facecolor=COLORS[length], label=f"Fixed {length}") for length in LENGTHS]
    fig, axes = plt.subplots(2, 3, figsize=(11.6, 6.6))
    fig.suptitle("Fixed-length development baselines: accuracy, runtime and memory", y=.98)
    fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(.5, .95), ncol=3, frameon=False)
    for row_index, (clip, title) in enumerate(CLIPS):
        records = [baselines[(clip, length)] for length in LENGTHS]
        values = ([r["score"]["epe"] for r in records],
                  [r["tracking"]["runtime_s"] for r in records],
                  [r["tracking"]["peak_allocated_gib"] for r in records])
        labels = ("Mean 3D error (m)", "Tracking time (s)", "Peak allocated GPU memory (GiB)")
        for col, (numbers, label) in enumerate(zip(values, labels)):
            ax = axes[row_index, col]
            ax.bar(range(3), numbers, color=[COLORS[length] for length in LENGTHS], width=.62)
            ax.set_xticks(range(3), [str(length) for length in LENGTHS])
            ax.set_xlabel("Fixed chunk length (frames)")
            ax.set_ylabel(label)
            ax.set_title(title)
            ax.set_ylim(0, max(numbers) * 1.25 if col == 0 else (32 if col == 1 else 36))
            ax.set_axisbelow(True)
            ax.grid(axis="y", color=".9", linewidth=.6)
            for index, value in enumerate(numbers):
                text = f"{value:.4f}" if col == 0 and clip == "d78" else f"{value:.3f}" if col == 0 else f"{value:.2f}"
                ax.text(index, value + ax.get_ylim()[1] * .025, text, ha="center", fontsize=9)
    fig.subplots_adjust(top=.83, bottom=.18, left=.08, right=.98, hspace=.62, wspace=.43)
    fig.text(.08, .055, "Two development clips; 200 frames and 32 queries each. One measured run per setting; no uncertainty estimate.\n"
             "Tracking time excludes loading and the recorded warmup. EPE scales differ by row. FLOPs were not measured.\n"
             f"Source: audited session-3 summary; GPU source {summary['executed_commit'][:7]}.", fontsize=9)
    save(fig, output, "fixed_baseline_tradeoffs")

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.9))
    fig.suptitle("Same-state three-length diagnostics on two development clips", y=.98)
    fig.legend(handles=[Patch(facecolor=COLORS[n], label=f"Candidate {n}") for n in LENGTHS],
               loc="upper center", bbox_to_anchor=(.5, .94), ncol=3, frameon=False)
    for ax, (clip, title) in zip(axes, CLIPS):
        cases = [triples[(clip, boundary)] for boundary in (40, 80, 120)]
        for action_index, length in enumerate(LENGTHS):
            ax.bar([index + (action_index - 1) * .24 for index in range(3)],
                   [case["errors"][str(length)] for case in cases], width=.23, color=COLORS[length])
        ax.set_title(title)
        ax.set_ylabel("Mean 3D error on common scoring frames (m)")
        ax.set_xlabel("Boundary frame / scoring interval (frames)")
        ax.set_xticks(range(3), [f"{case['boundary']}\n{case['scoring_frame_ids'][0]}–{case['endpoint_frame']}" for case in cases])
        ax.set_ylim(0, max(case["errors"][str(length)] for case in cases for length in LENGTHS) * 1.18)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=".9", linewidth=.6)
    fig.subplots_adjust(top=.79, bottom=.31, left=.08, right=.98, wspace=.3)
    fig.text(.08, .045, "Counterfactual diagnostic branches, not policy rollouts. All candidates share an incoming state within each case.\n"
             "Each branch continues with fixed 48 to frame 199. Scoring intervals differ across boundaries; rows overlap.\n"
             "Both scenes are development data; these six rows are not six independent videos.\n"
             "EPE axis scales differ between clips.\n"
             f"Source: audited session-3 summary; GPU source {summary['executed_commit'][:7]}.", fontsize=9)
    save(fig, output, "same_state_diagnostics")

    tradeoffs = {}
    for clip, _ in CLIPS:
        short, long = baselines[(clip, 48)], baselines[(clip, 64)]
        tradeoffs[clip] = {
            "epe_reduction_percent_64_vs_48": 100 * (1 - long["score"]["epe"] / short["score"]["epe"]),
            "tracking_time_increase_percent_64_vs_48": 100 * (long["tracking"]["runtime_s"] / short["tracking"]["runtime_s"] - 1),
            "allocated_memory_increase_percent_64_vs_48": 100 * (long["tracking"]["peak_allocated_gib"] / short["tracking"]["peak_allocated_gib"] - 1),
            "allocated_memory_increase_gib_64_vs_48": long["tracking"]["peak_allocated_gib"] - short["tracking"]["peak_allocated_gib"],
        }
    observed_choices = sorted({row["hindsight_choice"] for row in summary["triples"]})
    baseline_winners = {
        clip: min(LENGTHS, key=lambda length: baselines[(clip, length)]["score"]["epe"])
        for clip, _ in CLIPS
    }
    report = {
        "source_summary_sha256": sha(summary_path), "executed_gpu_commit": summary["executed_commit"],
        "plot_script_sha256": sha(Path(__file__)), "python": platform.python_version(),
        "matplotlib": matplotlib.__version__, "scope": summary["scope"],
        "fixed64_vs_fixed48": tradeoffs,
        "lowest_epe_baseline_per_clip": baseline_winners,
        "observed_diagnostic_choices": observed_choices,
        "constant_diagnostic_action_labels": len(observed_choices) == 1 and observed_choices[0] in ("32", "48", "64"),
        "diagnostic_winner_counts_per_clip": summary["diagnostic_winner_counts_per_clip"],
        "interpretation": "Descriptive development comparisons only. Winning actions are derived from the saved scores. No scheduler, confidence threshold or cost penalty was fitted; no held-out policy result is available.",
        "limitations": ["Two development scenes; overlapping temporal rows", "One measured baseline repeat; latency differences have no uncertainty estimate", "FLOPs unmeasured; no compute-matched adaptive comparison", "No held-out policy rollouts", "The person clip has much lower object motion than the robot clip", "An adaptive rollout that uses64still needs its peak memory capacity; fixed-policy memory bars do not establish adaptive peak-memory savings"],
        "files": {p.name: sha(p) for p in sorted(output.iterdir()) if p.is_file()},
    }
    (output / "generation.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New directory; existing outputs are refused")
    args = parser.parse_args()
    result = generate(args.summary, args.output)
    print(json.dumps({"output": str(args.output), "tradeoffs": result["fixed64_vs_fixed48"]}, indent=2))
