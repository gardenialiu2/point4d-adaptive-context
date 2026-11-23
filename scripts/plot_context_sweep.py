#!/usr/bin/env python3
"""Plot the real longer-context sweep summary; no GPU or dataset access."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summary', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    report = json.loads(args.summary.read_text())
    fig, axes = plt.subplots(2, 3, figsize=(12, 6), constrained_layout=True)
    for row, (clip, title) in enumerate([('r4', 'Robot'), ('d78', 'Person')]):
        results = sorted([r for r in report['results'] if r['clip'] == clip and r['status'] == 'completed'], key=lambda r: r['length'])
        lengths = [r['length'] for r in results]
        for col, key, label in [(0, 'mean_epe', 'Mean 3D error (m)'), (1, 'median_tracking_seconds', 'Median tracking time (s)')]:
            axes[row, col].plot(lengths, [r[key] for r in results], '-o', color='#23628c')
            axes[row, col].set_ylabel(label)
            axes[row, col].set_title(f'{title}: {label.split(" (")[0]}')
        for key, label, marker in [('max_peak_allocated_bytes', 'Allocated', 'o'), ('max_peak_reserved_bytes', 'Reserved', 's')]:
            axes[row, 2].plot(lengths, [r[key] / 2**30 for r in results], marker=marker, label=label)
        axes[row, 2].set_ylabel('Peak GPU memory (GiB)')
        axes[row, 2].set_title(f'{title}: maximum across 3 repeats')
        axes[row, 2].legend(frameon=False)
        for ax in axes[row]:
            ax.set_xticks([64, 80, 96, 128])
            ax.set_xlabel('Fixed context length (frames)')
            ax.grid(alpha=.2)
            ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Point4D context extrapolation • A100 80GB • two development clips\n200 frames, 32 points, 294×518, overlap 8; frozen weights; 1 warmup + 3 measurements', fontsize=12)
    fig.savefig(args.output / 'context-sweep.png', dpi=180)
    fig.savefig(args.output / 'context-sweep.pdf')
    plt.close(fig)


if __name__ == '__main__':
    main()
