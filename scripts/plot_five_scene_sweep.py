#!/usr/bin/env python3
"""Plot saved real five-scene validation results without loading datasets."""
import argparse
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--summary',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();d=json.loads(args.summary.read_text())
    args.output.mkdir(parents=True,exist_ok=False)
    scenes=sorted({r['clip'] for r in d['results']})
    fig,axes=plt.subplots(2,3,figsize=(12,7),constrained_layout=True)
    for ax,scene in zip(axes.flat,scenes):
        rows=sorted([r for r in d['results'] if r['clip']==scene and r['status']=='completed'],key=lambda r:r['length'])
        ax.plot([r['length'] for r in rows],[r['mean_epe'] for r in rows],'-o',color='#23628c')
        ax.set_title(scene.replace('_',' '));ax.set_xlabel('Fixed context (frames)');ax.set_ylabel('Mean 3D error (source units)')
        ax.set_xticks([32,48,64,80,96,128]);ax.grid(alpha=.2);ax.spines[['top','right']].set_visible(False)
    rows=[r for r in d['aggregates'] if r['complete_five_scene_cohort']]
    ax=axes.flat[-1]
    ax.plot([r['length'] for r in rows],[r['mean_scene_epe'] for r in rows],'-o',color='#23628c')
    ax.set_title('Five-scene equal-weight mean');ax.set_xlabel('Fixed context (frames)');ax.set_ylabel('Mean 3D error (source units)')
    ax.set_xticks([32,48,64,80,96,128]);ax.grid(alpha=.2);ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Point4D: five validation scenes, 1,000 frames each\nFrozen weights • 32 points • 294×518 • overlap 8 • three measured repeats',fontsize=12)
    fig.savefig(args.output/'accuracy.png',dpi=180);fig.savefig(args.output/'accuracy.pdf');plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(12,3.8),constrained_layout=True)
    x=[r['length'] for r in rows]
    axes[0].plot(x,[r['mean_scene_epe'] for r in rows],'-o');axes[0].set_ylabel('Equal-scene mean 3D error (source units)');axes[0].set_title('Accuracy')
    axes[1].plot(x,[r['runtime_ratio_vs_64'] for r in rows],'-o');axes[1].set_ylabel('Sum of scene medians / fixed64');axes[1].set_title('Tracking runtime ratio')
    for key,label,marker in [('max_peak_allocated_bytes','Allocated','o'),('max_peak_reserved_bytes','Reserved','s')]:
        axes[2].plot(x,[r[key]/2**30 for r in rows],marker=marker,label=label)
    axes[2].set_ylabel('Maximum peak memory (GiB)');axes[2].set_title('Memory across scenes/repeats');axes[2].legend(frameon=False)
    for ax in axes:
        ax.set_xlabel('Fixed context (frames)');ax.set_xticks([32,48,64,80,96,128]);ax.grid(alpha=.2);ax.spines[['top','right']].set_visible(False)
    fig.suptitle('Up to four A100 80GB workers; each scene stays on one GPU\nSource: five-scene validation sweep, November 23, 2026',fontsize=11)
    fig.savefig(args.output/'tradeoffs.png',dpi=180);fig.savefig(args.output/'tradeoffs.pdf');plt.close(fig)


if __name__=='__main__':main()
