#!/usr/bin/env python3
"""Register PointOdyssey annotations as new Part B manifest/ground-truth files."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from adaptive_point4d.pointodyssey import write_manifest_dir  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--annotation', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True, help='New directory; existing outputs are refused')
    parser.add_argument('--sequence-id', required=True)
    parser.add_argument('--scene-family', required=True)
    parser.add_argument('--split', choices=('train', 'val', 'test'), default='train')
    parser.add_argument('--max-frames', type=int, default=200, help='Maximum selected frames; zero selects all')
    parser.add_argument('--frame-stride', type=int, default=1)
    parser.add_argument('--max-points', type=int, default=32)
    parser.add_argument('--source-coordinates', choices=('world', 'frame0_camera'), default='world',
                        help='World is the PointOdyssey default; frame0_camera requires explicit opt-in')
    parser.add_argument('--source-image-hw', type=int, nargs=2, metavar=('HEIGHT', 'WIDTH'),
                        help='Original-image dimensions, before resizing to 294x518')
    parser.add_argument('--initial-rgb', type=Path,
                        help='Initial source image; default sibling rgbs/rgb_00000.jpg if available')
    parser.add_argument('--lengths', type=int, nargs='+', choices=(32, 48, 64, 80, 96, 128), default=[48, 64],
                        help='48 64 preserves v0.1; explicit 32 48 64 emits v0.2')
    parser.add_argument('--projection-tolerance-px', type=float, default=2.0,
                        help='Predeclared bound for every initial query and all-frame p95 reprojection error')
    parser.add_argument('--initial-registration-filter', action='store_true',
                        help='Exclude initially misregistered points before ranking; retain strict 2px checks')
    args = parser.parse_args(argv)
    destination = write_manifest_dir(args.annotation, args.out, args.sequence_id, args.scene_family,
        args.split, frame_stride=args.frame_stride, max_frames=args.max_frames, max_points=args.max_points,
        source_coordinates=args.source_coordinates, source_image_hw=args.source_image_hw,
        initial_rgb=args.initial_rgb, lengths=args.lengths, projection_tolerance_px=args.projection_tolerance_px,
        initial_registration_filter=args.initial_registration_filter)
    print(f'Wrote {destination}')


if __name__ == '__main__':
    main()
