# Test results, 2026-11-30

Four settings, scored on the held-out pair and on the five high-occlusion clips.

- Fixed 48.
- History tree with runtime weight λ = 0.
- History tree with runtime weight λ = 0.05.
- Fixed 64 that starts at 64 and stays at 64.

The history tree predicts all-new error. The length is the one with the smallest predicted error plus λ times that length’s training-mean seconds. Memory is recorded and is not part of the sum. The 80 GiB cap was not hit.

Held-out clips are the first 1000 frames of `dancingroom1_3rd2` and `seminar_g110_0315_ego1`. Occlusion clips are the full videos `girl_egocentric`, `kg_ego1`, `kg_ego2`, `scene1_0129_ego`, and `scene_carb_h_tables_ego1`. Overlap is 8. One pass, no warmup.

## Where the seconds come from

Held-out rows were measured on an NVIDIA L40. Occlusion rows were measured on an NVIDIA H100 80GB. The history-tree jobs ran first. Those instances were deleted after the metrics were copied. Fixed 48 and fixed 64 were then rerun on a new instance of the same GPU type. Compare seconds inside one table. The fixed `metrics.json` files store the GPU name. The history-tree `metrics.json` files do not.

Every fixed-64 file has `first_requested_length` 64.

## How the summary rows are combined

Error is the equal-video mean of full-video EPE, in meters. Runtime is the sum of the video times, in seconds. Average memory is the equal-video mean of each video’s time-weighted allocated memory, in GiB. Peak is the maximum peak allocation in that group, in GiB.

## Held-out

| Setting | Error (m) | Runtime (s) | Avg memory (GiB) | Peak (GiB) |
|---|---:|---:|---:|---:|
| Fixed 48 | 1.126 | 214 | 14.54 | 14.59 |
| History tree, λ = 0 | 0.909 | 223 | 21.92 | 23.70 |
| History tree, runtime λ = 0.05 | 1.015 | 201 | 14.39 | 17.62 |
| Fixed 64, starts at 64 | 0.887 | 217 | 17.51 | 17.63 |

| Video | Setting | Error (m) | Runtime (s) | Avg (GiB) | Peak (GiB) | Lengths |
|---|---|---:|---:|---:|---:|---|
| dancingroom1_3rd2 | Fixed 48 | 1.161 | 107.2 | 14.54 | 14.59 | 48×25 |
| dancingroom1_3rd2 | History tree, λ = 0 | 0.983 | 111.8 | 21.92 | 23.70 | 48×4, 96×10 |
| dancingroom1_3rd2 | History tree, λ = 0.05 | 1.160 | 101.1 | 14.46 | 14.59 | 48×25, 32×1 |
| dancingroom1_3rd2 | Fixed 64, starts at 64 | 1.076 | 108.1 | 17.51 | 17.63 | 64×18 |
| seminar_g110_0315_ego1 | Fixed 48 | 1.092 | 106.4 | 14.54 | 14.59 | 48×25 |
| seminar_g110_0315_ego1 | History tree, λ = 0 | 0.836 | 110.8 | 21.92 | 23.70 | 48×4, 96×10 |
| seminar_g110_0315_ego1 | History tree, λ = 0.05 | 0.869 | 100.0 | 14.32 | 17.62 | 48×21, 32×5, 64×1 |
| seminar_g110_0315_ego1 | Fixed 64, starts at 64 | 0.698 | 108.5 | 17.51 | 17.63 | 64×18 |

## Occlusion

| Setting | Error (m) | Runtime (s) | Avg memory (GiB) | Peak (GiB) |
|---|---:|---:|---:|---:|
| Fixed 48 | 4.041 | 670 | 14.58 | 14.61 |
| History tree, λ = 0 | 4.058 | 753 | 21.65 | 23.73 |
| History tree, runtime λ = 0.05 | 4.164 | 657 | 14.42 | 17.65 |
| Fixed 64, starts at 64 | 3.885 | 670 | 17.62 | 17.65 |

| Video | Setting | Error (m) | Runtime (s) | Avg (GiB) | Peak (GiB) | Lengths |
|---|---|---:|---:|---:|---:|---|
| girl_egocentric | Fixed 48 | 3.309 | 91.0 | 14.58 | 14.61 | 48×45 |
| girl_egocentric | History tree, λ = 0 | 2.766 | 97.9 | 20.48 | 23.73 | 48×4, 96×14, 32×10, 64×4 |
| girl_egocentric | History tree, λ = 0.05 | 3.702 | 92.1 | 14.81 | 17.65 | 48×26, 32×14, 64×8 |
| girl_egocentric | Fixed 64, starts at 64 | 2.952 | 92.3 | 17.64 | 17.65 | 64×32 |
| kg_ego1 | Fixed 48 | 4.474 | 159.6 | 14.59 | 14.61 | 48×80 |
| kg_ego1 | History tree, λ = 0 | 4.553 | 176.4 | 22.86 | 23.73 | 48×4, 96×34, 32×3 |
| kg_ego1 | History tree, λ = 0.05 | 4.565 | 160.0 | 14.54 | 14.61 | 48×78, 32×3 |
| kg_ego1 | Fixed 64, starts at 64 | 4.500 | 164.0 | 17.65 | 17.65 | 64×57 |
| kg_ego2 | Fixed 48 | 4.952 | 169.7 | 14.59 | 14.61 | 48×80 |
| kg_ego2 | History tree, λ = 0 | 5.207 | 192.3 | 21.92 | 23.73 | 48×4, 32×13, 96×29, 64×3 |
| kg_ego2 | History tree, λ = 0.05 | 5.026 | 161.7 | 13.82 | 17.65 | 48×47, 32×46, 64×4 |
| kg_ego2 | Fixed 64, starts at 64 | 5.283 | 167.2 | 17.65 | 17.65 | 64×57 |
| scene1_0129_ego | Fixed 48 | 1.948 | 74.1 | 14.56 | 14.61 | 48×38 |
| scene1_0129_ego | History tree, λ = 0 | 1.944 | 85.9 | 20.88 | 23.73 | 48×4, 96×13, 32×9 |
| scene1_0129_ego | History tree, λ = 0.05 | 2.036 | 76.7 | 14.24 | 17.65 | 48×30, 32×10, 64×1 |
| scene1_0129_ego | Fixed 64, starts at 64 | 1.972 | 76.4 | 17.56 | 17.65 | 64×27 |
| scene_carb_h_tables_ego1 | Fixed 48 | 5.523 | 175.2 | 14.59 | 14.61 | 48×83 |
| scene_carb_h_tables_ego1 | History tree, λ = 0 | 5.822 | 200.6 | 22.09 | 23.73 | 48×4, 32×7, 64×6, 96×30 |
| scene_carb_h_tables_ego1 | History tree, λ = 0.05 | 5.491 | 166.7 | 14.69 | 17.65 | 48×66, 32×12, 64×7 |
| scene_carb_h_tables_ego1 | Fixed 64, starts at 64 | 4.717 | 169.9 | 17.62 | 17.65 | 64×59 |

## Files

Per-video numbers are in `results/test-trees-2026-11-30/` and `results/same-gpu-fixed-2026-11-30/`. Each run is one `metrics.json`. This commit keeps those files and leaves out tracks, pass arrays, and chunk dumps.
