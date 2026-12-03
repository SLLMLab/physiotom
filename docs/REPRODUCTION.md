# Reproduction check

This code was checked in two ways against the files used to write the paper.

## 1. Items

We rebuilt all items with `physiotom build` from the paper's intermediate 4-Hz series and compared every field with the
paper's caches:

| Compared | Result |
|---|---|
| 6,283 windows (signals, usual levels, facts) and 10,200 Task 1 items with answers | identical |
| 4,042 Task 2 rows: context text, 8 frames (bytes), readings, history lines, norms, labels, cells | identical |
| 800 Task 3 items: physiology text, candidates, gold position, labels | identical |

`manifests/checksums.json` was written from this build. On your own machine, `python -m physiotom verify` repeats the
comparison after a rebuild from the raw datasets.

## 2. Scores

We fed the paper's raw outputs of the 11 open models through `physiotom score` and compared the results with the paper:

| Number in the paper | `physiotom score` |
|---|---|
| Task 1: 119 cells, macro accuracy per (model, level, format) | identical (max abs. difference 0.000) |
| Task 2, Track B, k = 0, 1,396 test trials: mean of 11 models, context → + body | valence 0.776 → 0.756; arousal 0.619 → 0.563 |
| Task 2, Track B, k = all: mean of 11 models (accuracy, disagreement subset, FD, r) | arousal 0.623 / 0.630 / 0.269 / +0.23 |
| Task 2, Track A, k = all: mean of 11 models | arousal 0.700 / 0.502 / 0.156 / +0.29 |
| Task 2, VR: typical-viewer norm accuracy | valence 0.841, arousal 0.761 |
| Task 3, 750 report items, Q1 accuracy of the 11 models | 0.221 – 0.273 (best: MiniCPM-V-4.7) |
| Task 3, crowd-response template (reference) | 0.380 (film 0.446, VR 0.322) |
| Task 3, loudness alignment | 0.300 (film 0.326, VR 0.278) |

## 3. From the raw datasets

The full user path was run on one CPU core: `prepare` → `build` → `verify` against the released checksums. The results
are in `docs/COMPUTE.md`.
