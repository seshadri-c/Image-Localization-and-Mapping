#!/usr/bin/env bash
# One command: tests, calibration comparison, VO benchmark on the available sequences, RESULTS.md.
# Expects ./data (scripts/download_data.sh) and a Python env with requirements.txt installed.
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"
$PY -m pytest -q tests
$PY scripts/calibration_report.py --out results/calibration.json
$PY -m imagelocmap vo --dataset kitti-sample --root data/kitti_sample --out results/kitti_sample --seeds 0 1 2 3 4
$PY -m imagelocmap vo --dataset tum --root data/tum/rgbd_dataset_freiburg1_xyz --out results/tum_fr1_xyz --seeds 0 1 2
$PY scripts/parallax_sweep.py --dataset kitti-sample --root data/kitti_sample --values 3 6 12 24 --out results/sweep/kitti_sample_parallax.json
$PY scripts/parallax_sweep.py --dataset tum --root data/tum/rgbd_dataset_freiburg1_xyz --values 10 20 30 45 --out results/sweep/tum_fr1_xyz_parallax.json
$PY scripts/make_results.py
