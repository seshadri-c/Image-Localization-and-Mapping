"""Sensitivity of `ours-sift-klt` to the keyframe parallax threshold (the only dataset-dependent setting).

Reported next to the main table because the TUM threshold was set after a first run with 10 px failed (see PROTOCOL).
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from imagelocmap.benchmark import run_variant  # noqa: E402
from imagelocmap.datasets import load_kitti_sample, load_tum  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", choices=["tum", "kitti-sample"], required=True)
ap.add_argument("--root", required=True)
ap.add_argument("--values", type=float, nargs="+", required=True)
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
ap.add_argument("--out", required=True)
a = ap.parse_args()
seq, kind = (load_tum(a.root), "tum") if a.dataset == "tum" else (load_kitti_sample(a.root), "kitti")
rows = []
for v in a.values:
    for sd in a.seeds:
        r, _ = run_variant(seq, "ours-sift-klt", kind, seed=sd, min_parallax_px=v)
        m = r["metrics"]
        k = [x for x in m if x.startswith("rpe_")][0]
        rows.append(dict(min_parallax_px=v, seed=sd, ate_rmse=m["ate"]["rmse"], align_scale=m["ate"]["scale"], n_poses=r["n_poses"],
                         rpe_trans=m[k]["trans_rmse"], rpe_rot=m[k]["rot_rmse_deg"], n_scale_fallback=r["vo"]["n_scale_fallback"],
                         n_lost=r["vo"]["n_lost"]))
        print(rows[-1], flush=True)
os.makedirs(os.path.dirname(a.out), exist_ok=True)
json.dump(dict(sequence=seq.name, rows=rows), open(a.out, "w"), indent=1)
