"""Run the VO variants on a sequence and compute Sim(3)-aligned ATE / RPE. Used by the CLI and scripts."""
from __future__ import annotations

import json
import os
import time
from dataclasses import replace

import numpy as np

from .evaluation import evaluate, plot_trajectories
from .odometry import VOConfig, run_vo

# name -> config overrides. 'cv2-oracle-scale' uses ground-truth step lengths: a reference, not a monocular method.
VARIANTS = {
    "ours-sift-klt": dict(),
    "ours-orb": dict(frontend="orb"),
    "ours-every-frame": dict(keyframes="every"),
    "cv2-recoverpose-unit": dict(pose_solver="cv2", scale="unit", keyframes="every"),
    "cv2-recoverpose-oracle-scale": dict(pose_solver="cv2", scale="oracle", keyframes="every"),
}
DATASET_OVERRIDES = {
    # 30 Hz handheld TUM: steps are small, so parallax threshold is the only dataset-specific setting
    "tum": dict(min_parallax_px=10.0, max_gap=60),
}


def make_config(variant, dataset_kind, **extra):
    d = dict(VARIANTS[variant])
    cfg = VOConfig(**{**DATASET_OVERRIDES.get(dataset_kind, {}), **d, **extra})
    return cfg


def run_variant(seq, variant, dataset_kind, start=0, stop=None, step=1, **extra):
    cfg = make_config(variant, dataset_kind, **extra)
    t0 = time.time()
    res = run_vo(seq.frames(start, stop, step), seq.K, cfg, gt_step=seq.gt_step() if cfg.scale == "oracle" else None)
    runtime = time.time() - t0
    ids = [i for i in res.frame_ids if seq.gt[i] is not None]
    keep = [k for k, i in enumerate(res.frame_ids) if seq.gt[i] is not None]
    est = [res.T_wc[k] for k in keep]
    gt = [seq.gt[i] for i in ids]
    stamps = [seq.stamps[i] for i in ids]
    m, aligned = evaluate(est, gt, stamps, seq.rpe_deltas)
    n_proc = len(range(start, min(stop or len(seq), len(seq)), step))
    out = dict(sequence=seq.name, variant=variant, n_frames=n_proc, n_poses=len(ids), metrics=m, runtime_s=runtime,
               fps=n_proc / runtime, vo=res.info)
    traj = dict(frame_ids=ids, est_aligned=np.array([T[:3, 3] for T in aligned]), gt=np.array([T[:3, 3] for T in gt]))
    return out, traj


def run_sequence_all(seq, dataset_kind, out_dir, variants=None, seeds=(0,), **kw):
    """Run every variant for every seed; the plot uses the first seed. Seeds only change RANSAC sampling and
    the point-pair sampling of the scale estimate (the pipeline is otherwise deterministic)."""
    os.makedirs(out_dir, exist_ok=True)
    results, trajs = [], {}
    for v in (variants or VARIANTS):
        for sd in seeds:
            r, tj = run_variant(seq, v, dataset_kind, seed=sd, **kw)
            r["seed"] = sd
            results.append(r)
            if sd == seeds[0]:
                trajs[v] = tj
            json.dump(r, open(os.path.join(out_dir, f"{seq.name}__{v}__s{sd}.json"), "w"), indent=1, default=float)
            a = r["metrics"]["ate"]
            print(f"{seq.name:28s} {v:30s} s{sd} ATE {a['rmse']:.3f} m  scale {a['scale']:.3f}  poses {r['n_poses']}  "
                  f"lost {r['vo']['n_lost']}  {r['fps']:.1f} fps", flush=True)
    first = next(iter(trajs.values()))
    # plot only variants that share the GT frames of the first for clarity
    plot = {"ground truth": first["gt"]}
    for v, tj in trajs.items():
        plot[v] = tj["est_aligned"]
    plot_trajectories(os.path.join(out_dir, f"{seq.name}_trajectories.png"), plot, seq.plot_dims,
                      f"{seq.name} (Sim(3)-aligned to GT)", seq.plot_labels)
    return results
