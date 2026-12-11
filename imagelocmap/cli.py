"""Command line interface: ``python -m imagelocmap <command>``.

  calibrate  chessboard images -> K (+ comparison with cv2.calibrateCamera)
  pose       two images + K -> relative R, t (unit baseline) with cheirality
  vo         run visual odometry variants on a dataset and evaluate ATE/RPE
"""
from __future__ import annotations

import argparse
import glob
import json
import sys

import cv2
import numpy as np

from . import __version__


def _cmd_calibrate(a):
    from .calibration import calibrate_images, opencv_reference
    paths = sorted(sum([glob.glob(p) for p in a.images], []))
    res, used, sets = calibrate_images(paths, (a.cols, a.rows), a.square, a.dist)
    rms_cv, K_cv, d_cv = opencv_reference(sets, res.image_size, (a.cols, a.rows), a.square, a.dist)
    out = dict(views=used, K=res.K.tolist(), dist=res.dist.tolist(), rms_px=res.rms, per_view_rms=res.per_view_rms,
               K_closed_form=res.K_closed_form.tolist(), opencv=dict(K=K_cv.tolist(), rms_px=rms_cv))
    print(json.dumps(out, indent=1))


def _cmd_pose(a):
    from .tracking import detect_features, klt_track
    from .two_view import estimate_pose
    K = np.array(json.loads(a.K), float).reshape(3, 3)
    g1 = cv2.imread(a.img1, 0)
    g2 = cv2.imread(a.img2, 0)
    p1 = detect_features(g1, "sift", 1500)
    keep, p2 = klt_track(g1, g2, p1)
    res = estimate_pose(p1[keep], p2, K)
    print(json.dumps(dict(ok=res.ok, R=res.R.tolist(), t_unit=res.t.tolist(), n_tracks=int(keep.sum()),
                          n_inliers=int(res.inliers.sum()), n_in_front=int(res.front.sum()))))


def _cmd_vo(a):
    from .benchmark import VARIANTS, run_sequence_all
    from .datasets import load_kitti_odometry, load_kitti_sample, load_tum
    if a.dataset == "kitti-sample":
        seq, kind = load_kitti_sample(a.root), "kitti"
    elif a.dataset == "kitti":
        seq, kind = load_kitti_odometry(a.root, a.seq), "kitti"
    else:
        seq, kind = load_tum(a.root), "tum"
    run_sequence_all(seq, kind, a.out, a.variants or list(VARIANTS), start=0, stop=a.stop, step=a.step, seeds=tuple(a.seeds))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="imagelocmap", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calibrate")
    c.add_argument("images", nargs="+")
    c.add_argument("--cols", type=int, default=7, help="inner corners per row")
    c.add_argument("--rows", type=int, default=6, help="inner corners per column")
    c.add_argument("--square", type=float, default=1.0)
    c.add_argument("--dist", type=int, default=0, choices=[0, 1, 2], help="radial distortion coefficients to estimate")
    c.set_defaults(f=_cmd_calibrate)
    p = sub.add_parser("pose")
    p.add_argument("img1")
    p.add_argument("img2")
    p.add_argument("--K", required=True, help="JSON 3x3 (or 9-vector) intrinsics")
    p.set_defaults(f=_cmd_pose)
    v = sub.add_parser("vo")
    v.add_argument("--dataset", choices=["kitti-sample", "kitti", "tum"], required=True)
    v.add_argument("--root", required=True)
    v.add_argument("--seq", default="00")
    v.add_argument("--out", default="results/run")
    v.add_argument("--variants", nargs="*")
    v.add_argument("--stop", type=int)
    v.add_argument("--step", type=int, default=1)
    v.add_argument("--seeds", type=int, nargs="+", default=[0], help="RANSAC / pair-sampling seeds")
    v.set_defaults(f=_cmd_vo)
    a = ap.parse_args(argv)
    a.f(a)


if __name__ == "__main__":
    sys.exit(main())
