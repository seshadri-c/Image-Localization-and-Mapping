"""Sequence loaders: the KITTI odometry sample / full KITTI odometry, and TUM RGB-D (fr1, fr2).

No dataset is bundled; see scripts/download_data.sh. KITTI is CC BY-NC-SA 3.0, TUM RGB-D is CC BY 4.0.
"""
from __future__ import annotations

import glob
import os
from dataclasses import dataclass, field
from typing import List, Optional

import cv2
import numpy as np

from .evaluation import associate, read_kitti_poses, read_tum_trajectory

# KITTI odometry sequences 00-02 (cam0, rectified): intrinsics of the camera_matrix.py file of the 2020 code.
KITTI_00_K = np.array([[718.856, 0, 607.1928], [0, 718.856, 185.2157], [0, 0, 1.0]])

# TUM RGB-D intrinsics and radial/tangential distortion (k1 k2 p1 p2 k3) from the dataset page.
TUM_CAMERAS = {
    "fr1": (np.array([[517.3, 0, 318.6], [0, 516.5, 255.3], [0, 0, 1.0]]),
            np.array([0.2624, -0.9531, -0.0054, 0.0026, 1.1633])),
    "fr2": (np.array([[520.9, 0, 325.1], [0, 521.0, 249.7], [0, 0, 1.0]]),
            np.array([0.2312, -0.7849, -0.0033, -0.0001, 0.9172])),
}


@dataclass
class Sequence:
    name: str
    K: np.ndarray
    paths: List[str]
    stamps: np.ndarray                    # frame index (KITTI) or seconds (TUM)
    gt: list                              # per-frame 4x4 camera-to-world pose or None
    rpe_deltas: dict                      # name -> delta in the units of ``stamps``
    plot_dims: tuple = (0, 2)
    plot_labels: tuple = ("x [m]", "z [m]")
    dist: Optional[np.ndarray] = None
    _undist: object = field(default=None, repr=False)

    def __len__(self):
        return len(self.paths)

    def load(self, i):
        g = cv2.imread(self.paths[i], cv2.IMREAD_GRAYSCALE)
        if self.dist is not None:
            if self._undist is None:
                h, w = g.shape
                self._undist = cv2.initUndistortRectifyMap(self.K, self.dist, None, self.K, (w, h), cv2.CV_16SC2)
            g = cv2.remap(g, self._undist[0], self._undist[1], cv2.INTER_LINEAR)
        return g

    def frames(self, start=0, stop=None, step=1):
        stop = len(self) if stop is None else min(stop, len(self))
        for i in range(start, stop, step):
            yield i, self.load(i)

    def gt_step(self):
        """Callable giving the GT distance between two frame indices (for the *oracle* baseline only)."""
        def f(i, j):
            return float(np.linalg.norm(self.gt[i][:3, 3] - self.gt[j][:3, 3]))
        return f


def load_kitti_sample(root) -> Sequence:
    """The 151-frame sample (KITTI odometry sequence 00, frames 0-150): ``root/images/*.png`` + ``root/poses.txt``."""
    paths = sorted(glob.glob(os.path.join(root, "images", "*.png")))
    gt = read_kitti_poses(os.path.join(root, "poses.txt"))[:len(paths)]
    return Sequence("kitti00_sample_0-150", KITTI_00_K.copy(), paths, np.arange(len(paths), dtype=float), gt,
                    rpe_deltas={"10f": 10.0})


def load_kitti_odometry(root, seq="00") -> Sequence:
    """Full KITTI odometry (grayscale cam0): ``root/sequences/NN/{image_0,calib.txt}``, ``root/poses/NN.txt``."""
    paths = sorted(glob.glob(os.path.join(root, "sequences", seq, "image_0", "*.png")))
    P0 = None
    for line in open(os.path.join(root, "sequences", seq, "calib.txt")):
        if line.startswith("P0:"):
            P0 = np.array(line.split()[1:], float).reshape(3, 4)
    pose_file = os.path.join(root, "poses", seq + ".txt")
    gt = read_kitti_poses(pose_file) if os.path.exists(pose_file) else [None] * len(paths)
    return Sequence(f"kitti_{seq}", P0[:, :3].copy(), paths, np.arange(len(paths), dtype=float), gt,
                    rpe_deltas={"10f": 10.0, "100f": 100.0})


def load_tum(root) -> Sequence:
    """A TUM RGB-D sequence directory (rgb.txt, groundtruth.txt, rgb/)."""
    base = os.path.basename(os.path.abspath(root))
    cam = "fr2" if "freiburg2" in base else "fr1"
    K, dist = TUM_CAMERAS[cam]
    names, paths = [], []
    for line in open(os.path.join(root, "rgb.txt")):
        if line.startswith("#") or not line.strip():
            continue
        t, p = line.split()[:2]
        names.append(float(t))
        paths.append(os.path.join(root, p))
    stamps = np.array(names)
    gts, gposes = read_tum_trajectory(os.path.join(root, "groundtruth.txt"))
    ia, ib = associate(stamps, gts, 0.02)
    gt = [None] * len(paths)
    for i, j in zip(ia, ib):
        gt[i] = gposes[j]
    return Sequence(base.replace("rgbd_dataset_", ""), K.copy(), paths, stamps, gt,
                    rpe_deltas={"1s": 1.0}, plot_dims=(0, 1), plot_labels=("x [m]", "y [m]"), dist=dist.copy())
