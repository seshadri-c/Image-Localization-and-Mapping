"""Feature detection, KLT tracking with forward-backward check, and ORB matching."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

LK_PARAMS = dict(winSize=(21, 21), maxLevel=3,
                 criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))


def _spread_mask(shape, pts, radius):
    mask = np.full(shape[:2], 255, np.uint8)
    for x, y in np.asarray(pts, float).reshape(-1, 2):
        cv2.circle(mask, (int(round(x)), int(round(y))), int(radius), 0, -1)
    return mask


def detect_features(gray, kind="sift", max_features=1500, existing=None, min_dist=8):
    """Detect up to ``max_features`` strongest keypoints, avoiding ``min_dist`` around ``existing``.

    ``kind``: ``sift`` (README default), ``gftt`` (Shi-Tomasi) or ``orb``.
    Returns (N,2) float32 pixel coordinates.
    """
    mask = None if existing is None or len(existing) == 0 else _spread_mask(gray.shape, existing, min_dist)
    if kind == "gftt":
        p = cv2.goodFeaturesToTrack(gray, max_features, 0.01, min_dist, mask=mask)
        return np.zeros((0, 2), np.float32) if p is None else p.reshape(-1, 2).astype(np.float32)
    det = cv2.SIFT_create(nfeatures=max_features) if kind == "sift" else cv2.ORB_create(nfeatures=max_features)
    kps = det.detect(gray, mask)
    kps = sorted(kps, key=lambda k: -k.response)[:max_features]
    return np.array([k.pt for k in kps], np.float32).reshape(-1, 2)


def klt_track(prev_gray, cur_gray, prev_pts, back_thresh=1.0, lk_params=None):
    """Pyramidal KLT (21x21, 3 levels) with a backward consistency check.

    A point is kept only if the forward track succeeded, stays inside the image and the point tracked back
    to the previous frame lands within ``back_thresh`` pixels (max-norm) of where it started.
    Unlike the 2020 prototype there is no fallback to unchecked tracks when few survive: the caller decides.
    Returns (keep_mask over input, cur_pts for the kept points).
    """
    lk = LK_PARAMS if lk_params is None else lk_params
    p0 = np.ascontiguousarray(prev_pts, np.float32).reshape(-1, 1, 2)
    if len(p0) == 0:
        return np.zeros(0, bool), np.zeros((0, 2), np.float32)
    p1, st1, _ = cv2.calcOpticalFlowPyrLK(prev_gray, cur_gray, p0, None, **lk)
    p0b, st2, _ = cv2.calcOpticalFlowPyrLK(cur_gray, prev_gray, p1, None, **lk)
    d = np.abs(p0 - p0b).reshape(-1, 2).max(axis=1)
    h, w = cur_gray.shape[:2]
    p1 = p1.reshape(-1, 2)
    inside = (p1[:, 0] >= 0) & (p1[:, 0] < w - 1) & (p1[:, 1] >= 0) & (p1[:, 1] < h - 1)
    keep = (st1.ravel() == 1) & (st2.ravel() == 1) & (d < back_thresh) & inside
    return keep, p1[keep].astype(np.float32)


def orb_describe(gray, max_features=2000, existing=None, min_dist=8, orb=None):
    orb = orb or cv2.ORB_create(nfeatures=max_features)
    mask = None if existing is None or len(existing) == 0 else _spread_mask(gray.shape, existing, min_dist)
    kps, desc = orb.detectAndCompute(gray, mask)
    if desc is None:
        return np.zeros((0, 2), np.float32), np.zeros((0, 32), np.uint8)
    return np.array([k.pt for k in kps], np.float32), desc


def match_descriptors(desc_a, desc_b, ratio=0.8, max_hamming=64):
    """Hamming nearest-neighbour matching with Lowe ratio test and one-to-one enforcement.

    Returns (idx_a, idx_b) integer arrays.
    """
    if len(desc_a) == 0 or len(desc_b) < 2:
        return np.zeros(0, int), np.zeros(0, int)
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    knn = bf.knnMatch(desc_a, desc_b, k=2)
    best = {}
    for pair in knn:
        if len(pair) < 2:
            continue
        m, n = pair
        if m.distance < ratio * n.distance and m.distance <= max_hamming:
            if m.trainIdx not in best or m.distance < best[m.trainIdx][0]:
                best[m.trainIdx] = (m.distance, m.queryIdx)
    if not best:
        return np.zeros(0, int), np.zeros(0, int)
    ib = np.array(list(best.keys()))
    ia = np.array([best[k][1] for k in ib])
    order = np.argsort(ia)
    return ia[order], ib[order]


@dataclass
class KLTFrontend:
    """Tracks a point set frame to frame with KLT; detection by SIFT/GFTT."""
    detector: str = "sift"
    max_features: int = 1500
    back_thresh: float = 1.0
    min_dist: int = 8
    name: str = "klt"

    def detect(self, gray, existing=None):
        return detect_features(gray, self.detector, self.max_features, existing, self.min_dist), None

    def track(self, prev_gray, cur_gray, pts, state):
        keep, new = klt_track(prev_gray, cur_gray, pts, self.back_thresh)
        return keep, new, None


@dataclass
class ORBFrontend:
    """ORB detection + Hamming descriptor matching as a drop-in replacement for the KLT tracker.

    The state carried between frames is the descriptor of each tracked point (from its latest observation).
    """
    max_features: int = 2000
    ratio: float = 0.8
    min_dist: int = 8
    name: str = "orb"
    _orb: object = field(default=None, repr=False)

    def __post_init__(self):
        self._orb = cv2.ORB_create(nfeatures=self.max_features)

    def detect(self, gray, existing=None):
        pts, desc = orb_describe(gray, self.max_features, existing, self.min_dist, self._orb)
        return pts, desc

    def track(self, prev_gray, cur_gray, pts, state):
        cur_pts, cur_desc = orb_describe(cur_gray, self.max_features, None, self.min_dist, self._orb)
        ia, ib = match_descriptors(state, cur_desc, self.ratio)
        keep = np.zeros(len(pts), bool)
        keep[ia] = True
        return keep, cur_pts[ib].astype(np.float32), cur_desc[ib]
