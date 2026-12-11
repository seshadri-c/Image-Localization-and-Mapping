"""Two-view geometry: F / E estimation, pose decomposition and cheirality selection."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import skew
from .triangulation import cheirality_mask, triangulate


def hartley_normalize(pts):
    """Isotropic normalization: zero mean, mean distance sqrt(2). Returns (pts_n, T)."""
    p = np.asarray(pts, float)
    c = p.mean(axis=0)
    d = np.mean(np.linalg.norm(p - c, axis=1))
    s = np.sqrt(2.0) / max(d, 1e-12)
    T = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1.0]])
    return (p - c) * s, T


def _epipolar_design(x1, x2):
    # rows for x2^T F x1 = 0, F row-major
    return np.column_stack([x2[:, 0] * x1[:, 0], x2[:, 0] * x1[:, 1], x2[:, 0],
                            x2[:, 1] * x1[:, 0], x2[:, 1] * x1[:, 1], x2[:, 1],
                            x1[:, 0], x1[:, 1], np.ones(len(x1))])


def fundamental_8pt(x1, x2):
    """Normalized 8-point algorithm, ``x2^T F x1 = 0`` (pixels in, rank-2 F out)."""
    x1 = np.asarray(x1, float)
    x2 = np.asarray(x2, float)
    if len(x1) < 8:
        raise ValueError("need >= 8 correspondences")
    n1, T1 = hartley_normalize(x1)
    n2, T2 = hartley_normalize(x2)
    _, _, vt = np.linalg.svd(_epipolar_design(n1, n2))
    F = vt[-1].reshape(3, 3)
    u, s, vt = np.linalg.svd(F)
    F = u @ np.diag([s[0], s[1], 0.0]) @ vt
    F = T2.T @ F @ T1
    return F / np.linalg.norm(F)


def essential_from_fundamental(F, K1, K2=None):
    K2 = K1 if K2 is None else K2
    E = K2.T @ F @ K1
    u, _, vt = np.linalg.svd(E)
    return u @ np.diag([1.0, 1.0, 0.0]) @ vt


def essential_8pt(x1, x2, K):
    """Essential matrix from pixel correspondences via normalized 8-point on calibrated rays."""
    Ki = np.linalg.inv(K)
    h1 = (Ki @ np.column_stack([x1, np.ones(len(x1))]).T).T[:, :2]
    h2 = (Ki @ np.column_stack([x2, np.ones(len(x2))]).T).T[:, :2]
    n1, T1 = hartley_normalize(h1)
    n2, T2 = hartley_normalize(h2)
    _, _, vt = np.linalg.svd(_epipolar_design(n1, n2))
    E = T2.T @ vt[-1].reshape(3, 3) @ T1
    u, _, vt = np.linalg.svd(E)
    return u @ np.diag([1.0, 1.0, 0.0]) @ vt


def decompose_essential(E):
    """The four (R, t) candidates, R proper rotations, ``|t| = 1``."""
    u, _, vt = np.linalg.svd(E)
    if np.linalg.det(u) < 0:
        u[:, -1] *= -1
    if np.linalg.det(vt) < 0:
        vt[-1] *= -1
    W = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
    R1, R2 = u @ W @ vt, u @ W.T @ vt
    t = u[:, 2]
    return [(R1, t), (R1, -t), (R2, t), (R2, -t)]


def sampson_distance(F, x1, x2):
    """Squared first-order geometric (Sampson) error in pixels^2 for ``x2^T F x1``."""
    h1 = np.column_stack([x1, np.ones(len(x1))])
    h2 = np.column_stack([x2, np.ones(len(x2))])
    Fx1 = h1 @ F.T
    Ftx2 = h2 @ F
    num = np.sum(h2 * Fx1, axis=1) ** 2
    den = Fx1[:, 0] ** 2 + Fx1[:, 1] ** 2 + Ftx2[:, 0] ** 2 + Ftx2[:, 1] ** 2
    return num / np.maximum(den, 1e-18)


@dataclass
class PoseResult:
    R: np.ndarray          # x2 = R x1 + t
    t: np.ndarray          # unit norm
    inliers: np.ndarray    # bool mask over the input correspondences (RANSAC inliers)
    front: np.ndarray      # bool mask over the input: inlier AND in front of both cameras
    points: np.ndarray     # (N,3) triangulated in camera 1, valid where ``front``
    n_candidates_front: tuple  # number of points in front for each of the 4 candidates
    ok: bool


def select_pose_cheirality(E, x1, x2, K, mask=None, max_depth=None):
    """Pick the (R, t) among the four candidates for which most points lie in front of both cameras.

    ``x1, x2`` are pixel coordinates. Returns (R, t, front_mask, points, counts).
    """
    x1 = np.asarray(x1, float)
    x2 = np.asarray(x2, float)
    sel = np.ones(len(x1), bool) if mask is None else np.asarray(mask, bool)
    cands = decompose_essential(E)
    best = None
    counts = []
    for R, t in cands:
        X = triangulate(K, R, t, x1[sel], x2[sel])
        ok = cheirality_mask(X, R, t, max_depth=max_depth)
        counts.append(int(ok.sum()))
        if best is None or ok.sum() > best[0]:
            best = (int(ok.sum()), R, t, ok, X)
    _, R, t, ok_sel, X_sel = best
    front = np.zeros(len(x1), bool)
    pts = np.full((len(x1), 3), np.nan)
    idx = np.flatnonzero(sel)
    front[idx[ok_sel]] = True
    pts[idx] = X_sel
    return R, t / np.linalg.norm(t), front, pts, tuple(counts)


def estimate_pose(x1, x2, K, prob=0.999, threshold=1.0, min_front_frac=0.5, solver="own"):
    """Relative pose from pixel correspondences (5-point RANSAC essential matrix).

    ``solver='own'`` uses our cheirality selection over the four decompositions,
    ``solver='cv2'`` uses ``cv2.recoverPose`` (kept as the baseline).
    Returns ``PoseResult`` (``ok=False`` when the estimate is degenerate).
    """
    x1 = np.ascontiguousarray(x1, dtype=np.float64).reshape(-1, 2)
    x2 = np.ascontiguousarray(x2, dtype=np.float64).reshape(-1, 2)
    n = len(x1)
    empty = PoseResult(np.eye(3), np.array([0, 0, 1.0]), np.zeros(n, bool), np.zeros(n, bool),
                       np.full((n, 3), np.nan), (0, 0, 0, 0), False)
    if n < 8:
        return empty
    E, m = cv2.findEssentialMat(x1, x2, K, method=cv2.RANSAC, prob=prob, threshold=threshold)
    if E is None or E.shape != (3, 3):  # OpenCV may stack several solutions; keep the first
        if E is None or E.shape[0] < 3:
            return empty
        E = E[:3]
    inl = m.ravel().astype(bool)
    if inl.sum() < 8:
        return empty
    if solver == "cv2":
        _, R, t, m2 = cv2.recoverPose(E, x1[inl], x2[inl], K)
        front = np.zeros(n, bool)
        front[np.flatnonzero(inl)[m2.ravel() > 0]] = True
        X = triangulate(K, R, t.ravel(), x1, x2)
        return PoseResult(R, t.ravel(), inl, front, X, (0, 0, 0, 0), bool(front.sum() >= 8))
    R, t, front, pts, counts = select_pose_cheirality(E, x1, x2, K, mask=inl)
    ok = front.sum() >= max(8, min_front_frac * inl.sum())
    return PoseResult(R, t, inl, front, pts, counts, bool(ok))


def essential_from_pose(R, t):
    return skew(t) @ R
