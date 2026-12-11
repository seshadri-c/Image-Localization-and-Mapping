"""Triangulation, cheirality, reprojection error, relative scale from point-pair distance ratios."""
from __future__ import annotations

import cv2
import numpy as np

from .geometry import project


def projection_matrix(K, R, t):
    return K @ np.hstack([R, np.asarray(t, float).reshape(3, 1)])


def triangulate(K, R, t, x1, x2):
    """Triangulate pixel pairs with ``cv2.triangulatePoints``; camera 1 is the origin.

    Returns (N,3) points in camera-1 coordinates (units of ``|t|``).
    """
    x1 = np.ascontiguousarray(x1, dtype=np.float64).reshape(-1, 2)
    x2 = np.ascontiguousarray(x2, dtype=np.float64).reshape(-1, 2)
    if len(x1) == 0:
        return np.zeros((0, 3))
    P1 = projection_matrix(K, np.eye(3), np.zeros(3))
    P2 = projection_matrix(K, R, t)
    Xh = cv2.triangulatePoints(P1, P2, x1.T, x2.T)
    w = Xh[3]
    w = np.where(np.abs(w) < 1e-12, 1e-12, w)
    return (Xh[:3] / w).T


def cheirality_mask(X, R, t, max_depth=None, eps=1e-9):
    """True where the point has positive depth in camera 1 and camera 2 (and finite)."""
    X = np.atleast_2d(X)
    z1 = X[:, 2]
    z2 = (X @ R.T + np.asarray(t, float).reshape(1, 3))[:, 2]
    ok = np.isfinite(X).all(axis=1) & (z1 > eps) & (z2 > eps)
    if max_depth is not None:
        ok &= (z1 < max_depth) & (z2 < max_depth)
    return ok


def reprojection_errors(K, R, t, X, x1, x2):
    """Per-point max of the two reprojection errors in pixels."""
    e1 = np.linalg.norm(project(K, X) - x1, axis=1)
    X2 = X @ R.T + np.asarray(t, float).reshape(1, 3)
    e2 = np.linalg.norm(project(K, X2) - x2, axis=1)
    return np.maximum(e1, e2)


def triangulation_angle_deg(X, R, t):
    """Angle (degrees) subtended at each point by the two camera centres.

    Camera 1 is at the origin, camera 2 at ``C2 = -R^T t``; ``X`` is in camera-1 coordinates.
    """
    C2 = -np.asarray(R).T @ np.asarray(t, float).ravel()
    a = X
    b = X - C2.reshape(1, 3)
    c = np.sum(a * b, axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1) + 1e-300)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


def relative_scale(X_prev, X_cur, n_pairs=300, min_dist=1e-6, rng=None):
    """Ratio of metric step lengths from two point clouds of the *same* physical points.

    ``X_prev`` and ``X_cur`` are (N,3) arrays of corresponding points expressed in the same camera frame
    but in the (arbitrary) units of the previous and the current unit-length translation. The step length
    of the current motion relative to the previous one is ``median(d_prev / d_cur)`` over random point pairs
    (the distance between two physical points does not depend on the camera, so it fixes the unit).
    Returns (scale, n_pairs_used); (nan, 0) if not enough points.
    """
    n = min(len(X_prev), len(X_cur))
    if n < 3:
        return float("nan"), 0
    rng = np.random.default_rng(0) if rng is None else rng
    i = rng.integers(0, n, size=n_pairs)
    j = rng.integers(0, n, size=n_pairs)
    keep = i != j
    i, j = i[keep], j[keep]
    d_prev = np.linalg.norm(X_prev[i] - X_prev[j], axis=1)
    d_cur = np.linalg.norm(X_cur[i] - X_cur[j], axis=1)
    ok = (d_cur > min_dist) & (d_prev > min_dist)
    if ok.sum() < 3:
        return float("nan"), 0
    r = d_prev[ok] / d_cur[ok]
    return float(np.median(r)), int(ok.sum())
