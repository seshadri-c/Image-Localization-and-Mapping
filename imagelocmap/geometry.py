"""Small rigid-body / projective helpers shared by all modules.

Conventions (used everywhere in this package):
  * A pose ``T_ab`` is a 4x4 matrix mapping coordinates of frame ``b`` into frame ``a``:
    ``x_a = T_ab @ x_b``.  ``T_wc`` is therefore the camera pose in the world.
  * Two-view geometry: ``x2 = R @ x1 + t`` for a 3-D point expressed in camera 1 / camera 2,
    and ``x2_h^T F x1_h = 0``, ``x2n^T E x1n = 0`` with ``E = [t]_x R``.
"""
from __future__ import annotations

import numpy as np


def skew(v):
    v = np.asarray(v, dtype=float).ravel()
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def make_pose(R, t):
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = np.asarray(t, dtype=float).ravel()
    return T


def invert_pose(T):
    R, t = T[:3, :3], T[:3, 3]
    return make_pose(R.T, -R.T @ t)


def rotation_angle_deg(R):
    """Geodesic angle of a rotation matrix in degrees."""
    c = (np.trace(R) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def rotation_error_deg(R_a, R_b):
    return rotation_angle_deg(R_a.T @ R_b)


def direction_error_deg(t_a, t_b):
    """Angle between two translation directions (sign matters)."""
    a = np.asarray(t_a, float).ravel()
    b = np.asarray(t_b, float).ravel()
    c = a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-300)
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def euler_zyx_deg(R):
    """Rotation angles about x, y, z in degrees (the quantity printed by the 2020 demo)."""
    x = np.arctan2(R[2, 1], R[2, 2])
    y = np.arctan2(-R[2, 0], np.hypot(R[2, 1], R[2, 2]))
    z = np.arctan2(R[1, 0], R[0, 0])
    return np.degrees([x, y, z])


def project(K, X):
    """Pinhole projection of (N,3) camera-frame points -> (N,2) pixels."""
    X = np.atleast_2d(X)
    x = (K @ X.T).T
    return x[:, :2] / x[:, 2:3]


def to_normalized(K, pts):
    """Pixels (N,2) -> normalized image coordinates (N,2)."""
    p = np.atleast_2d(pts).astype(float)
    return np.column_stack([(p[:, 0] - K[0, 2]) / K[0, 0] - K[0, 1] * (p[:, 1] - K[1, 2]) / (K[0, 0] * K[1, 1]),
                            (p[:, 1] - K[1, 2]) / K[1, 1]])
