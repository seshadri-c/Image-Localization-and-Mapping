import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

K = np.array([[700.0, 0, 320.0], [0, 700.0, 240.0], [0, 0, 1.0]])


def rodrigues(w):
    import cv2
    return cv2.Rodrigues(np.asarray(w, float))[0]


def make_scene(seed, n=300, rot_deg=6.0, baseline=1.0, noise=0.0, outlier_frac=0.0):
    """Random 3-D points in front of two cameras with known relative motion ``x2 = R x1 + t``."""
    rng = np.random.default_rng(seed)
    X = np.column_stack([rng.uniform(-4, 4, n), rng.uniform(-3, 3, n), rng.uniform(5, 15, n)])
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    R = rodrigues(axis * np.radians(rot_deg) * rng.uniform(0.3, 1.0))
    d = rng.normal(size=3)
    d[2] = abs(d[2]) + 0.5 * np.linalg.norm(d[:2])  # mostly forward/lateral
    t = baseline * d / np.linalg.norm(d)
    x1 = (K @ X.T).T
    x1 = x1[:, :2] / x1[:, 2:3]
    X2 = X @ R.T + t
    x2 = (K @ X2.T).T
    x2 = x2[:, :2] / x2[:, 2:3]
    x1n = x1 + rng.normal(scale=noise, size=x1.shape) if noise else x1.copy()
    x2n = x2 + rng.normal(scale=noise, size=x2.shape) if noise else x2.copy()
    if outlier_frac:
        m = rng.random(n) < outlier_frac
        x2n[m] = rng.uniform([0, 0], [640, 480], size=(m.sum(), 2))
    return dict(X=X, R=R, t=t, x1=x1n, x2=x2n, x1_clean=x1, x2_clean=x2, K=K)


@pytest.fixture
def scene():
    return make_scene


DATA = os.environ.get("ILM_DATA", os.path.join(os.path.dirname(os.path.dirname(__file__)), "data"))
