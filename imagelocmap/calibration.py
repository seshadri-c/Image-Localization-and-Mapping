"""Zhang-style camera calibration from chessboard views (closed form + non-linear refinement).

Re-implementation of ``camera_localization/SOURCE/callibrate.py`` (kept under legacy/). Differences from the
2020 version are listed in docs/PROTOCOL.md; the main ones: sub-pixel corners are kept as floats (the old code
cast correspondences to int), the normalization no longer mutates its input, extrinsics are recovered and the
refinement optimizes intrinsics + all view poses (+ optional radial distortion) instead of only homographies.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares


def chessboard_object_points(pattern=(7, 6), square=1.0):
    """3-D corner grid on Z=0, ordered like ``cv2.findChessboardCorners`` (x fastest)."""
    cols, rows = pattern
    obj = np.zeros((rows * cols, 3), np.float64)
    obj[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square
    return obj


def find_corners(gray, pattern=(7, 6)):
    """Sub-pixel chessboard corners (N,2) float64 or None."""
    ok, c = cv2.findChessboardCorners(gray, pattern, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not ok:
        return None
    c = cv2.cornerSubPix(gray, c, (11, 11), (-1, -1),
                         (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 50, 1e-4))
    return c.reshape(-1, 2).astype(np.float64)


def _normalize(p):
    c = p.mean(0)
    s = np.sqrt(2) / np.mean(np.linalg.norm(p - c, axis=1))
    T = np.array([[s, 0, -s * c[0]], [0, s, -s * c[1]], [0, 0, 1.0]])
    return (p - c) * s, T


def homography_dlt(obj_xy, img_xy):
    """Normalized DLT homography mapping plane coordinates to pixels."""
    a, Ta = _normalize(obj_xy)
    b, Tb = _normalize(img_xy)
    rows = []
    for (X, Y), (u, v) in zip(a, b):
        rows.append([-X, -Y, -1, 0, 0, 0, u * X, u * Y, u])
        rows.append([0, 0, 0, -X, -Y, -1, v * X, v * Y, v])
    _, _, vt = np.linalg.svd(np.array(rows))
    H = np.linalg.inv(Tb) @ vt[-1].reshape(3, 3) @ Ta
    return H / H[2, 2]


def _v(H, p, q):
    return np.array([H[0, p] * H[0, q], H[0, p] * H[1, q] + H[1, p] * H[0, q], H[1, p] * H[1, q],
                     H[2, p] * H[0, q] + H[0, p] * H[2, q], H[2, p] * H[1, q] + H[1, p] * H[2, q],
                     H[2, p] * H[2, q]])


def intrinsics_closed_form(Hs):
    """Zhang (2000) closed-form K from >= 3 homographies (general skew)."""
    V = np.vstack([r for H in Hs for r in (_v(H, 0, 1), _v(H, 0, 0) - _v(H, 1, 1))])
    _, _, vt = np.linalg.svd(V)
    b = vt[-1]
    if b[0] < 0:  # B must be positive definite
        b = -b
    B11, B12, B22, B13, B23, B33 = b
    v0 = (B12 * B13 - B11 * B23) / (B11 * B22 - B12 ** 2)
    lam = B33 - (B13 ** 2 + v0 * (B12 * B13 - B11 * B23)) / B11
    alpha = np.sqrt(lam / B11)
    beta = np.sqrt(lam * B11 / (B11 * B22 - B12 ** 2))
    gamma = -B12 * alpha ** 2 * beta / lam
    u0 = gamma * v0 / beta - B13 * alpha ** 2 / lam
    return np.array([[alpha, gamma, u0], [0, beta, v0], [0, 0, 1.0]])


def extrinsics_from_homography(K, H):
    Ki = np.linalg.inv(K)
    h1, h2, h3 = H[:, 0], H[:, 1], H[:, 2]
    lam = 1.0 / np.linalg.norm(Ki @ h1)
    r1, r2 = lam * Ki @ h1, lam * Ki @ h2
    t = lam * Ki @ h3
    if t[2] < 0:   # board must be in front of the camera
        r1, r2, t = -r1, -r2, -t
    R = np.column_stack([r1, r2, np.cross(r1, r2)])
    U, _, Vt = np.linalg.svd(R)
    return U @ Vt, t


def _project(params, obj, nviews, k_dist):
    fx, fy, cx, cy = params[:4]
    d = params[4:4 + k_dist]
    out = []
    for v in range(nviews):
        rvec = params[4 + k_dist + 6 * v: 4 + k_dist + 6 * v + 3]
        tvec = params[4 + k_dist + 6 * v + 3: 4 + k_dist + 6 * v + 6]
        R, _ = cv2.Rodrigues(rvec)
        Xc = obj @ R.T + tvec
        x, y = Xc[:, 0] / Xc[:, 2], Xc[:, 1] / Xc[:, 2]
        if k_dist:
            r2 = x * x + y * y
            f = 1 + d[0] * r2 + (d[1] * r2 * r2 if k_dist > 1 else 0)
            x, y = x * f, y * f
        out.append(np.column_stack([fx * x + cx, fy * y + cy]))
    return out


@dataclass
class CalibrationResult:
    K: np.ndarray
    dist: np.ndarray            # (k1, k2) or empty
    rms: float                  # RMS reprojection error over all corners (same definition as cv2.calibrateCamera)
    per_view_rms: list
    rvecs: list
    tvecs: list
    K_closed_form: np.ndarray
    image_size: tuple


def calibrate(corner_sets, pattern=(7, 6), square=1.0, image_size=None, n_dist=0, refine=True):
    """Calibrate from a list of (N,2) corner arrays.

    ``n_dist``: number of radial distortion coefficients estimated in the refinement (0, 1 or 2).
    The closed-form K keeps skew; the refinement fixes skew to 0 (like OpenCV's default model).
    """
    obj = chessboard_object_points(pattern, square)
    Hs = [homography_dlt(obj[:, :2], c) for c in corner_sets]
    K0 = intrinsics_closed_form(Hs)
    exts = [extrinsics_from_homography(K0, H) for H in Hs]
    p0 = [K0[0, 0], K0[1, 1], K0[0, 2], K0[1, 2]] + [0.0] * n_dist
    for R, t in exts:
        p0 += list(cv2.Rodrigues(R)[0].ravel()) + list(t)
    p0 = np.array(p0)
    nv = len(corner_sets)
    imgs = np.concatenate(corner_sets)

    def resid(p):
        return (np.concatenate(_project(p, obj, nv, n_dist)) - imgs).ravel()

    p = least_squares(resid, p0, method="lm", x_scale="jac").x if refine else p0
    pr = _project(p, obj, nv, n_dist)
    per = [float(np.sqrt(np.mean(np.sum((a - c) ** 2, axis=1)))) for a, c in zip(pr, corner_sets)]
    rms = float(np.sqrt(np.mean(np.sum((np.concatenate(pr) - imgs) ** 2, axis=1))))
    K = np.array([[p[0], 0, p[2]], [0, p[1], p[3]], [0, 0, 1.0]])
    rv = [p[4 + n_dist + 6 * v: 4 + n_dist + 6 * v + 3].copy() for v in range(nv)]
    tv = [p[4 + n_dist + 6 * v + 3: 4 + n_dist + 6 * v + 6].copy() for v in range(nv)]
    return CalibrationResult(K, p[4:4 + n_dist].copy(), rms, per, rv, tv, K0, image_size or (0, 0))


def calibrate_images(paths, pattern=(7, 6), square=1.0, n_dist=0):
    sets, size, used = [], None, []
    for pth in paths:
        g = cv2.imread(pth, cv2.IMREAD_GRAYSCALE)
        if g is None:
            continue
        size = g.shape[::-1]
        c = find_corners(g, pattern)
        if c is not None:
            sets.append(c)
            used.append(pth)
    if len(sets) < 3:
        raise RuntimeError(f"only {len(sets)} usable views, need >= 3")
    return calibrate(sets, pattern, square, size, n_dist), used, sets


def opencv_reference(corner_sets, image_size, pattern=(7, 6), square=1.0, n_dist=0):
    """cv2.calibrateCamera with the matching model (zero skew, no tangential, k1[,k2], k3 fixed)."""
    obj = chessboard_object_points(pattern, square).astype(np.float32)
    flags = cv2.CALIB_ZERO_TANGENT_DIST | cv2.CALIB_FIX_K3
    if n_dist == 0:
        flags |= cv2.CALIB_FIX_K1 | cv2.CALIB_FIX_K2
    elif n_dist == 1:
        flags |= cv2.CALIB_FIX_K2
    rms, K, d, _, _ = cv2.calibrateCamera([obj] * len(corner_sets), [c.astype(np.float32).reshape(-1, 1, 2) for c in corner_sets],
                                           image_size, None, None, flags=flags)
    return float(rms), K, d.ravel()
