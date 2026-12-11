import glob
import os

import cv2
import numpy as np
import pytest

from imagelocmap.calibration import (calibrate, calibrate_images, chessboard_object_points, homography_dlt,
                                     intrinsics_closed_form, opencv_reference)

from conftest import rodrigues

HERE = os.path.dirname(os.path.dirname(__file__))
IMGS = sorted(glob.glob(os.path.join(HERE, "legacy", "camera_localization", "DATA", "CALLIBRATION", "*.jpeg")))


def synth_views(K, nviews=6, noise=0.0, seed=0, k1=0.0):
    rng = np.random.default_rng(seed)
    obj = chessboard_object_points((7, 6), 1.0)
    sets = []
    for _ in range(nviews):
        R = rodrigues(rng.normal(scale=0.35, size=3))
        t = np.array([-3.0, -2.5, 0]) + rng.normal(scale=0.4, size=3) + [0, 0, 14]
        Xc = obj @ R.T + t
        x, y = Xc[:, 0] / Xc[:, 2], Xc[:, 1] / Xc[:, 2]
        f = 1 + k1 * (x * x + y * y)
        pts = np.column_stack([K[0, 0] * x * f + K[0, 2], K[1, 1] * y * f + K[1, 2]])
        sets.append(pts + rng.normal(scale=noise, size=pts.shape))
    return sets


def test_homography_dlt_exact():
    K = np.array([[800.0, 0, 400], [0, 790, 300], [0, 0, 1]])
    c = synth_views(K, 1)[0]
    obj = chessboard_object_points()[:, :2]
    H = homography_dlt(obj, c)
    p = (H @ np.column_stack([obj, np.ones(len(obj))]).T).T
    assert np.abs(p[:, :2] / p[:, 2:] - c).max() < 1e-8


def test_closed_form_recovers_K_noise_free():
    K = np.array([[800.0, 0, 400], [0, 790, 300], [0, 0, 1]])
    sets = synth_views(K, 5)
    obj = chessboard_object_points()[:, :2]
    K0 = intrinsics_closed_form([homography_dlt(obj, c) for c in sets])
    assert np.abs(K0 - K).max() < 1e-4


def test_calibrate_with_noise_within_three_percent():
    K = np.array([[800.0, 0, 400], [0, 790, 300], [0, 0, 1]])
    res = calibrate(synth_views(K, 8, noise=0.3, seed=1), image_size=(800, 600))
    # a small (7x6 unit) board seen from far away constrains the focal length weakly: 3 % is the stated tolerance
    assert abs(res.K[0, 0] / 800 - 1) < 0.03 and abs(res.K[1, 1] / 790 - 1) < 0.03
    assert abs(res.K[0, 2] - 400) < 8 and abs(res.K[1, 2] - 300) < 8
    assert 0.2 < res.rms < 0.45                       # the injected noise is 0.3 px per axis -> rms ~0.42 px


def test_matches_opencv_on_synthetic_views():
    K = np.array([[800.0, 0, 400], [0, 790, 300], [0, 0, 1]])
    sets = synth_views(K, 8, noise=0.3, seed=2)
    res = calibrate(sets, image_size=(800, 600))
    rms_cv, K_cv, _ = opencv_reference(sets, (800, 600))
    assert abs(res.rms - rms_cv) < 0.02
    assert np.abs(res.K - K_cv).max() < 1.0


@pytest.mark.skipif(len(IMGS) < 3, reason="chessboard images not present")
def test_real_chessboard_images_reprojection_vs_opencv():
    res, used, sets = calibrate_images(IMGS)
    assert len(used) >= 3
    rms_cv, K_cv, _ = opencv_reference(sets, res.image_size)
    # Our full refinement of the same model must reach (within noise) OpenCV's reprojection error.
    assert res.rms <= rms_cv * 1.05 + 0.02
    assert res.rms < 1.0
    assert abs(res.K[0, 0] / K_cv[0, 0] - 1) < 0.02
