import numpy as np
import pytest

from imagelocmap.geometry import direction_error_deg, rotation_error_deg
from imagelocmap.triangulation import cheirality_mask, relative_scale, reprojection_errors, triangulate, triangulation_angle_deg
from imagelocmap.two_view import (decompose_essential, essential_8pt, essential_from_fundamental, estimate_pose,
                                  fundamental_8pt, sampson_distance, select_pose_cheirality)

from conftest import K, make_scene


def test_eight_point_noise_free_exact():
    s = make_scene(1, n=50)
    E = essential_8pt(s["x1"], s["x2"], K)
    R, t, front, X, counts = select_pose_cheirality(E, s["x1"], s["x2"], K)
    assert rotation_error_deg(R, s["R"]) < 1e-6
    assert direction_error_deg(t, s["t"]) < 1e-6
    assert front.all()


def test_fundamental_epipolar_constraint():
    s = make_scene(2, n=60)
    F = fundamental_8pt(s["x1"], s["x2"])
    assert np.linalg.matrix_rank(F, tol=1e-9) == 2
    assert np.sqrt(sampson_distance(F, s["x1"], s["x2"])).max() < 1e-6
    E = essential_from_fundamental(F, K)
    assert np.allclose(np.linalg.svd(E)[1], [1, 1, 0], atol=1e-6)


def test_four_candidates_and_cheirality_picks_truth():
    s = make_scene(3, n=100)
    E = essential_8pt(s["x1"], s["x2"], K)
    cands = decompose_essential(E)
    assert len(cands) == 4 and all(abs(np.linalg.det(R) - 1) < 1e-9 for R, _ in cands)
    R, t, front, X, counts = select_pose_cheirality(E, s["x1"], s["x2"], K)
    assert max(counts) == 100 and sorted(counts)[-2] < 100       # exactly one candidate is physically valid
    assert direction_error_deg(t, s["t"]) < 1e-6                 # the sign of t is resolved


def test_triangulation_noise_free_and_cheirality_mask():
    s = make_scene(4, n=80)
    X = triangulate(K, s["R"], s["t"], s["x1"], s["x2"])
    assert np.abs(X - s["X"]).max() < 1e-6 * np.abs(s["X"]).max() * 100
    assert cheirality_mask(X, s["R"], s["t"]).all()
    assert reprojection_errors(K, s["R"], s["t"], X, s["x1"], s["x2"]).max() < 1e-6
    P = np.array([[0.0, 0, 5], [0, 0, -5], [0, 0, 0.5], [np.nan, 0, 1]])   # ok, behind both, behind cam 2 only, invalid
    assert cheirality_mask(P, np.eye(3), np.array([0, 0, -1.0])).tolist() == [True, False, False, False]
    assert (triangulation_angle_deg(X, s["R"], s["t"]) > 0).all()


# ---- stated tolerances (medians over seeds, so one unlucky RANSAC draw cannot fail the suite)
def _errs(noise, outliers, seeds=range(15), **kw):
    r, tt, ok = [], [], 0
    for sd in seeds:
        s = make_scene(sd, n=300, noise=noise, outlier_frac=outliers, **kw)
        res = estimate_pose(s["x1"], s["x2"], K)
        ok += res.ok
        r.append(rotation_error_deg(res.R, s["R"]))
        tt.append(direction_error_deg(res.t, s["t"]))
    return np.array(r), np.array(tt), ok


def test_ransac_noise_free_recovers_pose():
    r, t, ok = _errs(0.0, 0.0)
    assert ok == 15
    assert r.max() < 0.05 and t.max() < 0.1          # degrees


def test_ransac_with_pixel_noise_and_outliers():
    r, t, ok = _errs(0.5, 0.2)                        # 0.5 px Gaussian noise, 20 % gross outliers
    assert ok == 15
    assert np.median(r) < 0.3 and r.max() < 1.0       # rotation: median < 0.3 deg, worst < 1 deg
    assert np.median(t) < 3.0 and t.max() < 8.0       # translation direction (weaker, baseline/depth ~ 0.1)


def test_estimate_pose_cv2_solver_agrees():
    s = make_scene(7, n=200, noise=0.3)
    a = estimate_pose(s["x1"], s["x2"], K, solver="own")
    b = estimate_pose(s["x1"], s["x2"], K, solver="cv2")
    assert rotation_error_deg(a.R, b.R) < 0.2 and direction_error_deg(a.t, b.t) < 2.0


def test_relative_scale_noise_free_and_noisy():
    # two physical clouds; the "previous" one is expressed in units that are 2.5x smaller than the current one
    rng = np.random.default_rng(0)
    P = rng.uniform(-5, 5, size=(120, 3)) + [0, 0, 10]
    s, n = relative_scale(P / 2.5 * 1.0, P / 1.0)   # |t_cur|/|t_prev| ... d_prev/d_cur = 1/2.5
    assert n > 100 and abs(s - 1 / 2.5) < 1e-9
    noisy = P + rng.normal(scale=0.05, size=P.shape)
    s2, _ = relative_scale(P / 2.5, noisy, rng=np.random.default_rng(1))
    assert abs(s2 * 2.5 - 1) < 0.02
    assert np.isnan(relative_scale(P[:2], P[:2])[0])


def test_two_step_scale_from_synthetic_triangulation():
    """Triangulate the same points from two motions of different length; recover the length ratio."""
    from conftest import rodrigues
    rng = np.random.default_rng(5)
    X = np.column_stack([rng.uniform(-4, 4, 200), rng.uniform(-3, 3, 200), rng.uniform(6, 16, 200)])
    def proj(P):
        h = (K @ P.T).T
        return h[:, :2] / h[:, 2:3]
    R1, t1 = rodrigues([0.0, 0.02, 0.0]), np.array([0.1, 0.0, 1.0])            # |t| = 1.005 (previous step)
    R2, t2 = rodrigues([0.0, -0.03, 0.0]), np.array([0.0, 0.05, 1.8])          # |t| = 1.80  (current step)
    noise = lambda: rng.normal(scale=0.3, size=(200, 2))
    # previous pair: (A -> B); current pair: (B -> C); both give points in the frame of B after re-expression
    A = X
    B = X @ R1.T + t1
    C = B @ R2.T + t2
    x_a, x_b, x_c = proj(A) + noise(), proj(B) + noise(), proj(C) + noise()
    Xb_prev_frameA = triangulate(K, R1, t1 / np.linalg.norm(t1), x_a, x_b)      # unit translation, frame A
    Xb_prev = Xb_prev_frameA @ R1.T + t1 / np.linalg.norm(t1)                    # -> frame B, units |t1|
    Xb_cur = triangulate(K, R2, t2 / np.linalg.norm(t2), x_b, x_c)               # frame B, units |t2|
    s, _ = relative_scale(Xb_prev, Xb_cur, rng=np.random.default_rng(0))
    true = np.linalg.norm(t2) / np.linalg.norm(t1)
    assert abs(s - true) / true < 0.05
