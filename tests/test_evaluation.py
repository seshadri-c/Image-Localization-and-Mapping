import numpy as np
import pytest

from imagelocmap.evaluation import align_poses, ate, associate, evaluate, rpe, umeyama
from imagelocmap.geometry import make_pose

from conftest import rodrigues


def traj(n=60, seed=0):
    rng = np.random.default_rng(seed)
    poses = []
    R = np.eye(3)
    p = np.zeros(3)
    for _ in range(n):
        R = R @ rodrigues(rng.normal(scale=0.03, size=3))
        p = p + R @ [0, 0, 1.0]
        poses.append(make_pose(R, p))
    return poses


def test_umeyama_recovers_similarity():
    rng = np.random.default_rng(0)
    P = rng.normal(size=(40, 3))
    R = rodrigues([0.3, -0.5, 0.2])
    Q = 2.7 * P @ R.T + [1, 2, 3]
    s, R2, t2 = umeyama(P, Q)
    assert abs(s - 2.7) < 1e-9 and np.allclose(R2, R, atol=1e-9) and np.allclose(t2, [1, 2, 3], atol=1e-9)


def test_ate_zero_after_alignment_of_scaled_rotated_copy():
    gt = traj()
    s, R, t = 0.37, rodrigues([0.1, 0.4, -0.2]), np.array([5.0, -1, 2])
    est = [make_pose(R @ T[:3, :3], s * R @ T[:3, 3] + t) for T in gt]
    a, aligned = ate(est, gt)
    assert a["rmse"] < 1e-9 and abs(a["scale"] - 1 / s) < 1e-9
    r = rpe(aligned, gt, np.arange(len(gt)), 5)
    assert r["trans_rmse"] < 1e-9 and r["rot_rmse_deg"] < 1e-6


def test_ate_known_noise_level():
    gt = traj(200)
    rng = np.random.default_rng(1)
    est = [make_pose(T[:3, :3], T[:3, 3] + rng.normal(scale=0.1, size=3)) for T in gt]
    a, _ = ate(est, gt)
    assert abs(a["rmse"] - 0.1 * np.sqrt(3)) < 0.03


def test_rpe_detects_drift_not_global_offset():
    gt = traj(80)
    est = [make_pose(T[:3, :3], T[:3, 3] + [0.002 * i * i, 0, 0]) for i, T in enumerate(gt)]
    out, _ = evaluate(est, gt, np.arange(80), {"5": 5})
    assert out["ate"]["rmse"] > 0.1 and 0 < out["rpe_5"]["trans_rmse"] < 2.0


def test_associate_one_to_one():
    a = np.array([0.0, 0.03, 0.06])
    b = np.array([0.001, 0.031, 5.0])
    ia, ib = associate(a, b, 0.02)
    assert ia == [0, 1] and ib == [0, 1]


def test_against_evo_if_installed(tmp_path):
    evo = pytest.importorskip("evo.core.trajectory")
    from evo.core import metrics, sync
    gt = traj(100, 3)
    rng = np.random.default_rng(2)
    est = [make_pose(T[:3, :3], 0.8 * T[:3, 3] + rng.normal(scale=0.05, size=3)) for T in gt]
    a, _ = ate(est, gt)
    t_gt = evo.PoseTrajectory3D(poses_se3=gt, timestamps=np.arange(100.0))
    t_es = evo.PoseTrajectory3D(poses_se3=est, timestamps=np.arange(100.0))
    t_es.align(t_gt, correct_scale=True)
    m = metrics.APE(metrics.PoseRelation.translation_part)
    m.process_data((t_gt, t_es))
    assert abs(m.get_statistic(metrics.StatisticsType.rmse) - a["rmse"]) < 1e-6
