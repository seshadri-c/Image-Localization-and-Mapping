"""Trajectory evaluation: Umeyama Sim(3) alignment, ATE and RPE, file readers, plotting.

Monocular VO recovers motion only up to an unknown global scale, so every error here is computed *after*
a similarity (Sim(3), 7-DoF) alignment of the estimate to the ground truth. See docs/PROTOCOL.md.
"""
from __future__ import annotations

import numpy as np

from .geometry import invert_pose, rotation_angle_deg


def umeyama(src, dst, with_scale=True):
    """Least-squares similarity ``dst ~ s R src + t`` (Umeyama 1991). Inputs (N,3). Returns (s, R, t)."""
    src = np.asarray(src, float)
    dst = np.asarray(dst, float)
    n = len(src)
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    cov = xd.T @ xs / n
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    var_s = (xs ** 2).sum() / n
    s = float(np.trace(np.diag(D) @ S) / var_s) if with_scale else 1.0
    t = mu_d - s * R @ mu_s
    return s, R, t


def align_poses(poses_est, s, R, t):
    """Apply a Sim(3) to a list of 4x4 camera poses: positions are scaled/rotated/shifted, rotations rotated."""
    out = []
    for T in poses_est:
        T2 = np.eye(4)
        T2[:3, :3] = R @ T[:3, :3]
        T2[:3, 3] = s * R @ T[:3, 3] + t
        out.append(T2)
    return out


def ate(poses_est, poses_gt, with_scale=True):
    """Absolute trajectory error (translation RMSE after Sim(3)/SE(3) alignment).

    Returns dict(rmse, mean, median, max, scale, n) and the aligned estimated poses.
    """
    pe = np.array([T[:3, 3] for T in poses_est])
    pg = np.array([T[:3, 3] for T in poses_gt])
    s, R, t = umeyama(pe, pg, with_scale)
    aligned = align_poses(poses_est, s, R, t)
    err = np.linalg.norm(np.array([T[:3, 3] for T in aligned]) - pg, axis=1)
    return dict(rmse=float(np.sqrt((err ** 2).mean())), mean=float(err.mean()), median=float(np.median(err)),
                max=float(err.max()), scale=float(s), n=int(len(err)),
                gt_length=float(np.linalg.norm(np.diff(pg, axis=0), axis=1).sum())), aligned


def rpe(poses_est_aligned, poses_gt, stamps, delta):
    """Relative pose error over pairs ``(i, j)`` with ``stamps[j] - stamps[i] >= delta`` (j = first such).

    ``stamps`` are frame indices (KITTI) or seconds (TUM). Poses must already be Sim(3)-aligned.
    Returns dict(trans_rmse, rot_rmse_deg, n_pairs, mean_gap).
    """
    stamps = np.asarray(stamps, float)
    te, re_, gaps = [], [], []
    n = len(stamps)
    j = 0
    for i in range(n):
        j = max(j, i + 1)
        while j < n and stamps[j] - stamps[i] < delta:
            j += 1
        if j >= n:
            break
        dg = invert_pose(poses_gt[i]) @ poses_gt[j]
        de = invert_pose(poses_est_aligned[i]) @ poses_est_aligned[j]
        E = invert_pose(dg) @ de
        te.append(np.linalg.norm(E[:3, 3]))
        re_.append(rotation_angle_deg(E[:3, :3]))
        gaps.append(stamps[j] - stamps[i])
    if not te:
        return dict(trans_rmse=float("nan"), rot_rmse_deg=float("nan"), n_pairs=0, mean_gap=float("nan"))
    te, re_ = np.array(te), np.array(re_)
    return dict(trans_rmse=float(np.sqrt((te ** 2).mean())), rot_rmse_deg=float(np.sqrt((re_ ** 2).mean())),
                n_pairs=int(len(te)), mean_gap=float(np.mean(gaps)))


# ---------------------------------------------------------------- readers / association
def read_kitti_poses(path):
    """KITTI odometry pose file: one 3x4 camera-to-world matrix per line (row-major)."""
    out = []
    for line in open(path):
        v = np.array(line.split(), float)
        if v.size != 12:
            continue
        T = np.eye(4)
        T[:3, :] = v.reshape(3, 4)
        out.append(T)
    return out


def quat_to_R(qx, qy, qz, qw):
    n = np.sqrt(qx * qx + qy * qy + qz * qz + qw * qw)
    qx, qy, qz, qw = qx / n, qy / n, qz / n, qw / n
    return np.array([
        [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
        [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
        [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)]])


def read_tum_trajectory(path):
    """TUM format ``timestamp tx ty tz qx qy qz qw`` -> (stamps, list of 4x4 camera poses)."""
    ts, poses = [], []
    for line in open(path):
        if line.startswith("#") or not line.strip():
            continue
        v = [float(x) for x in line.split()]
        T = np.eye(4)
        T[:3, :3] = quat_to_R(*v[4:8])
        T[:3, 3] = v[1:4]
        ts.append(v[0])
        poses.append(T)
    return np.array(ts), poses


def associate(stamps_a, stamps_b, max_diff=0.02):
    """Nearest-timestamp one-to-one association; returns index pairs (ia, ib)."""
    cands = []
    for i, ta in enumerate(stamps_a):
        j = int(np.argmin(np.abs(stamps_b - ta)))
        d = abs(stamps_b[j] - ta)
        if d < max_diff:
            cands.append((d, i, j))
    cands.sort()
    ua, ub, out = set(), set(), []
    for d, i, j in cands:
        if i in ua or j in ub:
            continue
        ua.add(i)
        ub.add(j)
        out.append((i, j))
    out.sort()
    return [p[0] for p in out], [p[1] for p in out]


def evaluate(poses_est, poses_gt, stamps, rpe_deltas):
    """Sim(3)-aligned ATE and RPE for a list of deltas {name: delta}. Returns (metrics dict, aligned poses)."""
    a, aligned = ate(poses_est, poses_gt, True)
    out = dict(ate=a)
    for name, d in rpe_deltas.items():
        out["rpe_" + name] = rpe(aligned, poses_gt, stamps, d)
    return out, aligned


def plot_trajectories(path, trajs, dims=(0, 2), title="", labels=("x [m]", "z [m]")):
    """trajs: dict name -> (N,3) aligned positions (first entry should be ground truth)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 5))
    for k, (name, P) in enumerate(trajs.items()):
        P = np.asarray(P)
        ax.plot(P[:, dims[0]], P[:, dims[1]], "k-" if k == 0 else "-", lw=2 if k == 0 else 1.3, label=name)
    ax.set_xlabel(labels[0])
    ax.set_ylabel(labels[1])
    ax.set_aspect("equal", "datalim")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
