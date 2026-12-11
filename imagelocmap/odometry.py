"""Monocular visual odometry: KLT/ORB front-end, keyframes, essential-matrix pose, triangulated scale."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Callable, Iterable, Optional

import cv2
import numpy as np

from .geometry import invert_pose, make_pose, project
from .tracking import KLTFrontend, ORBFrontend
from .triangulation import (cheirality_mask, reprojection_errors, relative_scale,
                            triangulation_angle_deg)
from .two_view import estimate_pose


@dataclass
class VOConfig:
    frontend: str = "klt"          # 'klt' (SIFT init + KLT) | 'orb' (ORB detect + descriptor matching)
    detector: str = "sift"         # detector for the klt front-end: 'sift' | 'gftt'
    pose_solver: str = "own"       # 'own' (cheirality selection implemented here) | 'cv2' (recoverPose)
    scale: str = "triangulation"   # 'triangulation' | 'unit' (|t|=1 each step) | 'oracle' (GT step length)
    keyframes: str = "adaptive"    # 'adaptive' | 'every' (estimate against previous frame every time)
    max_features: int = 1500
    min_tracks: int = 500          # re-detect below this many tracks (README value)
    min_pose_points: int = 30      # correspondences needed to attempt a pose
    min_inliers: int = 25
    min_parallax_px: float = 6.0   # keyframe: median pixel displacement since the last keyframe
    max_gap: int = 15              # frames without an accepted keyframe before declaring tracking lost
    ransac_prob: float = 0.999
    ransac_thresh: float = 1.0
    back_thresh: float = 1.0
    min_kf_tri_angle_deg: float = 0.0  # optional (off): median triangulation angle of the inliers a keyframe must reach
    min_tri_angle_deg: float = 0.75   # points used for scale must have at least this triangulation angle
    max_reproj_px: float = 2.0
    min_scale_points: int = 12
    scale_clip: tuple = (0.2, 5.0)   # accepted range of the step-to-step scale ratio
    seed: int = 0


@dataclass
class VOResult:
    frame_ids: list
    T_wc: list                     # camera poses (4x4), first keyframe = identity, arbitrary global scale
    info: dict


class VisualOdometry:
    """Frame-to-keyframe monocular VO.

    Per frame: track points (ids are preserved), and when the median parallax relative to the last
    keyframe exceeds ``min_parallax_px`` (or tracks run out) estimate the pose keyframe -> current with a
    RANSAC essential matrix, select the physically valid decomposition by cheirality, triangulate, and
    obtain the step length from the ratio of distances between the same 3-D points triangulated at the
    previous keyframe pair (``relative_scale``).
    """

    def __init__(self, K, cfg: Optional[VOConfig] = None, gt_step: Optional[Callable[[int, int], float]] = None):
        self.K = np.asarray(K, float)
        self.cfg = cfg or VOConfig()
        self.gt_step = gt_step
        self.fe = (ORBFrontend(self.cfg.max_features) if self.cfg.frontend == "orb"
                   else KLTFrontend(self.cfg.detector, self.cfg.max_features, self.cfg.back_thresh))
        self.rng = np.random.default_rng(self.cfg.seed)
        self.stats = dict(n_keyframes=0, n_lost=0, n_rejected=0, n_low_angle=0, n_scale_fallback=0, n_frames=0,
                          scale_pairs=[], tracks=[], inliers=[], scale_ratios=[], steps=[])
        self._prev_gray = None
        self.next_id = 0

    # --- state helpers -------------------------------------------------------------------------
    def _add_points(self, gray, pts_have):
        new, desc = self.fe.detect(gray, pts_have)
        if len(new) == 0:
            return
        ids = np.arange(self.next_id, self.next_id + len(new))
        self.next_id += len(new)
        self.ids = np.concatenate([self.ids, ids])
        self.pts = np.vstack([self.pts, new]) if len(self.pts) else new
        self.kf_pts = np.vstack([self.kf_pts, new]) if len(self.kf_pts) else new.copy()
        self.kf_has = np.concatenate([self.kf_has, np.zeros(len(new), bool)])  # no keyframe observation yet
        if desc is not None:
            self.desc = np.vstack([self.desc, desc]) if self.desc is not None and len(self.desc) else desc

    def start(self, frame_id, gray):
        self.ids = np.zeros(0, int)
        self.pts = np.zeros((0, 2), np.float32)
        self.kf_pts = np.zeros((0, 2), np.float32)    # position at the last keyframe
        self.kf_has = np.zeros(0, bool)               # point existed at the last keyframe
        self.desc = None
        self._add_points(gray, None)
        self._reset_keyframe(gray)
        self.T_wc = np.eye(4)
        self.kf_id = frame_id
        self.frame_ids = [frame_id]
        self.poses = [np.eye(4)]
        self.L = 1.0                    # current step length (units of the first step)
        self.prev_cloud = None          # (ids, X in the previous keyframe's frame, unit translation)
        self.prev_rel = None            # (R, t_unit) of the previous accepted step
        self.last_motion = None
        self._prev_gray = gray
        self.since_kf = 0
        self.kf_index = 0

    # --- main step -----------------------------------------------------------------------------
    def process(self, frame_id, gray):
        cfg = self.cfg
        self.stats["n_frames"] += 1
        keep, new_pts, new_desc = self.fe.track(self._prev_gray, gray, self.pts, self.desc)
        self.ids, self.kf_pts, self.kf_has = self.ids[keep], self.kf_pts[keep], self.kf_has[keep]
        self.pts = new_pts
        self.desc = new_desc
        self._prev_gray = gray
        self.since_kf += 1
        self.stats["tracks"].append(int(len(self.pts)))

        both = self.kf_has
        n_pair = int(both.sum())
        if n_pair >= 1:
            disp = np.linalg.norm(self.pts[both] - self.kf_pts[both], axis=1)
            parallax = float(np.median(disp))
        else:
            parallax = 0.0
        # keyframe criteria: enough parallax, or the shared tracks are running out while some parallax exists
        want_kf = (cfg.keyframes == "every" or parallax >= cfg.min_parallax_px
                   or (n_pair < 3 * cfg.min_pose_points and parallax >= 2.0))
        accepted = False
        if want_kf and n_pair >= cfg.min_pose_points:
            accepted = self._try_keyframe(frame_id, gray, both)
            if not accepted:
                self.stats["n_rejected"] += 1
        if not accepted and (self.since_kf > cfg.max_gap or n_pair < cfg.min_pose_points):
            self._declare_lost(frame_id, gray)
            accepted = True
        if len(self.pts) < cfg.min_tracks:
            self._add_points(gray, self.pts)
        return accepted

    def _step_length(self, R, t, x1, x2, X, front, kf_ids):
        cfg = self.cfg
        if cfg.scale == "unit":
            return 1.0, "unit"
        if cfg.scale == "oracle":
            return float(self.gt_step(self.kf_id, self._cur_id)), "oracle"
        # triangulation-based relative scale against the previous keyframe pair
        good = front.copy()
        err = np.full(len(x1), np.inf)
        err[good] = reprojection_errors(self.K, R, t, X[good], x1[good], x2[good])
        good &= err < cfg.max_reproj_px
        ang = np.zeros(len(x1))
        ang[good] = triangulation_angle_deg(X[good], R, t)
        good &= ang >= cfg.min_tri_angle_deg
        self._cur_cloud = (kf_ids[good], X[good])  # unit-translation units, camera = old keyframe
        if self.prev_cloud is None:
            return self.L, "init"
        p_ids, p_X = self.prev_cloud
        common, ia, ib = np.intersect1d(p_ids, kf_ids[good], return_indices=True)
        if len(common) < cfg.min_scale_points:
            self.stats["n_scale_fallback"] += 1
            return self.L, "fallback"
        s, n_used = relative_scale(p_X[ia], X[good][ib], rng=self.rng)
        if not np.isfinite(s) or not (cfg.scale_clip[0] <= s <= cfg.scale_clip[1]):
            self.stats["n_scale_fallback"] += 1
            return self.L, "fallback"
        self.stats["scale_pairs"].append(int(n_used))
        self.stats["scale_ratios"].append((self._cur_id, float(s)))
        return self.L * s, "tri"

    def _try_keyframe(self, frame_id, gray, both):
        cfg = self.cfg
        self._cur_id = frame_id
        x1 = self.kf_pts[both].astype(np.float64)
        x2 = self.pts[both].astype(np.float64)
        ids = self.ids[both]
        res = estimate_pose(x1, x2, self.K, cfg.ransac_prob, cfg.ransac_thresh, solver=cfg.pose_solver)
        self.stats["inliers"].append(int(res.inliers.sum()))
        if not res.ok or res.inliers.sum() < cfg.min_inliers:
            return False
        if cfg.keyframes == "adaptive" and cfg.min_kf_tri_angle_deg > 0:
            # pixel parallax alone cannot tell baseline from rotation; require real triangulation angle
            ang = triangulation_angle_deg(res.points[res.front], res.R, res.t)
            if len(ang) == 0 or np.median(ang) < cfg.min_kf_tri_angle_deg:
                self.stats["n_low_angle"] += 1
                return False
        self._cur_cloud = None
        L, how = self._step_length(res.R, res.t, x1, x2, res.points, res.front, ids)
        # relative camera motion keyframe -> current: x_cur = R x_kf + L t  =>  T_cur<-kf
        T_cur_kf = make_pose(res.R, L * res.t)
        self.T_wc = self.T_wc @ invert_pose(T_cur_kf)
        self.L = L
        # the cloud for the next scale ratio, re-expressed in the *new* keyframe's frame (units of |t|=1)
        if self._cur_cloud is not None:
            c_ids, c_X = self._cur_cloud
            self.prev_cloud = (c_ids, c_X @ res.R.T + res.t.reshape(1, 3))
        elif cfg.scale == "triangulation":
            self.prev_cloud = None
        self.last_motion = (res.R, res.t, L)
        self.stats["steps"].append((self.kf_id, frame_id, float(L)))
        self.stats["n_keyframes"] += 1
        self.frame_ids.append(frame_id)
        self.poses.append(self.T_wc.copy())
        self._reset_keyframe(gray)
        self.kf_id = frame_id
        return True

    def _reset_keyframe(self, gray):
        self.kf_pts = self.pts.copy()
        self.kf_has = np.ones(len(self.pts), bool)
        self.kf_gray = gray
        self.since_kf = 0

    def _declare_lost(self, frame_id, gray):
        """Tracking failed: continue with constant velocity (if any) and restart the track set."""
        self.stats["n_lost"] += 1
        if self.last_motion is not None:
            R, t, L = self.last_motion
            self.T_wc = self.T_wc @ invert_pose(make_pose(R, L * t))
        self.frame_ids.append(frame_id)
        self.poses.append(self.T_wc.copy())
        self.prev_cloud = None
        self.ids = np.zeros(0, int)
        self.pts = np.zeros((0, 2), np.float32)
        self.kf_pts = np.zeros((0, 2), np.float32)
        self.kf_has = np.zeros(0, bool)
        self.desc = None
        self._add_points(gray, None)
        self._reset_keyframe(gray)
        self.kf_id = frame_id


def run_vo(frames: Iterable, K, cfg: Optional[VOConfig] = None, gt_step=None, verbose=False) -> VOResult:
    """Run VO over an iterable of ``(frame_id, gray_image)``."""
    vo = VisualOdometry(K, cfg, gt_step)
    cv2.setRNGSeed(vo.cfg.seed)   # OpenCV's global RNG (RANSAC sampling) is seeded too
    first = True
    for fid, gray in frames:
        if first:
            vo.start(fid, gray)
            first = False
        else:
            vo.process(fid, gray)
    info = dict(config=asdict(vo.cfg), **{k: v for k, v in vo.stats.items() if k not in ("scale_pairs", "tracks", "inliers", "scale_ratios", "steps")})
    info["median_tracks"] = float(np.median(vo.stats["tracks"])) if vo.stats["tracks"] else 0.0
    info["median_inliers"] = float(np.median(vo.stats["inliers"])) if vo.stats["inliers"] else 0.0
    info["median_scale_pairs"] = float(np.median(vo.stats["scale_pairs"])) if vo.stats["scale_pairs"] else 0.0
    info["_scale_ratios"] = vo.stats["scale_ratios"]
    info["_steps"] = vo.stats["steps"]
    return VOResult(vo.frame_ids, vo.poses, info)
