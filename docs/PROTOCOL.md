# Evaluation protocol

This document says exactly what is measured, why it is the right quantity for a *monocular* pipeline, and what the
numbers cannot tell you. All numbers in `results/RESULTS.md` are produced by `scripts/run_all.sh`.

## 1. What is estimated

`imagelocmap.odometry.VisualOdometry` turns a grayscale image sequence plus intrinsics `K` into a list of camera
poses `T_wc` (4x4, camera-to-world) at *keyframes*. The first keyframe is the identity and the unit of length is
the (arbitrary) length of the first step. Nothing in the input fixes metric scale.

Pipeline (defaults in `VOConfig`; the values are the ones named in the original README, everything else was fixed
before running and **not tuned on the evaluation sequences**):

1. SIFT keypoints on the first frame, re-detected (away from existing tracks) when fewer than 500 tracks remain.
2. Pyramidal KLT, 21x21 window, 3 pyramid levels; a track survives only if the forward step succeeded, stays in the
   image and the backward track returns within 1 px.
3. A frame becomes a *keyframe* when the median pixel displacement of the tracks shared with the last keyframe is
   at least 6 px (10 px on the 30 Hz TUM data; both chosen a priori, see the sensitivity sweep in RESULTS.md), or when the
   shared tracks run low (< 90) while at least 2 px of parallax exist.
4. Keyframe -> frame pose: `cv2.findEssentialMat` (5-point RANSAC, prob 0.999, threshold 1.0 px), then **our own**
   cheirality selection among the four decompositions (triangulate the inliers with `cv2.triangulatePoints`, keep the
   candidate with most points in front of both cameras; the step is rejected if < 50 % of the inliers pass or < 8 points).
5. Step length: the inlier points are triangulated (reprojection error < 2 px, triangulation angle >= 0.75 deg); the
   same physical points were triangulated at the previous keyframe pair. The ratio of the distances between random point
   pairs (median over 300 pairs, needs >= 12 common points) is the ratio of consecutive step lengths. If it cannot be
   computed (too few common points, ratio outside [0.2, 5]) the previous step length is reused and a *scale fallback*
   is counted. The first step has length 1.
6. If no keyframe is accepted for 15 frames or the tracks run out the system is *lost*: the last relative motion is
   repeated (constant velocity) and tracking restarts.

Variants evaluated (`imagelocmap/benchmark.py`):

| name | what differs |
|---|---|
| `ours-sift-klt` | the pipeline above |
| `ours-orb` | ORB detection + Hamming descriptor matching (ratio 0.8, one-to-one) replaces SIFT + KLT; the rest is identical |
| `ours-every-frame` | no keyframe selection: every frame is related to the previous one |
| `cv2-recoverpose-unit` | baseline: same SIFT+KLT tracks, `cv2.recoverPose` for the pose, **unit step length every frame** (no scale estimate; this is what the commented-out 2020 loop reduces to) |
| `cv2-recoverpose-oracle-scale` | as above but the step length is taken from the *ground truth*. This is not a monocular method; it is an upper-bound reference that isolates the cost of scale estimation. |

## 2. The metric

Monocular scale is ambiguous, so an unaligned error is meaningless. For every method and sequence:

* Collect the keyframe poses that have a ground-truth pose (TUM: nearest GT stamp within 20 ms, one-to-one).
* **Sim(3) alignment** (Umeyama 1991, `evaluation.umeyama`): find scale `s`, rotation `R`, translation `t` minimizing the
  squared distance between estimated and GT camera *positions* over the whole trajectory.
* **ATE** = RMSE of the remaining position error, in metres of the GT scale. `align scale` is the `s` that was needed.
* **RPE** = for each keyframe `i`, the first keyframe `j` with `stamp_j - stamp_i >= delta` (KITTI: 10 frames; TUM: 1 s),
  error of the relative motion `(P_i^-1 P_j)` against the GT relative motion, after the same Sim(3): translation RMSE (m)
  and rotation RMSE (deg). RPE penalises drift locally and is insensitive to a global offset.
* Mean +- std over 5 seeds. The seed changes only RANSAC sampling and the sampling of point pairs for the scale
  estimate; the rest is deterministic, so the std measures sensitivity to those, **not** to the data.
* `evaluation.ate` is cross-checked against `evo` (pinned 1.30.4) in `tests/test_evaluation.py`.

## 3. Caveats (read before comparing numbers)

1. **The alignment uses ground truth.** It is a fit of 7 parameters to the answer, so it favours any trajectory that is
   merely shaped right. One global scale is fitted: *scale drift* within a run is not removed and shows up as error,
   which is intended, but a good ATE does not mean the metric scale was recovered.
2. **Different methods are scored on different pose sets** (keyframes only; `ours-orb` accepts fewer keyframes than
   `ours-sift-klt`, the every-frame variants score every frame). Fewer, sparser points generally make ATE lower or higher
   in unpredictable ways. Compare ATE together with the number of poses, the alignment scale and RPE.
3. **The KITTI sample is short** (151 frames, ~110 m of path in the evaluated part). KITTI's own metric (translation
   error in % and rotation error in deg/m over 100-800 m segments) needs the full sequences, which are registration-gated
   and which we did not download; ATE on 150 frames is **not comparable** to KITTI leaderboard numbers or to published ATE
   values of other systems on full sequences. The code path for full KITTI (`--dataset kitti`) exists but was **not run**.
4. **TUM RGB-D** sequences are 30 Hz handheld, indoor, much smaller (a few metres); ATE is in metres of that scene
   and cannot be compared with KITTI. Images are undistorted with the published coefficients before processing.
5. **No loop closure, no mapping, no bundle adjustment.** This is open-loop frame-to-keyframe odometry; drift is expected
   and grows with path length. Numbers are not comparable with SLAM systems (ORB-SLAM etc.) that correct drift.
6. **There is no train/test split** because nothing is learned. Default thresholds were chosen from the README / common
   practice before the first run and were not changed after seeing results. The one dataset-level setting (parallax 10 px,
   loss gap 60 frames on 30 Hz TUM data) was fixed before running; `results/RESULTS.md` also contains a sweep over the parallax
   threshold on both sequences so the sensitivity is visible. There are only two sequences, and the same ones are used to
   report: the ranking of variants may not carry over to other data.
7. The oracle variant uses ground-truth path lengths and must not be quoted as a monocular result.
8. Results are single runs of a deterministic data stream: the +- values show algorithmic randomness only.

## 3b. Negative results and diagnostics (so nobody repeats them)

* **TUM fr1/xyz fails** for every variant, including the oracle-scale one. A diagnostic on 17 frame pairs (6 frames apart; `scripts/diag_tum_two_view.py`, not
  part of `run_all.sh`; the scale statistic comes from `scripts/diag_scale.py`) showed: the ground-truth relative pose gives a median Sampson error of ~1 px on the KLT tracks (so GT frame
  conventions and undistortion are consistent), while the estimated essential matrix has a median rotation error of ~0.7 deg and a
  median translation-direction error of ~10 deg, with some >100 deg flips, at step lengths of 3-9 cm and rotation-dominated flow
  (median 36 px). Per-step log-ratio error of the scale estimate had std 0.58 on TUM and 0.04 on KITTI.
* A keyframe rule requiring a median triangulation angle of 1 deg was tried after looking at TUM: it kept only 46 of 151 KITTI poses
  (ATE 2.7 m) and TUM stayed at ATE 0.16 m. It is left as an option, off by default. The first runs (pixel parallax only) are the
  reported ones, i.e. the final code reproduces them.
* The ORB variant loses most tracks over three keyframes; with a looser ratio test it might do better, but the threshold was not tuned.

## 4. Deviations from the 2020 / 2021 original (`legacy/`)

* **Triangulation is real** (`cv2.triangulatePoints`); the `np.random.random((100, 3))` placeholders are gone.
* **Cheirality** is checked for all four pose candidates (the 2020 `cal_RT.Calculate_R_and_T` built the four candidates but
  always returned the first one, without any in-front test).
* **Relative scale** uses the *same* tracked points in both clouds (by track id) and random pairs; the original paired
  consecutive array rows of two unrelated clouds and used the ratio of "previous / current" in a sign convention that does
  not match its own translation update.
* **Pose composition** is plain matrix composition `T_w,cur = T_w,kf * inv(T_cur,kf)`; the original updated
  `t <- t - scale * R t` / `R <- R_rel R`, which composes in the wrong order for a camera-to-world pose, and
  accepted a step only when the translation was *dominantly forward* (this discards all lateral motion, e.g. TUM `xyz`).
  That gate is removed; keyframe selection by parallax replaces it.
* **KLT**: the tracker status flags are now checked, and the "fewer than 5 good points -> return the unchecked tracks"
  fallback (which also returned a different tuple shape) is removed.
* **Calibration** keeps sub-pixel corners as floats (the old code cast them to `int`, which loses up to 0.5 px), no longer
  mutates its input during normalization, estimates extrinsics and refines intrinsics + all view poses jointly (the old code refined
  only the homographies, in a non-geometric way) and can add radial distortion. It reproduces `cv2.calibrateCamera` with the same model to
  4 decimals on the three chessboard photos (see `results/RESULTS.md`). With only three views of one board the intrinsics are weakly
  constrained; nobody should use them as a precise camera model.
* The legacy two-view code used a different epipolar convention in different functions; `two_view.py` uses `x2^T F x1 = 0`, `x2 = R x1 + t`
  throughout and `tests/` check it.
* `legacy/` is unchanged (and still requires NumPy < 1.24 because it uses `np.int`).

## 5. Data and licences

* KITTI odometry sample (151 frames + poses) comes from the author's own `Image_localization` repository; KITTI is
  CC BY-NC-SA 3.0 (cvlibs.net). Images are downloaded by `scripts/download_data.sh` and never committed.
* TUM RGB-D (`freiburg1_xyz`) is CC BY 4.0, downloaded without login.
