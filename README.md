# Image Localization and Mapping

Code for the M.Sc. thesis work on **monocular image localization and 3-D mapping**: estimating where a single moving
camera is, and the structure of the scene it sees, from an image sequence.

**Thesis (PDF):** [Image Localization and Mapping, M.Sc. thesis](https://drive.google.com/file/d/1lrzySyqsMnzKxO1TNkdZmlf3Ur-iwSLf/view?usp=sharing)

**Technical report (PDF):** [docs/REPORT.pdf](docs/REPORT.pdf) (source: `docs/report/report.tex`)

This is a **classical, non-learned pipeline** (SIFT/ORB features, KLT tracking, RANSAC essential matrix, triangulation,
Zhang calibration). There are no trained weights and therefore no checkpoints (see `checkpoints/README.md`).

## What is here

`imagelocmap/` (installable package, `pip install -e .`, CLI `python -m imagelocmap`):

| module | content |
|---|---|
| `calibration.py` | Zhang calibration: DLT homographies, closed-form K, joint non-linear refinement of K, view poses (+ optional radial distortion) |
| `two_view.py` | normalized 8-point F/E, essential matrix from F, pose decomposition, **cheirality selection**, RANSAC pose (`estimate_pose`) |
| `tracking.py` | SIFT / Shi-Tomasi / ORB detection, pyramidal KLT (21x21, 3 levels) with 1 px backward check, ORB Hamming matching |
| `triangulation.py` | `cv2.triangulatePoints` wrapper, cheirality mask, reprojection error, triangulation angle, **relative scale from point-pair distance ratios** |
| `odometry.py` | monocular VO: keyframe selection, pose, scale chaining, loss handling |
| `evaluation.py` | Umeyama Sim(3), ATE, RPE, KITTI/TUM readers, plots |
| `benchmark.py`, `cli.py` | the evaluated variants and the command line |

`legacy/` holds the original 2020 thesis scripts untouched, plus the visual-odometry loop from the author's separate
[`Image_localization`](https://github.com/ranjanZ/Image_localization) repository (`legacy/external_Image_localization/`),
whose triangulation was commented out and replaced by random placeholder points. That missing part (real triangulation,
cheirality, relative scale, keyframes) is what `imagelocmap` now implements. (The private `Localization` repository only
contains the same thesis scripts, not the VO loop.)

## Results (measured; protocol and caveats in `docs/PROTOCOL.md`, all numbers in `results/RESULTS.md`)

Metric: ATE (translation RMSE) after **Sim(3) alignment** to ground truth, because monocular scale is unobservable; RPE over 10
frames (KITTI) / 1 s (TUM) after the same alignment. Mean +- std over seeds (the seed changes only RANSAC and pair sampling).
Alignment uses ground truth and keyframes only; do not compare with leaderboard numbers.

**KITTI odometry sequence 00, frames 0-150** (the 151-frame sample from the author's repository; ~110 m of path; 5 seeds):

| variant | poses | ATE [m] | RPE-10f trans [m] | RPE rot [deg] |
|---|---|---|---|---|
| `ours-sift-klt` (SIFT + KLT, keyframes, triangulated scale) | 117 | 0.39 +- 0.06 | 0.39 +- 0.03 | 0.65 |
| `ours-every-frame` (no keyframe selection) | 151 | 0.59 +- 0.18 | 0.43 +- 0.08 | 0.62 |
| `ours-orb` (ORB + descriptor matching) | 98 | 7.60 +- 0.29 | 4.60 +- 0.07 | 1.80 |
| `cv2-recoverpose-unit` (baseline: `recoverPose`, unit step) | 151 | 5.03 | 2.32 | 0.62 |
| `cv2-recoverpose-oracle-scale` (uses GT step lengths; reference only) | 151 | 0.25 | 0.19 | 0.62 |

Reading: with the triangulated relative scale the pipeline follows the 110 m path to ~0.4 m after Sim(3) alignment, an order
of magnitude better than the unit-step `recoverPose` baseline and within ~0.15 m of the GT-scale oracle; keyframe selection helps
(0.39 vs 0.59 m). The ORB variant is worse than the baseline: ORB descriptor matching keeps few tracks alive across three
keyframes, so the triangulated scale ratio was available for only ~24 of 97 steps (73 fallbacks to the previous step length) and rotations are also worse. Trajectory
plot: `results/kitti_sample/kitti00_sample_0-150_trajectories.png`.

**TUM RGB-D `freiburg1_xyz`** (handheld, 798 frames, 8 m path in a ~1 m volume; 3 seeds). **The pipeline fails here:**

| variant | poses | ATE [m] | align scale | RPE-1s trans [m] | RPE rot [deg] |
|---|---|---|---|---|---|
| `ours-sift-klt` | 390 | 0.169 | 0.0003 | 0.26 | 4.65 |
| `ours-every-frame` | 796 | 0.158 | 0.004 | 0.24 | 4.79 |
| `ours-orb` | 394 | 0.170 | 0.004 | 0.26 | 6.11 |
| `cv2-recoverpose-unit` | 441 | 0.136 | 0.012 | 0.17 | 4.22 |
| `cv2-recoverpose-oracle-scale` (GT step lengths) | 441 | 0.151 | 0.407 | 0.20 | 4.22 |

ATE of 0.14-0.17 m is about the size of the whole trajectory (see `results/tum_fr1_xyz/freiburg1_xyz_trajectories.png`; the
`ours-sift-klt` curve has collapsed to a point because the estimated scale drifted by four orders of magnitude). Even with
ground-truth step lengths the oracle variant does not recover the path, so the cause is not only scale: the two-view pose is poorly
conditioned here (small baselines of a few cm, flow dominated by rotation; median translation-direction error ~10 deg with sign flips;
GT-consistency check in `docs/PROTOCOL.md`), and chaining per-step scale ratios from such triangulations drifts. An odometry
without local bundle adjustment or a map is the wrong tool for this sequence; this is reported as a limitation, not tuned away
(the parallax sweep in `results/RESULTS.md` shows no threshold rescues it).

Calibration on the three chessboard photographs (`legacy/camera_localization/DATA/CALLIBRATION`): reprojection RMS equals
`cv2.calibrateCamera` with the same model to 4 decimals (0.6977 px without distortion, 0.3655 px with k1, k2). Only three views of one
board: treat the intrinsics as a demonstration, not a camera model.

## Limitations

* Open-loop odometry: no mapping, no bundle adjustment, no loop closure; drift is expected.
* Two evaluation sequences only, one of them a 151-frame excerpt; the same sequences are used to report and to look at behaviour, there is no held-out split. The full KITTI evaluation path exists (`--dataset kitti`) but was **not run** (registration-gated download).
* Scale is chained from step to step and is the weakest component (see TUM above).
* A keyframe rule based on triangulation angle (1 deg) was tried and rejected: it removed 60 % of KITTI keyframes (ATE 2.7 m) and did not help TUM; it remains as an off-by-default option (`min_kf_tri_angle_deg`).

## Quickstart

Python 3.10 (tested), CPU only.

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt          # pinned: numpy 1.26.4, scipy 1.13.1, opencv-python-headless 4.10.0.84, matplotlib 3.9.2, pytest 8.3.3, evo 1.30.4
pip install -e . --no-deps               # optional: installs the `imagelocmap` command
bash scripts/download_data.sh data       # KITTI sample (author's repo) + TUM fr1/xyz (CC BY 4.0); ~0.5 GB, can be slow
python -m pytest -q tests                # 28 tests, ~5 s
bash scripts/run_all.sh                  # tests + calibration + VO on both sequences + sweeps -> results/RESULTS.md
```

Single commands:

```bash
python -m imagelocmap calibrate "legacy/camera_localization/DATA/CALLIBRATION/*.jpeg" --dist 2
python -m imagelocmap pose frame1.png frame2.png --K "[[718.856,0,607.19],[0,718.856,185.22],[0,0,1]]"
python -m imagelocmap vo --dataset kitti-sample --root data/kitti_sample --out results/kitti_sample --seeds 0 1 2
python -m imagelocmap vo --dataset tum --root data/tum/rgbd_dataset_freiburg1_xyz --out results/tum
```

Full KITTI odometry (optional): register at cvlibs.net, download the grayscale odometry set and the ground-truth poses, then
`python -m imagelocmap vo --dataset kitti --root <root> --seq 00`.

## Checkpoints

| name | size | sha256 | how to evaluate |
|---|---|---|---|
| none (classical pipeline, nothing is trained) | - | - | - |

## Data, licences, citation

* Code: see the repository licence (none was set in the 2020 repository; to be decided by the author).
* KITTI is CC BY-NC-SA 3.0 (Geiger et al., "Are we ready for autonomous driving? The KITTI vision benchmark suite", CVPR 2012); images are downloaded by the script and never committed.
* TUM RGB-D is CC BY 4.0 (Sturm et al., "A benchmark for the evaluation of RGB-D SLAM systems", IROS 2012).
* Zhang, "A flexible new technique for camera calibration", PAMI 2000; Umeyama, "Least-squares estimation of transformation parameters between two point patterns", PAMI 1991.

## Author

Seshadri Mazumder, RKMVERI (M.Sc.). More at [seshadri-c.github.io](https://seshadri-c.github.io).

## Licence

Code: MIT (see [LICENSE](LICENSE)). Datasets and pretrained models used here keep their own licences; no dataset is redistributed. Trained weights follow the terms of the data they were trained on (see the checkpoint cards).
