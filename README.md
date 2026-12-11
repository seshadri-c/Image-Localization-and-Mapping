# Image Localization and Mapping

Code for the M.Sc. thesis work on **monocular image localization and 3-D mapping**: estimating where a single moving camera is, and the structure of the scene it sees, from an image sequence.

**Thesis (PDF):** [Image Localization and Mapping, M.Sc. thesis](https://drive.google.com/file/d/1lrzySyqsMnzKxO1TNkdZmlf3Ur-iwSLf/view?usp=sharing)

## What is in this repository

The `camera_localization/` folder holds the Python code written for the thesis: a from-scratch camera-calibration routine, two-view relative pose estimation, and KLT keypoint tracking with a live camera-motion plot. The frame-to-frame visual-odometry pipeline that the thesis builds on is hosted separately by a collaborator at [ranjanZ/Image_localization](https://github.com/ranjanZ/Image_localization) and is described further down.

| File (in `camera_localization/SOURCE/`) | Main function | Purpose |
|---|---|---|
| `callibrate.py` | `calculate_K()` | Camera intrinsics from chessboard photos (Zhang-style calibration: corner detection, point normalisation, per-view homographies, non-linear refinement) |
| `cal_RT.py` | `returnRT(img1, img2)` | Relative rotation and translation between two views that share some scene (fundamental matrix, essential matrix, pose decomposition) |
| `matching.py` | `find_keypoints(old_frame, new_frame)`, `draw_matches(...)` | KLT-tracked keypoint correspondences between successive frames, and a visualisation of the tracks |
| `video_plot.py` | `capture_video_and_plot()` | Captures live video, tracks keypoints and plots optical flow with the estimated camera movement |

Three chessboard photographs are included in `camera_localization/DATA/CALLIBRATION/`. The other sample photographs and the recorded tracking video used during development are not published here.

## Visual-odometry sample sequence and camera path

![A frame from the sample sequence and the camera path stored with it](docs/localization_sample.png)

*Left: frame 40 of the 151-frame sample sequence in `Image_localization/data/KITTI_sample/images` (from the KITTI odometry benchmark, [cvlibs.net/datasets/kitti](https://www.cvlibs.net/datasets/kitti/)). Right: the x-z camera positions in the two pose files shipped with the sample, `poses.txt` and `py-MVO_Poses.txt` (the latter named after the py-MVO monocular visual-odometry format used for the parameter file). The figure only plots those two stored files; it is not a new run of the pipeline.*

## Method

The pipeline in the external `Image_localization` repository (`src/`: `localization.py`, `core.py`) (`localization.py`, `core.py`) is a frame-to-frame monocular visual odometry loop:

1. **Features.** SIFT keypoints are detected on the first frame (`getNewFeatures`) and re-detected when fewer than 500 tracked points remain.
2. **Tracking.** Points are followed between consecutive frames with the pyramidal Kanade-Lucas-Tomasi tracker (21x21 window, 3 pyramid levels). A backward-tracking check keeps only points that return to within 1 pixel of where they started.
3. **Relative pose.** The essential matrix is estimated with RANSAC (`cv2.findEssentialMat`, probability 0.999, threshold 1.0) using the camera matrix `K` from `camera_matrix.py`, and rotation and translation are recovered with `cv2.recoverPose`.
4. **Trajectory.** Frames with dominant forward motion update the global pose: rotations are concatenated and the translation is advanced by `Scale * R t`, where `getRelativeScale` takes the median ratio of point-pair distances between two consecutive 3-D point clouds.

In this snapshot the triangulation call that should produce those 3-D point clouds is commented out and replaced by placeholder random points, so the metric scale step is not complete; the code is best read as the structure of the pipeline rather than a finished SLAM system. `src/main.py` loops over the sample images and prints the rotation angles per frame.

No quantitative results (trajectory error, runtime) are included in the repositories, so none are reported here; see the thesis for the evaluated results.

## Repository structure

```
Image-Localization-and-Mapping/
    camera_localization/
        SOURCE/             callibrate.py, cal_RT.py, matching.py, video_plot.py
        DATA/
            CALLIBRATION/   chessboard images used by calculate_K()
            temp/           scratch folder used by matching.py (previous keypoints)
    docs/                   figure used in this README
```

## How to run

Inferred from the code (there is no requirements file). Python 3 with `numpy`, `scipy`, `matplotlib`, `scikit-image` and OpenCV. The scripts read their data relative to the current directory (`DATA/...`) and import each other from `SOURCE/`, so run them from inside `camera_localization/`:

```bash
cd camera_localization
python -c "import sys; sys.path.append('SOURCE'); from callibrate import calculate_K; print(calculate_K())"
```

`returnRT(img1, img2)` and the live-video script need your own images or a camera; the sample photographs are not included.

To try the visual-odometry sample sequence from the thesis work, use the external repository:

```bash
git clone https://github.com/ranjanZ/Image_localization.git
cd Image_localization/src
python main.py        # reads ../data/KITTI_sample/images and prints per-frame rotation angles
```

Needs `numpy`, `matplotlib` and `opencv-contrib-python` (SIFT is created through `cv2.xfeatures2d`).

## Author

Seshadri Mazumder, RKMVERI (M.Sc.). More at [seshadri-c.github.io](https://seshadri-c.github.io).
