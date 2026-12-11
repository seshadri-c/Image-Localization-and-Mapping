# Image Localization and Mapping

Code pointers for the M.Sc. thesis work on **monocular image localization and 3-D mapping**: estimating where a single moving camera is, and the structure of the scene it sees, from an image sequence.

**Thesis (PDF):** [Image Localization and Mapping, M.Sc. thesis](https://drive.google.com/file/d/1lrzySyqsMnzKxO1TNkdZmlf3Ur-iwSLf/view?usp=sharing)

This repository is an umbrella: it does not hold source files itself. Its three top-level folders are git submodule entries that point at separate repositories (pinned to the commits shown), which is why they appear as empty, non-clickable folders on GitHub.

| Folder | Points to | Pinned commit | Notes |
|--------|-----------|---------------|-------|
| `Image_localization` | [ranjanZ/Image_localization](https://github.com/ranjanZ/Image_localization) | `b6f0113` | Public. Visual-odometry pipeline and a 151-frame sample sequence |
| `3DV` | `ranjanZ/3DV` | `94c1f9c` | Not a public repository |
| `Localization` | `seshadri-c/Localization` | `f3d4dbb` | Not a public repository |

The rest of this page describes only what can be seen in the public `Image_localization` repository.

## Sample sequence and camera path

![A frame from the sample sequence and the camera path stored with it](docs/localization_sample.png)

*Left: frame 40 of the 151-frame sample sequence in `Image_localization/data/KITTI_sample/images` (from the KITTI odometry benchmark, [cvlibs.net/datasets/kitti](https://www.cvlibs.net/datasets/kitti/)). Right: the x-z camera positions in the two pose files shipped with the sample, `poses.txt` and `py-MVO_Poses.txt` (the latter named after the py-MVO monocular visual-odometry format used for the parameter file). The figure only plots those two stored files; it is not a new run of the pipeline.*

## Method

The pipeline in `Image_localization/src` (`localization.py`, `core.py`) is a frame-to-frame monocular visual odometry loop:

1. **Features.** SIFT keypoints are detected on the first frame (`getNewFeatures`) and re-detected when fewer than 500 tracked points remain.
2. **Tracking.** Points are followed between consecutive frames with the pyramidal Kanade-Lucas-Tomasi tracker (21x21 window, 3 pyramid levels). A backward-tracking check keeps only points that return to within 1 pixel of where they started.
3. **Relative pose.** The essential matrix is estimated with RANSAC (`cv2.findEssentialMat`, probability 0.999, threshold 1.0) using the camera matrix `K` from `camera_matrix.py`, and rotation and translation are recovered with `cv2.recoverPose`.
4. **Trajectory.** Frames with dominant forward motion update the global pose: rotations are concatenated and the translation is advanced by `Scale * R t`, where `getRelativeScale` takes the median ratio of point-pair distances between two consecutive 3-D point clouds.

In this snapshot the triangulation call that should produce those 3-D point clouds is commented out and replaced by placeholder random points, so the metric scale step is not complete; the code is best read as the structure of the pipeline rather than a finished SLAM system. `src/main.py` loops over the sample images and prints the rotation angles per frame.

No quantitative results (trajectory error, runtime) are included in the repositories, so none are reported here; see the thesis for the evaluated results.

## Repository structure

```
Image-Localization-and-Mapping/
    3DV/                  submodule entry (ranjanZ/3DV)
    Image_localization/   submodule entry (ranjanZ/Image_localization)
        src/              main.py, localization.py, core.py, camera_matrix.py
        data/KITTI_sample/  images/, intrinsics.txt, CameraParams.txt, poses.txt, py-MVO_Poses.txt
    Localization/         submodule entry (seshadri-c/Localization)
    docs/                 figure used in this README
```

## How to run

Inferred from the code in `Image_localization` (there is no requirements file). You need Python 3 with `numpy`, `matplotlib` and an OpenCV build that includes the contrib modules (`opencv-contrib-python`, because SIFT is created through `cv2.xfeatures2d`).

```bash
git clone https://github.com/ranjanZ/Image_localization.git
cd Image_localization/src
python main.py        # reads ../data/KITTI_sample/images and prints per-frame rotation angles
```

## Author

Seshadri Mazumder, RKMVERI (M.Sc.). More at [seshadri-c.github.io](https://seshadri-c.github.io).
