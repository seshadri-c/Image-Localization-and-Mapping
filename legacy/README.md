# legacy/

The 2020 thesis code, unchanged (paths only moved), kept readable for reference. The maintained code is the
`imagelocmap/` package one level up.

- `camera_localization/` : the original thesis scripts (`callibrate.py`, `cal_RT.py`, `matching.py`, `video_plot.py`) and the three chessboard photographs.
  Run from inside `camera_localization/` as described in the old README (needs an old NumPy: `np.int` was removed in NumPy 1.24).
- `external_Image_localization/src/` : the frame-to-frame visual-odometry loop from the author's separate `Image_localization` repository
  (`localization.py`, `core.py`, `camera_matrix.py`, `main.py`), copied here because the thesis pipeline depends on it. In that snapshot
  triangulation is commented out and replaced by `np.random.random((100, 3))` placeholders, so its scale step is not meaningful. The new
  `imagelocmap.odometry` implements the missing parts.
- `localization_sample.png` : figure of the stored sample poses used in the old README (not a pipeline run).
