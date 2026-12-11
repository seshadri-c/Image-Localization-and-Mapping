"""Compare our Zhang calibration with cv2.calibrateCamera on the three chessboard photos and on synthetic views."""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from imagelocmap.calibration import calibrate_images, opencv_reference  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--images", default="legacy/camera_localization/DATA/CALLIBRATION/*.jpeg")
ap.add_argument("--out", default="results/calibration.json")
a = ap.parse_args()
paths = sorted(glob.glob(a.images))
out = dict(images=[os.path.basename(p) for p in paths], models={})
for n_dist in (0, 2):
    res, used, sets = calibrate_images(paths, n_dist=n_dist)
    rms_cv, K_cv, d_cv = opencv_reference(sets, res.image_size, n_dist=n_dist)
    out["models"][f"radial_k{n_dist}"] = dict(
        views_used=len(used), image_size=list(res.image_size),
        ours=dict(K=res.K.tolist(), dist=res.dist.tolist(), rms_px=res.rms, per_view_rms=res.per_view_rms,
                  closed_form_K=res.K_closed_form.tolist()),
        opencv=dict(K=K_cv.tolist(), dist=d_cv.tolist(), rms_px=rms_cv))
    print(f"k{n_dist}: ours rms {res.rms:.4f} px | cv2 {rms_cv:.4f} px | fx {res.K[0,0]:.1f} vs {K_cv[0,0]:.1f}")
os.makedirs(os.path.dirname(a.out), exist_ok=True)
json.dump(out, open(a.out, "w"), indent=1)
