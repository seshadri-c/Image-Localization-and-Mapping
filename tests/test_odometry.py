import os

import numpy as np
import pytest

from imagelocmap.datasets import load_kitti_sample
from imagelocmap.evaluation import evaluate
from imagelocmap.odometry import VOConfig, run_vo

from conftest import DATA

ROOT = os.path.join(DATA, "kitti_sample")


@pytest.mark.skipif(not os.path.exists(os.path.join(ROOT, "poses.txt")) or
                    len(os.listdir(os.path.join(ROOT, "images"))) < 40, reason="KITTI sample not downloaded")
def test_vo_runs_on_kitti_sample_prefix():
    seq = load_kitti_sample(ROOT)
    res = run_vo(seq.frames(0, 40), seq.K, VOConfig())
    assert len(res.T_wc) >= 10 and res.info["n_lost"] <= 2
    ids = res.frame_ids
    est = res.T_wc
    gt = [seq.gt[i] for i in ids]
    m, _ = evaluate(est, gt, [float(i) for i in ids], {"5": 5.0})
    # sanity bound only (40 frames, ~40 m): after Sim(3) alignment the trajectory must follow the GT to a few metres
    assert m["ate"]["rmse"] < 3.0
    # the car drives forward: estimated optical-axis translation is mostly +z
    assert est[-1][2, 3] > 0.5 * np.linalg.norm(est[-1][:3, 3])
