"""Diagnostic: per-step scale-ratio error of the VO against ground truth. Usage: diag_scale.py tum|kitti ROOT NFRAMES (run from the repo root)."""
import sys, numpy as np
sys.path.insert(0,'.')
from imagelocmap.datasets import load_tum, load_kitti_sample
from imagelocmap.benchmark import make_config
from imagelocmap.odometry import run_vo
kind, root, stop = sys.argv[1], sys.argv[2], int(sys.argv[3])
seq = load_tum(root) if kind=='tum' else load_kitti_sample(root)
cfg = make_config("ours-sift-klt", kind, **dict(a.split('=') if False else (a.split('=')[0], float(a.split('=')[1])) for a in sys.argv[4:]))
res = run_vo(seq.frames(0, stop), seq.K, cfg)
steps = res.info["_steps"]
# GT step lengths between the same keyframe pairs
g = [np.linalg.norm(seq.gt[b][:3,3]-seq.gt[a][:3,3]) if seq.gt[a] is not None and seq.gt[b] is not None else np.nan for a,b,_ in steps]
Ls = np.array([L for _,_,L in steps]); g = np.array(g)
ratio_est = Ls[1:]/Ls[:-1]; ratio_gt = g[1:]/g[:-1]
ok = np.isfinite(ratio_gt)&(ratio_gt>0)
print("steps",len(steps),"mean log(est/gt ratio)", np.nanmean(np.log(ratio_est[ok]/ratio_gt[ok])), "std", np.nanstd(np.log(ratio_est[ok]/ratio_gt[ok])))
print("cumulative est L last/first", Ls[-1]/Ls[0], "gt step last/first", g[-1]/g[0])
print("median parallax-based baseline gt step", np.nanmedian(g), "fallbacks", res.info["n_scale_fallback"], "kfs", res.info["n_keyframes"])
