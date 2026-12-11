"""Diagnostic: GT-consistency and pose accuracy of two-view estimates on TUM fr1/xyz frame pairs 6 apart (run from the repo root)."""
import sys, numpy as np, cv2
sys.path.insert(0,'.')
from imagelocmap.datasets import load_tum
from imagelocmap.tracking import detect_features, klt_track
from imagelocmap.two_view import essential_from_pose, sampson_distance, estimate_pose
from imagelocmap.geometry import invert_pose, direction_error_deg, rotation_error_deg
seq = load_tum("data/tum/rgbd_dataset_freiburg1_xyz"); K = seq.K; Ki = np.linalg.inv(K)
rows=[]
for i in range(50, 700, 40):
    j = i+6
    if seq.gt[i] is None or seq.gt[j] is None: continue
    g1, g2 = seq.load(i), seq.load(j)
    p1 = detect_features(g1,"sift",1000); keep,p2 = klt_track(g1,g2,p1); p1=p1[keep]
    rel = invert_pose(seq.gt[i]) @ seq.gt[j]       # pose of j in i  => x_i = R x_j + t ; two-view uses x_j = R' x_i + t'
    Tji = invert_pose(rel); R,t = Tji[:3,:3], Tji[:3,3]
    E = essential_from_pose(R, t/np.linalg.norm(t)); F = Ki.T @ E @ Ki
    sg = np.sqrt(np.median(sampson_distance(F,p1,p2)))
    res = estimate_pose(p1.astype(float), p2.astype(float), K)
    Fe = Ki.T @ essential_from_pose(res.R,res.t) @ Ki
    se = np.sqrt(np.median(sampson_distance(Fe,p1,p2)))
    rows.append((i, len(p1), sg, se, rotation_error_deg(res.R,R), direction_error_deg(res.t, t/np.linalg.norm(t)), np.linalg.norm(t), np.median(np.linalg.norm(p2-p1,axis=1))))
r=np.array(rows); print("i n gtSampson estSampson rotErr dirErr |t| medflow"); print(np.round(r,3)); print("median", np.median(r,axis=0).round(3))
