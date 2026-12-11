#!/usr/bin/env bash
# Fetch evaluation data into ./data (never committed; see .gitignore).
#   KITTI sample (151 frames of odometry seq. 00 + GT poses): the author's own sample, from the Image_localization repo.
#   TUM RGB-D fr1/xyz: public, no login (CC BY 4.0).
#   Full KITTI odometry: registration-gated, so only instructions are printed (CC BY-NC-SA 3.0, non-commercial).
set -euo pipefail
DATA="${1:-data}"
mkdir -p "$DATA/kitti_sample/images" "$DATA/tum"

RAW=https://raw.githubusercontent.com/ranjanZ/Image_localization/master/data/KITTI_sample
curl -sfL -o "$DATA/kitti_sample/poses.txt" "$RAW/poses.txt"
for i in $(seq -f %06g 0 150); do
  [ -s "$DATA/kitti_sample/images/$i.png" ] || curl -sfL -o "$DATA/kitti_sample/images/$i.png" "$RAW/images/$i.png"
done

cd "$DATA/tum"
# (freiburg2/rgbd_dataset_freiburg2_desk, 0.9 GB, also works with the loader but was not evaluated)
for s in freiburg1/rgbd_dataset_freiburg1_xyz; do
  name=$(basename "$s")
  if [ ! -d "$name" ]; then
    curl -sfLO "https://cvg.cit.tum.de/rgbd/dataset/$s.tgz"
    tar xzf "$name.tgz" && rm "$name.tgz"
  fi
done

cat <<'MSG'
Full KITTI odometry (optional, gated): register at https://www.cvlibs.net/datasets/kitti/user_login.php, download
"odometry data set (grayscale, 22 GB)" and "odometry ground truth poses", unpack so that
  <root>/sequences/00/{image_0,calib.txt}  and  <root>/poses/00.txt  exist, then:
  python -m imagelocmap vo --dataset kitti --root <root> --seq 00 --out results/kitti00
MSG
