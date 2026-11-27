#!/usr/bin/env bash
set -Eeuo pipefail
root=/mnt/harddisk/yolo26n-training
source "$root/activate.sh"
python make-pilot.py pilot-manifest.json
yolo detect train model="$root/weights/yolo26n.pt" data="$root/datasets/tcp_labelme/pilot-reviewed-20261123T151739Z/data.yaml" epochs=20 imgsz=640 batch=4 workers=4 device=0 amp=False deterministic=False project="$root/runs" name=tcp_pilot_reviewed-20261123T151739Z
