#!/usr/bin/env bash
set -e
umask 077
cd "$(dirname "$0")"
exec 9>job.lock
if ! flock -n 9; then
    echo "The complete training job is already running" >&2
    exit 1
fi
state() {
    printf '%s\n' "$1" >state.new
    mv -f state.new state
}
trap 'code=$?; if ((code)); then state failed; fi; printf "%s\n" "$code" >training.exit.new; mv -f training.exit.new training.exit' EXIT
state waiting_for_verified_archive
source /mnt/harddisk/yolo26n-training/activate.sh
base="$YOLO26_ROOT/datasets/tcp_labelme"
version=reviewed-20261123T151739Z
until [[ -L "$base/current" && "$(readlink -f "$base/current")" == "$base/$version" && -f "$base/$version/transfer.json" ]]; do
    sleep 15
done
state preparing
python -u prepare.py
state training_and_exporting
python -u full_train.py
state complete
