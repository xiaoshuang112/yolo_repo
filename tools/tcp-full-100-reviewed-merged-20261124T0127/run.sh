#!/usr/bin/env bash
set -eo pipefail
umask 077
cd "$(dirname "$0")"
state() { printf '%s\n' "$1" >state.new; mv -f state.new state; }
trap 'code=$?; if ((code)); then state failed; fi; printf "%s\n" "$code" >training.exit.new; mv -f training.exit.new training.exit' EXIT
source /mnt/harddisk/yolo26n-training/activate.sh
legacy="$YOLO26_ROOT/tools/tcp-full-reviewed-20261123T151739Z"
export PYTHONPATH="$legacy${PYTHONPATH:+:$PYTHONPATH}"
state merging_and_verifying
python -u prepare_merged.py
state training_and_exporting
python -u full_train.py
state complete
