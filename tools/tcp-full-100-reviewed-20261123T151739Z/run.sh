#!/usr/bin/env bash
set -eo pipefail
umask 077
cd "$(dirname "$0")"
set_state() { printf '%s\n' "$1" > state.new; mv -f state.new state; }
trap 'code=$?; if ((code)); then set_state failed; fi; printf "%s\n" "$code" >training.exit.new; mv -f training.exit.new training.exit' EXIT
source /mnt/harddisk/yolo26n-training/activate.sh
legacy="$YOLO26_ROOT/tools/tcp-full-reviewed-20261123T151739Z"
set_state waiting_for_previous_job
exec 7>"$legacy/job.lock"
flock -x 7
export PYTHONPATH="$legacy${PYTHONPATH:+:$PYTHONPATH}"
python - <<'PY'
from ultralytics.utils.torch_utils import EarlyStopping
assert EarlyStopping(patience=0).patience == float("inf"), "early stopping was not disabled"
PY
set_state training_and_exporting
python -u full_train.py
set_state complete
