#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
state() {
    printf '%s\n' "$1" >state.new
    mv -f state.new state
}
trap 'code=$?; if ((code)); then state failed; fi; printf "%s\n" "$code" >training.exit.new; mv -f training.exit.new training.exit' EXIT
set +u
source /mnt/harddisk/yolo26n-training/activate.sh
set -u
state verifying_training_data
python -u prepare_round.py
state training_and_exporting
python -u full_train.py
state complete
