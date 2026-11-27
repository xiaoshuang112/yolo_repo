#!/usr/bin/env bash
_yolo26_dir=$(cd -- "$(dirname -- "$BASH_SOURCE")" && pwd -P)
export YOLO26_ROOT="$_yolo26_dir"
export UV_CACHE_DIR="$_yolo26_dir/cache/uv"
export UV_PYTHON_INSTALL_DIR="$_yolo26_dir/tools/python"
export UV_LINK_MODE=copy
export XDG_CACHE_HOME="$_yolo26_dir/cache"
export XDG_CONFIG_HOME="$_yolo26_dir/config"
export YOLO_CONFIG_DIR="$_yolo26_dir/config/ultralytics"
export TORCH_HOME="$_yolo26_dir/cache/torch"
export TORCHINDUCTOR_CACHE_DIR="$_yolo26_dir/cache/torchinductor"
export CUDA_CACHE_PATH="$_yolo26_dir/cache/cuda"
export TRITON_CACHE_DIR="$_yolo26_dir/cache/triton"
export PIP_CACHE_DIR="$_yolo26_dir/cache/pip"
export MPLCONFIGDIR="$_yolo26_dir/cache/matplotlib"
export TMPDIR="$_yolo26_dir/tmp"
export PYTHONPYCACHEPREFIX="$_yolo26_dir/cache/pycache"
export WANDB_MODE=disabled
export YOLO_AUTOINSTALL=false
if [[ -f "$_yolo26_dir/.venv/bin/activate" ]]; then
    source "$_yolo26_dir/.venv/bin/activate"
fi
unset _yolo26_dir
