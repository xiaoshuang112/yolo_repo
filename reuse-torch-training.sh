#!/usr/bin/env bash
set -Eeuo pipefail

if (( $# != 2 )); then
    echo "Usage: bash reuse-torch.sh /path/to/training-on-data-disk /path/to/python-with-torch" >&2
    exit 2
fi
training_dir=$(realpath -m "$1")
torch_python=$2
if [[ "$training_dir" == /mnt/c || "$training_dir" == /mnt/c/* ]]; then
    echo "Installation on Windows C is disabled." >&2
    exit 2
fi
"$torch_python" -c 'import torch; print(torch.__version__, torch.__file__)'
mkdir -p "$training_dir"/{tools,config,cache,logs,tmp,weights,datasets,runs,smoke}
cd "$training_dir"
df -h "$training_dir"

cat > activate.sh <<'ACTIVATE'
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
ACTIVATE
source ./activate.sh
export YOLO26_ORIGINAL_CUDA
YOLO26_ORIGINAL_CUDA=$("$torch_python" -c 'import torch; print(int(torch.cuda.is_available()))')

if [[ ! -x .venv/bin/python ]]; then
    "$torch_python" -m venv --system-site-packages --without-pip .venv
fi
python="$training_dir/.venv/bin/python"
site_dir=$("$python" -c 'from sysconfig import get_paths; print(get_paths()["purelib"])')
"$torch_python" - <<'PYTHON' > "$site_dir/existing-pytorch.pth"
import pathlib
import sys
import torch

for p in dict.fromkeys([str(pathlib.Path(torch.__file__).resolve().parent.parent), *sys.path]):
    if p and pathlib.Path(p).name in {"site-packages", "dist-packages"}:
        print(p)
PYTHON
"$torch_python" - <<'PYTHON' > logs/pytorch-constraints.txt
from importlib.metadata import version, PackageNotFoundError

for package in ("torch", "torchvision", "torchaudio"):
    try:
        print(f"{package}=={version(package)}")
    except PackageNotFoundError:
        pass
PYTHON
original_torch=$("$torch_python" -c 'import torch; print(torch.__file__)')
[[ "$("$python" -c 'import torch; print(torch.__file__)')" == "$original_torch" ]]
if ! "$python" -m pip --version >/dev/null 2>&1; then
    curl -fLSs --retry 3 https://bootstrap.pypa.io/get-pip.py -o tools/get-pip.py
    "$python" tools/get-pip.py --no-warn-script-location
fi
"$python" -m pip --require-virtualenv install --no-deps 'ultralytics==8.4.216'
"$python" - <<'DEPENDENCIES'
from importlib.metadata import distribution, version
import subprocess
import sys

from packaging.requirements import Requirement
from packaging.version import Version

try:
    import cv2
    cv_version = Version(cv2.__version__)
    headless_version = Version(version("opencv-python-headless"))
    reuse_headless = headless_version.release[:3] == cv_version.release[:3]
except (ImportError, ValueError):
    reuse_headless = False

requirements = []
for text in distribution("ultralytics").requires or ():
    requirement = Requirement(text)
    if requirement.marker and not requirement.marker.evaluate({"extra": ""}):
        continue
    if (
        requirement.name == "opencv-python" and reuse_headless
        and cv_version in requirement.specifier and headless_version in requirement.specifier
    ):
        print(f"Reusing OpenCV headless {headless_version}", flush=True)
        continue
    requirements.append(text)
subprocess.run([
    sys.executable, "-m", "pip", "--require-virtualenv", "install", "-c",
    "logs/pytorch-constraints.txt", *requirements,
], check=True)
DEPENDENCIES
[[ "$("$python" -c 'import torch; print(torch.__file__)')" == "$original_torch" ]]
if [[ ! -s weights/yolo26n.pt ]]; then
    curl -fLSs --retry 3 --connect-timeout 20 --max-time 900 \
        https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26n.pt \
        -o weights/yolo26n.pt.part
    mv weights/yolo26n.pt.part weights/yolo26n.pt
fi

"$python" - <<'PYTHON'
from pathlib import Path
import json
import os
import sys

import cv2
import numpy as np
import torch
import ultralytics
from ultralytics import YOLO, settings

root = Path(os.environ["YOLO26_ROOT"])
gpu = torch.cuda.is_available()
if os.environ["YOLO26_ORIGINAL_CUDA"] == "1" and not gpu:
    raise RuntimeError("CUDA works in the available PyTorch environment but not in the training environment")
device = 0 if gpu else "cpu"
if gpu:
    a = torch.ones((32, 32), device="cuda")
    assert (a @ a)[0, 0].item() == 32
settings.update({
    "datasets_dir": str(root / "datasets"),
    "weights_dir": str(root / "weights"),
    "runs_dir": str(root / "runs"),
    "sync": False,
})

data = root / "smoke" / "synthetic"
for split, count in (("train", 4), ("val", 2)):
    image_dir = data / "images" / split
    label_dir = data / "labels" / split
    image_dir.mkdir(parents=True, exist_ok=True)
    label_dir.mkdir(parents=True, exist_ok=True)
    for index in range(count):
        image = np.full((192, 192, 3), 30, np.uint8)
        x, y, size = 30 + index * 9, 45 + index * 5, 69
        cv2.rectangle(image, (x, y), (x + size - 1, y + size - 1), (210, 210, 210), -1)
        assert cv2.imwrite(str(image_dir / f"{index}.png"), image)
        (label_dir / f"{index}.txt").write_text(
            f"0 {(x + size / 2) / 192} {(y + size / 2) / 192} {size / 192} {size / 192}\n"
        )
spec = data / "data.yaml"
spec.write_text(f"path: {data}\ntrain: images/train\nval: images/val\nnames:\n  0: smoke_target\n")
model = YOLO(str(root / "weights" / "yolo26n.pt"))
model.train(
    data=str(spec), epochs=1, imgsz=192, batch=2, workers=0, device=device,
    project=str(root / "smoke" / "runs"), name="training", exist_ok=True,
    mosaic=0.0, amp=False, plots=False, save=True,
)
checkpoint = root / "smoke" / "runs" / "training" / "weights" / "last.pt"
assert checkpoint.stat().st_size > 0
status = {
    "python": sys.version.split()[0],
    "torch": torch.__version__,
    "torch_origin": torch.__file__,
    "ultralytics": ultralytics.__version__,
    "cuda": torch.version.cuda,
    "device": torch.cuda.get_device_name(0) if gpu else "CPU",
    "smoke_checkpoint": str(checkpoint),
}
(root / "logs" / "verification.json").write_text(json.dumps(status, indent=2) + "\n")
print(json.dumps(status, indent=2))
PYTHON
"$python" -m pip freeze > logs/requirements.lock.txt
