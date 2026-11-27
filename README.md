# TCP YOLO26n 训练

这里保存训练机上用于 TCP 图像目标检测的脚本，包括数据准备、训练、独立验证和 ONNX 导出。训练脚本按轮次保留，便于复查每次使用的数据和参数。

## 环境

训练脚本使用 Linux 或 WSL 下的 Bash 和 Python 3.11。已运行的 GPU 环境使用 PyTorch 2.6.0（CUDA 12.4）、TorchVision 0.21.0 和 Ultralytics 8.4.216。运行脚本按训练机的目录结构读取 `/mnt/harddisk/yolo26n-training` 下的环境和数据。

在已有 PyTorch 的机器上，可以用 `reuse-torch-training.sh` 建立训练环境并跑一轮合成图像测试。第二个参数指向已有环境的 Python 可执行文件。

```bash
bash reuse-torch-training.sh /mnt/harddisk/yolo26n-training /path/to/pytorch/bin/python
source /mnt/harddisk/yolo26n-training/activate.sh
python -m pip install -r requirements-export.txt
```

## 训练轮次

| 目录 | 用途 |
| --- | --- |
| [tcp-pilot-reviewed-20261123T151739Z](tools/tcp-pilot-reviewed-20261123T151739Z/) | 小样本试训 |
| [tcp-full-reviewed-20261123T151739Z](tools/tcp-full-reviewed-20261123T151739Z/) | 已复核标注的 ROI 裁剪、按采集组划分和训练 |
| [tcp-full-100-reviewed-20261123T151739Z](tools/tcp-full-100-reviewed-20261123T151739Z/) | 首批已复核数据的 100 轮训练 |
| [tcp-full-100-reviewed-merged-20261124T0127](tools/tcp-full-100-reviewed-merged-20261124T0127/) | 合并数据及 100 轮训练 |
| [tcp-sync-20261125T2318](tools/tcp-sync-20261125T2318/) | 增量合并、100 轮训练、新旧模型同集验证及 ONNX 导出 |

### 最新一轮

在训练机上执行对应脚本即可启动该轮。脚本需要上一轮已转换的 YOLO 数据集及其 `split.json`、本轮脚本旁的 `training-delta/`、初始权重 `weights/yolo26n.pt` 和上轮 `best.pt`。增量目录包含清单、ROI 图与对应 YOLO 标注。数据和权重由训练环境提供。

```bash
bash tools/tcp-sync-20261125T2318/run.sh
```

准备步骤会核对增量文件哈希，检查重复原图，并按采集组划分数据。已有数据保留其原来的训练或验证划分。脚本会拒绝覆盖已有的同名数据集和训练目录。

输出位于 `runs/tcp_full_100_sync-20261125T2318/`，包括 `weights/best.pt`、`weights/best.onnx` 和 `training-summary.json`。ONNX 导出使用 FP32、opset 17、固定输入 `[1, 3, 640, 640]` 和输出 `[1, 300, 6]`。类别顺序为 `tcp1_nozzle`、`tcp2_jaw_face`、`tcp3_jaw_face`。
