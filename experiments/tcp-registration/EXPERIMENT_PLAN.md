# 机械臂三类 TCP 视觉标定：单模板深度配准 vs 统一单框检测 实验方案

本目录提供针对光模块产线三种机械臂末端工具（`tcp1` 圆孔吸嘴、`tcp2` 竖向夹层双薄刀刃、`tcp3` 横向双金属块）的完整对照实验方案与可执行代码，支持在 Windows 本地数据目录（`D:\work\光模块\calibration\tcp_roi400_labelme`，含中文路径安全读写）及 Linux GPU 训练机（`/mnt/harddisk/yolo26n-training`）直接运行。

---

## 1. 实验目标与核心科学假设

围绕当前标定系统的精度（目标 `< 0.5 px`，理想 `< 0.2 px` @ `4024 × 3036` 原图）、免重标泛化能力与 C++ 部署复杂度，设计两条主干技术路线进行定量对比：

| 路线 | 方案名称 | 核心配置 | 训练成本 | 标注成本 | 预期原图精度 |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Track A-1** | 纯神经网络零样本配准 | 单张模板 + 共面掩膜 `Mask` + 预训练 `LoFTR` / `XFeat*` + 3-DoF 刚体 RANSAC | **0 训练** | **每类仅 1 张模板图** | `±0.5 ~ 1.5 px` |
| **Track A-2** | **粗配准 + 原图法向梯度边缘 ICP（重点验证）** | Track A-1 初值 + `4024×3036` 原图极性感知 2D 法向边缘精修（`PolarityEdgeICPRefiner`） | **0 训练** | **每类仅 1 张模板图** | **`±0.05 ~ 0.25 px`** |
| **Track B-1** | 统一单框 `YOLO26n` 检测 | 3 类统一单框（`tcp1` 复用、`tcp3` 自动并集、`tcp2` 双刀刃线段转单框），输入 `640` / `960` | 100 Epochs | TCP1/3 零重标；TCP2 重标刀刃线 | `±2.0 ~ 4.5 px` |
| **Track B-2** | 单框 `YOLO26n` + 原图边缘精修 | `YOLO26n` 提供粗位置，局部套用 Track A-2 的共面模板边缘 ICP | 100 Epochs | 同 Track B-1 | **`±0.05 ~ 0.25 px`** |

### 待验证的三个关键物理假设（内置合成基准自动验证）
1. **H1（亚像素极值与抗过曝性）**：在 `TCP3` 下金属块发生 `255` 镜面饱和过曝时，基于极性梯度投影与 Huber 鲁棒权重的 `Edge-ICP` 能否无视表面饱和、将粗配准误差收敛至 `< 0.2 px`？
2. **H2（非远心镜头 3D 景深视差消除）**：当后方螺丝安装座与前端刀刃存在视差相对位移（如 `20+ px`）时，添加共面掩膜 `coplanar_mask` 相比整图无掩膜配准能消除多少像素的系统偏差？
3. **H3（气动夹爪变行程适应性）**：若 `TCP2` / `TCP3` 两爪开合间距发生变化，启用 `--split-jaws`（左右/上下分爪独立刚体配准再取中点）能否在变行程下保持 `< 0.3 px` 精度？

---

## 2. 目录代码结构

| 文件 | 功能说明 |
| :--- | :--- |
| [`io_utils.py`](io_utils.py) | 兼容 Windows 中文路径（`imdecode`/`imencode`）的图像与 LabelMe JSON 读写、`search_roi` 提取与多格式真值解析 |
| [`template_spec.py`](template_spec.py) | 单模板加载器（支持 `coplanar_mask` 共面掩膜与 `coplanar_mask_a/b` 分爪掩膜）及模板自动初始化导出 |
| [`matchers.py`](matchers.py) | 可插拔零样本特征匹配后端：`loftr`（Kornia 预训练）、`xfeat_star`（CVPR 2024 轻量半稠密）、`edge_template`（零外部依赖多角度梯度相关）、`akaze` / `sift` |
| [`geometry_refine.py`](geometry_refine.py) | **核心几何引擎**：加权 Kabsch 3-DoF 刚体 / 4-DoF 相似 RANSAC + Huber IRLS、分爪刚体配准、Masked ECC、以及 **原图极性感知 2D 法向边缘 ICP（`PolarityEdgeICPRefiner`）** |
| [`evaluate_registration.py`](evaluate_registration.py) | 一键实验命令行：支持 `init-templates`（生成模板）、`benchmark-synthetic`（亚像素/视差/变距定量实验）、`eval-dataset`（全量 400 张数据集评测与可视化） |
| [`prepare_single_box.py`](prepare_single_box.py) | Track B 配套转换脚本：将 `tcp1`（原框）、`tcp2`（两条 `tcp2_blade` 刀刃线）、`tcp3`（自动合并双框）统一转换为 3 分类单框 YOLO 数据集 |
| [`cpp/tcp_edge_icp_registrar.hpp`](cpp/tcp_edge_icp_registrar.hpp) | **C++17 + OpenCV 单头文件工程实现**：零第三方依赖（无需模型权重），包含多角度梯度粗搜、极性感知 2D 法向边缘 ICP 与三维阶差视差补偿 |
| [`cpp/verify_cpp_tcp2.cpp`](cpp/verify_cpp_tcp2.cpp) | C++17 独立验证与接入示例（含 `CMakeLists.txt`，纯 CPU 实测约 `66 ms/帧`） |
| [`results/REAL_DATA_REPORT.md`](results/REAL_DATA_REPORT.md) | 三类 TCP 合成基准 + 6 组真实 TCP2 多工位 Python/C++ 定量测试报告与原始 CSV/JSON 数据 |

---

## 3. 实验执行步骤（Windows 本地 / Linux 训练机通用）

### 3.0 环境准备（复用现有 PyTorch 环境，无需重装 CUDA）

如果跑免下载的梯度模板 + 原图边缘 ICP（`--matcher edge_template`），仅需 `numpy` + `opencv-python` + `pyyaml`；若跑深度特征匹配 `LoFTR`，在现有 PyTorch 环境中安装 `kornia` 即可：

```bash
pip install -r experiments/tcp-registration/requirements-registration.txt
```

---

### 实验一：受控亚像素精度、3D 视差与过曝鲁棒性基准测试（立即可跑，无需重标任何数据）

从数据集自动抽取每类 TCP 的首张样本作为基准，随机施加已知亚像素平移（`±35 px`）、旋转（`±3.5°`）、亮度增益与局部 `255` 强高光过曝，以及 `22 px` 后景深层螺丝视差偏移和 `±16 px` 夹爪开合变距，定量对比各模块精度：

```bash
# 1) 零额外依赖版（多角度掩膜梯度粗搜 + 原图法向边缘 ICP）：
python experiments/tcp-registration/evaluate_registration.py benchmark-synthetic \
  --data-dir "D:/work/光模块/calibration/tcp_roi400_labelme" \
  --output-dir runs/exp_reg_synthetic_edge \
  --matcher edge_template \
  --trials 30

# 2) 深度半稠密特征匹配版（LoFTR + 原图法向边缘 ICP）：
python experiments/tcp-registration/evaluate_registration.py benchmark-synthetic \
  --data-dir "D:/work/光模块/calibration/tcp_roi400_labelme" \
  --output-dir runs/exp_reg_synthetic_loftr \
  --matcher loftr \
  --trials 30
```

查看输出 `synthetic_benchmark_summary.json` 中三项核心对比：
- `exp_A_rigid_and_glare_4k_px`：`coarse_only` vs `coarse_plus_edge_icp`（验证原图边缘精修带来的数量级精度跃升）；
- `exp_B_3d_parallax_22px_4k_px`：`without_coplanar_mask` vs `with_coplanar_mask`（验证不加共面掩膜时的视差崩塌与加掩膜后的免疫效果）；
- `exp_C_variable_jaw_stroke_4k_px`：`single_global_rigid` vs `split_dual_jaw_rigid`（验证夹爪变行程下的分爪配准精度）。

---

### 实验二：制作 3 张黄金模板并在 400 张真实图像上全量免训练评测

#### Step 1：一键生成初始 LabelMe 模板文件
```bash
python experiments/tcp-registration/evaluate_registration.py init-templates \
  --data-dir "D:/work/光模块/calibration/tcp_roi400_labelme" \
  --output-dir runs/tcp_templates
```
该命令会在 `runs/tcp_templates/` 下生成 `template_tcp1.json`、`template_tcp2.json`、`template_tcp3.json` 及其对应原图。

#### Step 2：用 LabelMe 打开这 **3 张模板图**做 2 分钟精修确认（唯一人工步骤）
- **`template_tcp1.json`**：确认 `tcp` 点落在小孔正圆心，`coplanar_mask` 仅包住喷嘴前端圆形平面（不含后方六角螺母与支架）。
- **`template_tcp2.json`**：放大图像，把 `tcp_a` 点在**左夹层薄刀刃脊线中心**、把 `tcp_b` 点在**右夹层薄刀刃脊线中心**（并将 `tcp` 点设在两者中点）；确认 `coplanar_mask_a` / `coplanar_mask_b` 包住刀刃及内压块上下端头，且**严格不包含两侧深层螺丝安装耳片**。
- **`template_tcp3.json`**：确认 `tcp` 点在上下两横向金属块对称中心，`coplanar_mask_a` / `coplanar_mask_b` 仅包住上下两块共面金属端面（**切勿包入左侧过曝底座与后方滑轨**）。

#### Step 3：在全量 400+ 张图像上运行零训练配准评测
```bash
# 标准刚体模式（标定过程中夹爪开合状态固定）：
python experiments/tcp-registration/evaluate_registration.py eval-dataset \
  --data-dir "D:/work/光模块/calibration/tcp_roi400_labelme" \
  --template-dir runs/tcp_templates \
  --output-dir runs/exp_reg_full_loftr_icp \
  --matcher loftr \
  --refine edge_icp

# 分爪刚体模式（若数据集中包含夹爪不同开合行程 tool_state）：
python experiments/tcp-registration/evaluate_registration.py eval-dataset \
  --data-dir "D:/work/光模块/calibration/tcp_roi400_labelme" \
  --template-dir runs/tcp_templates \
  --output-dir runs/exp_reg_full_split_icp \
  --matcher loftr \
  --refine edge_icp \
  --split-jaws
```
> **注意**：评测输出的 `per_sample_metrics.csv` 中，由于历史 `tcp2` 的旧标注框在内压块而非真实刀刃上，`tcp2` 的定量数值在重标抽检集之前请优先结合 `runs/exp_reg_full_loftr_icp/vis/` 下的可视化十字准星图（青色十字准星是否死死咬住两条刀刃对称中心）以及同一标定组 `run_xxx_P01..P15` 的标定重投影残差 RMS 进行评判。

---

### 实验三（对照基线 Track B）：统一单框 `YOLO26n` 训练对比

若需同步对比“重标 TCP2 刀刃线段 + 统一 3 类单框 `YOLO26n`”方案：

```bash
# 1) 将 LabelMe 数据集转换为 3 类统一单框格式（TCP1 复用，TCP3 自动并集，TCP2 读取 tcp2_blade 双线段）：
python experiments/tcp-registration/prepare_single_box.py \
  --data-dir "D:/work/光模块/calibration/tcp_roi400_labelme" \
  --output-dir datasets/tcp_single_box_yolo

# 2) 使用 YOLO26n 训练（对比 imgsz=640 与 imgsz=960）：
yolo detect train model=weights/yolo26n.pt data=datasets/tcp_single_box_yolo/data.yaml \
  epochs=100 imgsz=640 batch=4 mosaic=0.0 fliplr=0.0 flipud=0.0 translate=0.12 hsv_v=0.25
```

---

## 4. 最终方案准出判据（Go / No-Go Criteria）

在本地 400 张图像（建议为 TCP2 随机抽 20 张精标真实刀刃作为独立测试真值集）跑完上述脚本后，按以下量化标准拍板产线最终架构：

1. **精度达标线**：测试集 P95 欧氏定位误差 `< 1.0 px`（原图 `4024 × 3036` 尺度，对应物理精度约 `< 0.025 mm`），最大误差 `< 2.0 px`，且无单帧飞点（门控拦截率 100%）。
2. **速度达标线**：机械臂停稳拍照标定节拍通常允许 `50 ~ 200 ms/帧`：
   - 若 **`edge_template + edge_icp`** 或 **`xfeat_star + edge_icp`** 在验证集全部收敛且 P95 `< 0.5 px`，直接采用**纯免训练单模板配准方案**（新工装 0 训练、1 张图上线，C++ 侧甚至只需移植百余行 OpenCV 梯度匹配 + 法向边缘 ICP 即可纯 CPU 毫秒级运行！）；
   - 若现场存在超出 `search_roi` 的极端大位移或严重遮挡导致粗配准偶发失锁，则采用 **`YOLO26n` 单框粗定位 + `Edge-ICP` 原图模板精修** 两阶段融合架构。

---

## 5. 6 组真实 TCP2 多工位标定图实测结果与三维阶差视差规律

以首张工位图 `capture_20261119_192710_796_8b5716bf_fused`（右下工位）构建**唯一 1 张黄金模板**，对跨度达 `ΔX = -742 px`、`ΔY = -1105 px` 的其余 5 个真实标定工位进行零训练（Zero-Shot）配准实测（注：测试输入为 `1024 × 772` 缩放图，以下误差全部折算回 `4024 × 3036` 原图像素尺度，`1 缩放像素 = 3.93 原图像素`）：

### 5.1 关键实测发现：刀刃与紧邻内压刀块之间存在 `1.85%` 的真实 3D 阶差视差

实测发现在普通非远心工业镜头下，TCP2 存在三层不同景深高度：
1. **后景固定白框与深层螺丝耳片**：若不加共面掩膜（`--no-mask`），`LoFTR` 匹配到固定背景框与深层螺丝，在上方工位（`192741`）最大误差高达 **`115.01 px`**。
2. **内压刀块表面（$Z_{\text{block}}$） vs 凸出薄刀刃尖端（$Z_{\text{blade}}$）**：为了保证切割/剥离时不干涉，薄刀刃比紧邻的内压刀块向镜头方向凸出约 $\kappa = \Delta Z / Z_{\text{blade}} \approx 0.0185$（约工作距的 `1.85%`）。当机械臂平移 `742 px` 时，压刀块仅移动 `729 px` 而刀刃移动 `742.3 px`，两者之间存在 **`13.3 px` 的真实三维透视阶差**。
3. **几何消解方案（`--z-parallax-kappa 0.0185`）**：在 [`TemplateRegistrar._project_point_full`](geometry_refine.py) 中引入单参数针孔阶差投影模型后，`LoFTR + Edge-ICP`、`XFeat* + Edge-ICP`、`EdgeTemplate + Edge-ICP` 三种完全不同的前端匹配器在经过 `PolarityEdgeICPRefiner` 后**收敛到完全一致的亚像素解（互差 `< 0.03 px`）**：

| 评测方案（仅用 `192710` 1 张模板，0 训练） | 4 个独立真值测试工位均值误差 (`4K px`) | 水平刀刃中心均值误差 `|\Delta X|` (`4K px`) | 最大误差 (`4K px`) | 等步长机械移动一致性误差 (`\Delta Y` 步差) |
| :--- | :---: | :---: | :---: | :---: |
| `LoFTR`（无共面掩膜 `--no-mask`） | `52.00 px` | `7.12 px` | `115.01 px` | `7.43 px` |
| `LoFTR` + 压块掩膜（未补偿刀刃凸出阶差 $\kappa=0$） | `12.72 px` | `7.09 px` | `16.79 px` | `0.14 px` |
| **`LoFTR` + 共面掩膜 + `Edge-ICP` + 阶差补偿 ($\kappa=0.0185$)** | **`2.66 px`** *(缩放图 `0.67 px`)* | **`0.98 px`** *(缩放图 `0.25 px`)* | `4.18 px` | **`0.14 px`** *(优于人工手标 `2.09 px`)* |
| **`XFeat*` + 共面掩膜 + `Edge-ICP` + 阶差补偿 ($\kappa=0.0185$)** | **`2.66 px`** *(缩放图 `0.67 px`)* | **`0.98 px`** *(缩放图 `0.25 px`)* | `4.19 px` | **`0.14 px`** |
| **`EdgeTemplate`（纯 OpenCV 零权重） + `Edge-ICP` ($\kappa=0.0185$)** | **`2.66 px`** *(缩放图 `0.67 px`)* | **`0.98 px`** *(缩放图 `0.25 px`)* | `4.19 px` | **`0.14 px`** |

> 在本地 `4024 × 3036` 无损原图上运行时，只需加上 `--z-parallax-kappa 0.0185`（亦可通过任意两个平移工位一键标定该物理常数，也可直接写入 `template_tcp2.json` 的 `"flags": {"z_parallax_kappa": 0.0185}`），即可消除刀刃凸出阶差。
