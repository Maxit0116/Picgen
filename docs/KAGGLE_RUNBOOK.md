# Kaggle 运行手册

本文说明如何把 Picgen 做成 **离线** Kaggle Dataset，在 GPU 上跑真实权重评估，再用 `notebooks/submission.ipynb` 关闭互联网提交，以及 16 GiB Mac 上的本地折中流程。

推理和评分过程都不能联网。权重只在开发机下载，再作为 Dataset 挂载。

相关入口：

- 下载权重：`scripts/download_weights.py`（仅开发阶段，需要网络）
- 本地评估：`scripts/eval.py`、`scripts/baseline_report.py`、`scripts/ablation_report.py`
- 模拟提交：`scripts/mock_submit.py`
- 提交 Notebook：`notebooks/submission.ipynb`

---

## 1. 准备并上传离线 Kaggle Dataset

建议拆成三个 Dataset，Notebook 和评估脚本都按固定路径查找。

| Dataset 建议名 | 内容 | Notebook / 脚本查找路径 |
|----------------|------|-------------------------|
| `picgen-src` | 代码包：`src/`、`scripts/`、`notebooks/`、`data/`、`requirements.txt`、`requirements-ml.txt`、`pyproject.toml` | `PICGEN_SRC=/kaggle/input/picgen-src/src` |
| `picgen-wheels` | 离线 wheelhouse | `PICGEN_WHEELHOUSE=/kaggle/input/picgen-wheels` |
| `picgen-weights` | `weights/` 快照 | `PICGEN_WEIGHTS=/kaggle/input/picgen-weights` |

### 1.1 开发机下载权重（需要网络）

在仓库根目录执行：

```bash
python scripts/download_weights.py --model sd-turbo
python scripts/download_weights.py --eval
```

完成后本地应有：

```
weights/
├── sd-turbo/
├── clip-vit-large-patch14/
├── aesthetic/sac+logos+ava1-l14-linearMSE.pth
└── paligemma2-10b-mix-448/
```

PaliGemma 2 10B 体积大，完整评估需要它。Hugging Face 下载前要接受模型许可；也可 `--source modelscope`。

### 1.2 制作代码包

不要把 `weights/`、`outputs/`、`.venv/`、密钥文件打进代码包。

```bash
mkdir -p dist/picgen-src
rsync -a --delete \
  --exclude '.git' \
  --exclude '.venv' \
  --exclude 'weights' \
  --exclude 'outputs' \
  --exclude '__pycache__' \
  --exclude '.pytest_cache' \
  ./ dist/picgen-src/
```

确认 `dist/picgen-src/src/picgen/model.py` 和 `dist/picgen-src/notebooks/submission.ipynb` 都在。

### 1.3 制作 wheelhouse

在与 Kaggle 相同的 Linux + Python 3.10/3.12 环境下载 wheel，避免本机 macOS wheel 无法安装。

```bash
mkdir -p dist/picgen-wheels
python -m pip download -d dist/picgen-wheels \
  -r requirements.txt \
  -r requirements-ml.txt \
  pytest
```

Kaggle GPU 镜像通常已带 CUDA 版 `torch`。若 `pip download torch` 体积过大，可只打包其余依赖，并在 Notebook 里确认镜像已提供 `torch` / `diffusers` / `transformers`。

### 1.4 上传 Dataset

1. 打开 [Kaggle Datasets](https://www.kaggle.com/datasets) → New Dataset。
2. 分别上传 `dist/picgen-src`、`dist/picgen-wheels`、整个 `weights/` 目录。
3. 可见性按作业要求设置。提交评分时 Notebook 必须能挂载这三个 Dataset。
4. 权重 Dataset 更新后，记下新版本号；Notebook 要重新 Attach 最新版本。

上传后在任意 Notebook 里确认：

```text
/kaggle/input/picgen-src/src/picgen/model.py
/kaggle/input/picgen-wheels/*.whl
/kaggle/input/picgen-weights/sd-turbo/model_index.json
/kaggle/input/picgen-weights/clip-vit-large-patch14/
/kaggle/input/picgen-weights/paligemma2-10b-mix-448/
```

---

## 2. 在 Kaggle GPU 上跑完整真实权重评估

目标：用本地 CLIP 审美、PaliGemma 2 10B OCR/VQA，对官方 15 条和自建验证集做完整对照。代理分数不能代替这一步。

### 2.1 创建评估 Notebook

1. New Notebook，Accelerator 选 **GPU T4 x2** 或 **P100**。
2. Internet **先打开**，仅用于确认环境；权重和代码必须来自已挂载 Dataset，评估脚本本身不会下载模型。正式复现时改为 Internet **OFF**，并确认 Dataset 已挂载。
3. Add Data：挂载 `picgen-src`、`picgen-wheels`、`picgen-weights`。
4. 如需持久化报告，打开 Persistence 或把 `outputs/` 存到工作目录。

T4 x2 时，可用一张卡跑扩散出图，另一张卡跑评估；当前脚本默认使用 `cuda` 可见的第一张卡。PaliGemma 2 10B 建议单独占用显存，评估前不要同时常驻过大的扩散模型。

### 2.2 安装依赖并设置离线路径

```python
import os, sys, subprocess
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["PICGEN_OFFLINE"] = "1"
os.environ["PICGEN_SRC"] = "/kaggle/input/picgen-src/src"
os.environ["PICGEN_WEIGHTS"] = "/kaggle/input/picgen-weights"
os.environ["PICGEN_WHEELHOUSE"] = "/kaggle/input/picgen-wheels"

sys.path.insert(0, os.environ["PICGEN_SRC"])
wheelhouse = Path(os.environ["PICGEN_WHEELHOUSE"])
if wheelhouse.is_dir():
    subprocess.check_call([
        sys.executable, "-m", "pip", "install",
        "--no-index", f"--find-links={wheelhouse}",
        "numpy", "pillow", "lxml", "defusedxml", "cairosvg",
        "opencv-python-headless", "transformers", "accelerate",
        "safetensors", "sentencepiece", "protobuf", "diffusers",
    ])
```

确认没有设置 `PICGEN_DISABLE_PALIGEMMA`。完整评估必须加载 PaliGemma 2 10B。

### 2.3 先生成，再评分

官方 15 条：

```bash
python /kaggle/input/picgen-src/scripts/infer.py \
  --input /kaggle/input/picgen-src/data/official/train.csv \
  --output /kaggle/working/outputs/official \
  --backend diffusion \
  --candidates 2 \
  --weights-dir /kaggle/input/picgen-weights

python /kaggle/input/picgen-src/scripts/eval.py \
  --results /kaggle/working/outputs/official \
  --descriptions /kaggle/input/picgen-src/data/official/train.csv \
  --questions /kaggle/input/picgen-src/data/official/questions.csv \
  --weights-dir /kaggle/input/picgen-weights \
  --output /kaggle/working/outputs/eval/official
```

自建验证集：

```bash
python /kaggle/input/picgen-src/scripts/infer.py \
  --input /kaggle/input/picgen-src/data/val/descriptions.csv \
  --output /kaggle/working/outputs/val \
  --backend diffusion \
  --candidates 2 \
  --weights-dir /kaggle/input/picgen-weights

python /kaggle/input/picgen-src/scripts/eval.py \
  --results /kaggle/working/outputs/val \
  --descriptions /kaggle/input/picgen-src/data/val/descriptions.csv \
  --questions /kaggle/input/picgen-src/data/val/questions.csv \
  --weights-dir /kaggle/input/picgen-weights \
  --output /kaggle/working/outputs/eval/val
```

查看 `metrics.json`：

- `score_sources.aesthetic` 应为 CLIP / 线性头，而不是 `proxy`
- `score_sources.vqa` 与 `score_sources.ocr` 应为 PaliGemma，而不是 `proxy`
- `missing_models` 应为空
- 报告含 `mean_final`、`mean_vqa`、`mean_aesthetic`、`mean_ocr_penalty`、`fail_count` 和 `by_category`

### 2.4 跑消融矩阵

```bash
python /kaggle/input/picgen-src/scripts/ablation_report.py \
  --configs full \
  --datasets official,val \
  --weights-dir /kaggle/input/picgen-weights \
  --preprocess \
  --output /kaggle/working/outputs/eval/ablation_report.md
```

脚本会写出 `ablation_report.md` 与 `ablation_report.json`。失败或超时的实验会保留 `status` 和精确 `error`，不会从报告里消失。推荐配置只从 **非超时且 fail_count=0** 的实验中选取，并给出相对 `default_svg` 与 `template` 的分差。

显存不够时，先跑：

```bash
python /kaggle/input/picgen-src/scripts/ablation_report.py \
  --configs default_svg,template,diffusion,diffusion_vtracer \
  --datasets official,val \
  --limit 15 \
  --weights-dir /kaggle/input/picgen-weights \
  --output /kaggle/working/outputs/eval/ablation_smoke.md
```

确认真实分数链路打通后，再跑全量 `official,val`。

---

## 3. 关闭互联网运行提交 Notebook

这是正式提交路径。评分容器不能联网，也不能在运行时下载权重。

### 3.1 Notebook 设置

1. 打开或复制 `notebooks/submission.ipynb` 到 Kaggle。
2. Accelerator：GPU T4 x2 或 P100。
3. **Internet OFF**。
4. Add Data：`picgen-src`、`picgen-wheels`、`picgen-weights`。竞赛提交时还会挂载隐藏测试集和 `kaggle_evaluation`。
5. 如需缺权重立即失败，设置 `STRICT_WEIGHTS = True` 或环境变量 `PICGEN_STRICT_WEIGHTS=1`。

### 3.2 运行顺序

按 Notebook 单元格从上到下执行：

1. 写入 `HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`、`PICGEN_OFFLINE=1`。
2. 从 wheelhouse 执行 `pip install --no-index --find-links ...`。
3. 解析 `PICGEN_SRC` / `PICGEN_WEIGHTS`，导入 `Model`。
4. 无参构造 `Model()`，对 `"a purple forest at dusk"` 调用 `predict()`，确认返回合法 SVG。
5. 调用 `kaggle_evaluation.test(Model)`。官方 helper 会循环隐藏测试描述，检查返回值是 `str` SVG，并写出提交文件。

本地没有 `kaggle_evaluation` 时，用同一接口做模拟：

```bash
python scripts/mock_submit.py --backend diffusion --candidates 2 --weights-dir weights
```

### 3.3 核对 `submission.csv` 与 gateway

成功时应看到：

- 工作目录或 helper 输出中有 `submission.csv`
- 列为 `id,svg`
- 每一行 SVG 都能被约束检查接受，且不超过 10,000 字节
- 日志中没有下载权重、没有 HTTP 请求
- 缺权重时：默认打印明确警告并回退；`STRICT_WEIGHTS` 打开时应直接失败，而不是静默用模板糊弄提交

若 `kaggle_evaluation` 未安装，Notebook 会提示改跑 `scripts/mock_submit.py`。正式得分必须以竞赛环境里 Internet OFF 的 gateway 运行为准。

---

## 4. 本地 16 GiB Mac 流程

16 GiB 统一内存装不下 PaliGemma 2 10B（约 18GB）。本地用代理 OCR/VQA，同时保留真实 MPS 扩散和真实 CLIP 审美。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pip install -r requirements-ml.txt

python scripts/download_weights.py --model sd-turbo
python scripts/download_weights.py --eval-model clip
python scripts/download_weights.py --eval-model aesthetic

export PICGEN_DISABLE_PALIGEMMA=1
# 等价开关：export PICGEN_DISABLE_VQA_MODEL=1
```

推理与评估：

```bash
python scripts/infer.py \
  --input data/official/train.csv \
  --output outputs/official \
  --backend diffusion \
  --candidates 2

python scripts/eval.py \
  --results outputs/official \
  --descriptions data/official/train.csv \
  --questions data/official/questions.csv \
  --output outputs/eval/official
```

快速消融（模板与后处理开关，不加载扩散）：

```bash
python scripts/ablation_report.py \
  --configs default \
  --datasets official,val \
  --limit 8 \
  --output outputs/eval/ablation_report.md
```

有扩散权重后，可把 `--configs` 换成 `default_svg,template,diffusion`。完整 PaliGemma 对照仍放到第 2 节的 Kaggle GPU 流程。

本地注意：

- `PICGEN_DISABLE_PALIGEMMA=1` 时，OCR/VQA 走离线代理，CLIP 审美和 `sd-turbo` 仍读本地权重。
- `--weights-dir` 一旦传入，只在该目录查找权重，不会回退到仓库默认 `weights/`。
- 评估日志若列出 `paligemma2-10b-mix-448`，在 Mac 上是预期现象；Kaggle 完整评估不应再缺失该模型。

---

## 5. 提交前核对清单

- [ ] 三个 Dataset 已上传，Notebook 挂载的是目标版本
- [ ] 代码包不含 `weights/`、`.env`、`kaggle.json`
- [ ] 评估 `score_sources` 显示 CLIP 与 PaliGemma，而不是 proxy
- [ ] `ablation_report.json` 保留失败实验记录
- [ ] `submission.ipynb` 在 Internet OFF 下跑通
- [ ] `submission.csv` 为 `id,svg`，SVG 全部合法
- [ ] 推理日志无运行时下载
