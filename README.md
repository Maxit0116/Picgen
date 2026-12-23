# Picgen

离线文本生成 SVG 系统，对应 Kaggle 赛题 [Drawing with LLMs](https://www.kaggle.com/competitions/drawing-with-llms) 与本次课程作业。

输入一条英文描述，输出合法 SVG。推理和评分过程不联网；本地模型和自行训练的模型都可以用。

## 文档

- [产品需求文档 PRD](docs/PRD.md)
- [开发计划 DevPlan](docs/DEVPLAN.md)
- [Kaggle 运行手册](docs/KAGGLE_RUNBOOK.md)
- [官方 starter 对照笔记](docs/notes-starters.md)

## 当前进度

`dev` 上本地闭环已可运行：工程骨架、SVG 约束与渲染、`Model.predict()` / CLI、本地评估、扩散出图、栅格转 SVG、候选筛选、自建验证集、模拟提交与消融矩阵。`backend=auto` 在本地已有扩散权重且安装了 torch / diffusers 时走出图；否则回退到模板后端。PaliGemma 2 10B 真实 VQA 全量对照，以及 Kaggle Internet OFF 的正式提交，仍需按 [Kaggle 运行手册](docs/KAGGLE_RUNBOOK.md) 在 GPU 上完成。

## 环境

建议 Python 3.12。macOS 需要系统已安装 cairo（本机 Homebrew 已提供 `libcairo`）。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

如需本地扩散出图：

```bash
pip install -r requirements-ml.txt
python scripts/download_weights.py --model sd-turbo
```

如需本地评估模型（CLIP 审美、线性头、PaliGemma OCR/VQA）：

```bash
python scripts/download_weights.py --eval
python scripts/download_weights.py --eval-model clip
python scripts/download_weights.py --eval-model aesthetic
python scripts/download_weights.py --eval-model paligemma
```

评估权重写入：

- `weights/clip-vit-large-patch14`
- `weights/aesthetic/sac+logos+ava1-l14-linearMSE.pth`
- `weights/paligemma2-10b-mix-448`

`scripts/download_weights.py` 只用于开发阶段下载公开权重，默认只拉取推理需要的 fp16 文件，并优先走 ModelScope。推理代码不会联网拉取模型。完整快照可用 `--full`。PaliGemma 2 在 Hugging Face 上需要接受许可；也可 `--source modelscope`。

## 本地推理

```bash
python scripts/infer.py --prompt "a purple forest at dusk" --output outputs/infer --backend auto
python scripts/infer.py --input data/official/train.csv --output outputs/official --backend template
```

## 本地评估

当前若没有 CLIP / PaliGemma 本地权重，评估会使用离线代理分数，并在日志中列出缺失模型。

```bash
python scripts/eval.py \
  --results outputs/official \
  --descriptions data/official/train.csv \
  --questions data/official/questions.csv \
  --output outputs/eval
```

对照默认 SVG 与某个后端：

```bash
python scripts/baseline_report.py --backend template --datasets official,val --output outputs/eval/baseline_report.md
```

Phase 9 / 11 多配置消融（失败实验会保留错误原因）：

```bash
python scripts/ablation_report.py \
  --configs default \
  --datasets official,val \
  --output outputs/eval/ablation_report.md
```

`--configs` 可以是预设组 `default` / `phase9` / `phase11` / `full`，也可以是逗号分隔的预设名、JSON 列表或 JSON 文件。脚本同时写出 `ablation_report.md` 与 `ablation_report.json`。`--preprocess`、`--limit`、`--weights-dir`、`--datasets official,val` 与 `--output` 的含义与评估脚本一致。

`--weights-dir` 一旦传入，评估和推理只在该目录及其标准子目录中查找权重，不会再回退到仓库默认的 `weights/`。未传 `--weights-dir` 时，仍按 `PICGEN_WEIGHTS`（或 `PICGEN_WEIGHTS_DIR`）以及默认 `weights/` 查找。

16 GiB 机器若已下载 CLIP 与扩散权重、但不想加载约 18GB 的 PaliGemma 2 10B，可设置：

```bash
export PICGEN_DISABLE_PALIGEMMA=1
```

此时 OCR / VQA 使用离线代理分数，CLIP 审美和 `sd-turbo` 仍可走真实本地权重。`PICGEN_DISABLE_VQA_MODEL=1` 效果相同。

## 模拟提交

```bash
python scripts/mock_submit.py --backend template --candidates 2
```

脚本会优先探测并调用环境中的 `kaggle_evaluation.test(Model)`；若辅助包不存在，则按官方接口做本地模拟：无参构造 `Model()`、对每条描述调用 `predict()`、校验 SVG，并写出 `submission.csv`（`id,svg`）与汇总。

## Kaggle 离线提交

完整步骤见 [docs/KAGGLE_RUNBOOK.md](docs/KAGGLE_RUNBOOK.md)，包括离线 Dataset 打包、T4×2 / P100 真实权重评估、Internet OFF 提交，以及 16 GiB Mac 流程。

提交 Notebook 见 `notebooks/submission.ipynb`。评分时关闭互联网，并挂载：

1. 依赖 wheel Dataset，Notebook 内执行 `pip install --no-index --find-links /kaggle/input/picgen-wheels ...`（也可用 `PICGEN_WHEELHOUSE`）。
2. 源码 Dataset 或工作目录中的 `src/`，通过 `PICGEN_SRC` 或 `/kaggle/input/picgen-src/src` 导入。
3. 权重 Dataset，设置 `PICGEN_WEIGHTS=/kaggle/input/picgen-weights`，或把快照放到 `/kaggle/input/.../sd-turbo`。

Notebook 保持 `HF_HUB_OFFLINE=1` 等离线开关，默认 `candidates=2`，并调用 `kaggle_evaluation.test(Model)`。缺少扩散权重时会打印明确警告；将 `STRICT_WEIGHTS = True` 或环境变量 `PICGEN_STRICT_WEIGHTS=1` 可改为直接失败。

## 测试

```bash
pytest -q
```

## 已确认原则

1. 评分优先对齐 Kaggle 最终指标 SVG Image Fidelity Score。
2. 推理阶段不调用大模型 API；本地离线模型可用，也允许自建 SVG 数据集后训练。
3. 第一名方案（文本 → 扩散模型 → 轮廓提取 → SVG）作为目标基线，同时保留更优方案对照。
4. 交付本地 `Model.predict()` 与可提交的 Kaggle Notebook。
5. 作业截止日期、算力环境和报告格式暂未公布。
