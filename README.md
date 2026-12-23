# Picgen

离线文本生成 SVG 系统，对应 Kaggle 赛题 [Drawing with LLMs](https://www.kaggle.com/competitions/drawing-with-llms) 与本次课程作业。

输入一条英文描述，输出合法 SVG。推理和评分过程不联网；本地模型和自行训练的模型都可以用。

## 文档

- [产品需求文档 PRD](docs/PRD.md)
- [开发计划 DevPlan](docs/DEVPLAN.md)
- [官方 starter 对照笔记](docs/notes-starters.md)

## 当前进度

已完成可本地跑通的最小闭环：SVG 约束、`Model.predict()`、模板后端、本地评估代理、验证集、栅格转 SVG、扩散后端、模拟提交。本机已安装 torch / diffusers，并已放入 `weights/sd-turbo` 的 fp16 推理权重。`backend=auto` 会走本地扩散出图。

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

`scripts/download_weights.py` 只用于开发阶段下载公开权重，默认只拉取推理需要的 fp16 文件，并优先走 ModelScope。推理代码不会联网拉取模型。完整快照可用 `--full`。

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

## 模拟提交

```bash
python scripts/mock_submit.py --backend template
```

Kaggle 提交草稿见 `notebooks/submission.ipynb`。评分时关闭互联网，并把权重放到 `/kaggle/input` 或 `PICGEN_WEIGHTS`。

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
