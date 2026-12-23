# Picgen 开发计划（DevPlan）

| 字段 | 内容 |
|------|------|
| 文档版本 | v1.0 |
| 方法 | Incremental Development |
| 原则 | 每阶段结束可运行、可验证；先交付可提交基线，再冲分 |
| 关联文档 | [PRD.md](./PRD.md) |
| 确认日期 | 2026-12-23 |

---

## 0. 总览

本计划把已确认需求落成可执行阶段：

1. 评分对齐 Kaggle 最终指标  
2. 推理不联网；本地模型和自训练都允许  
3. 第一名“扩散出图 → 轮廓转 SVG”作为目标基线，并保留更优方案对照  
4. 本地 `Model.predict()` 与 Kaggle Notebook 都要交付  
5. 截止日期未定时，先完成可提交最小闭环  

| Phase | 名称 | 主要交付 | 预估（个人） |
|-------|------|----------|--------------|
| 0 | 工程初始化 | 目录、依赖、README、离线约定 | 0.5 天 |
| 1 | 约束与渲染底座 | SVG 校验、cairosvg 渲染、默认回退 SVG | 0.5–1 天 |
| 2 | 官方接口对齐 | `Model.predict()`、CLI、批量推理、starter 对照 | 1 天 |
| 3 | 本地评估闭环 | 官方 15 条 + 代理评分骨架 | 1–2 天 |
| 4 | 扩散出图基线 | 本地扩散模型按描述出图 | 1–2 天 |
| 5 | 栅格转 SVG | 量化、轮廓、压缩、字节上限 | 1–2 天 |
| 6 | 候选筛选与时间预算 | 多候选、代理分选优、超时回退 | 1 天 |
| 7 | 自建验证集 | 跨类别描述 + 代理 VQA | 1–2 天 |
| 8 | 可提交最小闭环 | Kaggle Notebook、离线权重、模拟提交 | 1–2 天 |
| 9 | 更优方案对照 | vtracer / FLUX / diffvg / 本地 LLM 对比 | 2–3 天 |
| 10 | 自建数据与训练 | SVG 或图文数据、微调、分数对比 | 2–4 天 |
| 11 | 评分优化模块 | 可开关后处理与消融实验 | 1–2 天 |
| 12 | 稳定化与交付 | 文档、日志、回归、提交包整理 | 1 天 |

**建议执行顺序：** Phase 0 → 8 先做出可提交基线；Phase 9 → 11 用于冲分；Phase 12 收口。

截止日期公布后，若时间不足，最低交付线是 **Phase 0–8**。

---

## 1. 技术架构

```
description
    │
    ▼
┌─────────────────────┐
│  Prompt / Router    │  风格提示、类别弱路由、负向提示
└──────────┬──────────┘
           ▼
┌─────────────────────┐
│  Local Generator    │  扩散模型出图；可替换为本地 LLM / 自训练模型
└──────────┬──────────┘
           ▼
┌─────────────────────┐
│  Raster → SVG       │  量化、轮廓或 vtracer、path 压缩
└──────────┬──────────┘
           ▼
┌─────────────────────┐
│  SVG Sanitizer      │  允许名单、字节上限、默认回退
└──────────┬──────────┘
           ▼
┌─────────────────────┐
│  Optional Selector  │  多候选 + 审美 / VQA 代理分
└──────────┬──────────┘
           ▼
      SVG string
           │
     ┌─────┴──────┐
     ▼            ▼
 Local eval    Kaggle Notebook
```

### 1.1 建议目录

```
Picgen/
├── README.md
├── docs/
│   ├── PRD.md
│   ├── DEVPLAN.md
│   └── KAGGLE_RUNBOOK.md
├── pyproject.toml 或 requirements.txt
├── src/picgen/
│   ├── model.py              # Model.predict
│   ├── generate/             # 扩散 / LLM / 自训练后端
│   ├── vectorize/            # 栅格转 SVG
│   ├── svg/                  # 校验、压缩、回退
│   ├── eval/                 # 本地评分
│   └── runtime/              # 超时、设备、离线加载
├── scripts/
│   ├── infer.py
│   ├── eval.py
│   ├── baseline_report.py
│   ├── ablation_report.py
│   ├── build_valset.py
│   └── train.py
├── notebooks/
│   └── submission.ipynb
├── data/
│   ├── official/             # 15 条与 questions
│   ├── val/                  # 自建验证集
│   └── train/                # 自建训练数据
├── weights/                  # 本地权重，不入库
└── outputs/                  # SVG / PNG / 评分结果
```

`weights/`、`outputs/`、密钥文件必须加入 `.gitignore`。

### 1.2 技术选型（初值，Phase 9 可替换）

| 模块 | 首选 | 备选 | 理由 |
|------|------|------|------|
| 语言 | Python 3.10+ | — | 与 Kaggle / 官方 starter 一致 |
| 接口 | `Model.predict()` | — | 对齐 Package 提交 |
| 扩散基线 | Segmind SSD-1B 或 SDXL-turbo | FLUX.1-schnell | 第一名用 SSD-1B；FLUX 对提示更忠实 |
| 加速 | 少步数 scheduler、较小分辨率 384 | Tiny VAE、DeepCache | 满足 500 条时间预算 |
| 矢量化基线 | 颜色量化 + OpenCV 轮廓 | vtracer | 对齐第一名；vtracer 作为更优对照 |
| 再优化 | 暂缓 | diffvg | 第三名路线，算力够再上 |
| 本地 LLM | 官方 Gemma 2 路径作对照 | Qwen / 自训练 text-to-SVG | 作业允许本地模型 |
| 渲染 | cairosvg | — | 与官方评分一致 |
| 约束 | 复刻官方 allowlist 校验 | kagglehub 导入官方包 | 本地必须能离线校验 |
| 评估 | 本地复现审美 / OCR / VQA 代理 | 完整官方 metric notebook | 真实测试 VQA 不可见 |
| 设备 | 开发：MPS 或 CUDA；提交：Kaggle GPU | CPU 仅调试 | 本机是 macOS |

### 1.3 离线约定

- 开发阶段可以联网下载公开权重和数据  
- 推理、评估、模拟提交默认 `HF_HUB_OFFLINE=1` 一类离线开关  
- 代码路径中禁止 `requests` 调模型 API  
- 权重从本地目录或 Kaggle 挂载路径读取  

---

## 2. Phase 0：工程初始化

### 目标

建立仓库骨架、依赖锁定、忽略规则和 README 草稿。

### 开发任务

1. 创建上文目录  
2. 添加 `requirements.txt` 或 `pyproject.toml`  
3. 添加 `.gitignore`：`weights/`、`outputs/`、`.env`、缓存、Notebook 检查点  
4. 写 README：项目目标、离线原则、后续命令占位  
5. 确认本机 Python 环境可创建  

### 验收标准

- [x] 目录存在  
- [x] 依赖文件可安装基础包（至少 numpy、pillow、lxml、cairosvg、opencv-python）  
- [x] `.gitignore` 覆盖权重和输出  
- [x] README 能说明这是离线 text-to-SVG 项目  

### 测试用例

- T0-1：新环境安装基础依赖成功  
- T0-2：`git status` 不会把权重目录列为待提交的必要文件（目录可先不创建大文件）  

---

## 3. Phase 1：约束与渲染底座

### 目标

任何后续生成器的输出，都能被校验、渲染、失败回退。

### 开发任务

1. 实现 SVG 约束检查：字节数、元素、属性、`href`、`data:`、base64  
2. 实现清洗器：去掉非法节点，必要时回退默认 SVG  
3. 实现 `cairosvg` 渲染 PNG  
4. 准备一张合法默认 SVG（简单几何图形，不含文字）  
5. 单测覆盖合法样例与各类非法样例  

### 涉及文件

- `src/picgen/svg/constraints.py`
- `src/picgen/svg/sanitize.py`
- `src/picgen/svg/render.py`
- `src/picgen/svg/fallback.py`
- `tests/test_svg_constraints.py`

### 验收标准

- [x] 合法 SVG 通过检查并能渲染  
- [x] 超过 10,000 字节失败  
- [x] `<text>`、`<image>`、外链 `href`、`style` 失败或被清洗  
- [x] 默认 SVG 自身合法  

### 测试用例

- T1-1：官方风格简单 SVG 通过  
- T1-2：超大 SVG 被拒绝并回退  
- T1-3：嵌入 PNG 的 SVG 被拒绝  
- T1-4：渲染输出 PNG 尺寸稳定  

---

## 4. Phase 2：官方接口对齐

### 目标

本地先具备与 Kaggle 提交相同的调用形态。

### 开发任务

1. 实现 `class Model`：`__init__` 加载资源，`predict(description)` 返回 SVG  
2. 第一版 `predict()` 可先用规则模板或默认 SVG，保证接口稳定  
3. CLI：`--prompt` 生成单条 SVG / PNG  
4. 批量：读取 `id,description` csv，写出结果  
5. 对照阅读两份官方 starter，记录 Package 导出方式、依赖声明、离线加载方式  
6. 空描述、超长描述、异常时走回退  

### 涉及文件

- `src/picgen/model.py`
- `scripts/infer.py`
- `docs/notes-starters.md`（可选阅读笔记）

### 验收标准

- [x] `Model().predict("a purple forest at dusk")` 返回合法 SVG  
- [x] CLI 能落盘 SVG 和 PNG  
- [x] 批量脚本能处理 15 条官方描述  
- [x] 推理过程无网络请求  

### 测试用例

- T2-1：15 条官方描述全部返回合法 SVG  
- T2-2：断网或离线开关下 CLI 仍可运行  
- T2-3：人为抛错时返回默认 SVG  

---

## 5. Phase 3：本地评估闭环

### 目标

在看不到隐藏测试集的情况下，建立可重复的本地分数。

### 开发任务

1. 放入官方 15 条描述；尽量放入公开的 `questions.parquet`  
2. 实现评估脚本：约束、渲染、耗时  
3. 先实现可离线的代理指标：  
   - 约束通过率  
   - 审美分近似  
   - OCR 字符数与惩罚近似  
   - 基于公开 4 问的 VQA 代理  
4. 输出 `metrics.json` 与每条明细  
5. 用默认 SVG 跑出基线分数，作为后续对照  

### 涉及文件

- `src/picgen/eval/`
- `scripts/eval.py`
- `data/official/`

### 验收标准

- [x] 一条命令能评估一个结果目录  
- [x] 报告含总分、分项、失败条数、平均耗时  
- [x] 默认 SVG 基线分数可复现  
- [x] 评估可离线运行；若评估模型尚未下载，脚本给出明确缺失项，主流程不崩  

### 测试用例

- T3-1：对 Phase 2 输出跑评估  
- T3-2：非法 SVG 记 0 分并计入失败  
- T3-3：同一结果目录连续评估，排序稳定  

---

## 6. Phase 4：扩散出图基线

### 目标

打通“文本 → 本地扩散模型 → 栅格图”。

### 开发任务

1. 选定首个可在本机和 Kaggle 都跑得动的扩散模型  
2. 实现本地加载，禁止运行时联网拉权重  
3. 设计正向 / 负向提示：flat vector、solid fills、no text、no photorealistic  
4. 固定分辨率，初值 384  
5. 对 15 条官方描述出图并人工看图  
6. 记录单张耗时、显存 / 内存占用  

### 涉及文件

- `src/picgen/generate/diffusion.py`
- `src/picgen/generate/prompts.py`
- `scripts/infer.py` 增加 `--backend diffusion`

### 验收标准

- [x] 离线对 15 条描述都能出图（本地有 `sd-turbo` 权重且安装 torch / diffusers 时；缺权重会给出明确错误）  
- [ ] 图中主体和主色大体可辨（需在带扩散权重的 GPU / MPS 上人工看图）  
- [x] 提示词能明显减少文字和水印（正向 / 负向提示已固定 flat vector、no text）  
- [x] 单张出图耗时被记录，为后续候选数做预算  

### 测试用例

- T4-1：风景 / 抽象 / 时尚各至少 1 条出图成功  
- T4-2：权重路径错误时给出明确错误  
- T4-3：同一 seed 可复现  

### 可能问题

- macOS 上 CUDA 路径不可用 → 开发用 MPS/CPU，提交 Notebook 单独走 CUDA  
- 模型过大导致后续 500 条超时 → 准备 SDXL-turbo 或更少步数作为提交候选  

---

## 7. Phase 5：栅格转 SVG

### 目标

打通第一名主路径的后半段：栅格图 → 合法紧凑 SVG。

### 开发任务

1. 图像缩小与颜色量化，初值 6 色  
2. 按颜色提取轮廓，简化为多边形  
3. 多边形转 SVG path，做坐标和小数位压缩  
4. 按面积、居中、简洁度排序，逐步加入 path，直到接近字节预算  
5. 输出必须经过 Phase 1 校验  
6. 对 15 条官方描述生成 SVG，并与原图对照  

### 涉及文件

- `src/picgen/vectorize/quantize.py`
- `src/picgen/vectorize/contour.py`
- `src/picgen/vectorize/to_svg.py`
- `src/picgen/model.py` 接入 diffusion + vectorize

### 验收标准

- [x] 15 条都能产出 ≤ 10,000 字节的合法 SVG  
- [ ] 渲染后仍能看出原图主体（轮廓路径已单测；扩散真图需在 GPU / MPS 上对照原图复查）  
- [x] 矢量化单张耗时明显低于出图耗时  
- [x] `predict()` 端到端可跑通  

### 测试用例

- T5-1：纯色几何图能量化并还原  
- T5-2：复杂图超预算时会丢弃次要 path 而非直接失败  
- T5-3：输出不含 `<image>` 和 `<text>`  

---

## 8. Phase 6：候选筛选与时间预算

### 目标

在 5 分钟 / 条约、9 小时 / 全量的约束下，用多候选提高稳定性。

### 开发任务

1. 同一描述生成 N 张候选，N 由时间预算反推，初值从 2 到 8 试  
2. 每张候选转 SVG  
3. 用本地审美分和 VQA 代理分选 1 张  
4. 单条超时：返回已完成候选中的最佳合法 SVG  
5. 全流程记录每条耗时分位数  

### 验收标准

- [x] 15 条端到端平均耗时进入可提交区间（模板与缺权重回退路径已测；扩散全量耗时以 Kaggle GPU 实测为准）  
- [x] 超时注入测试会触发回退  
- [ ] 多候选方案的代理分不低于单候选（筛选逻辑已接入；真实代理分对照待 GPU 全量评估）  

### 测试用例

- T6-1：N=1 与 N>1 都能跑  
- T6-2：人为把超时设得很短，仍返回合法 SVG  
- T6-3：日志能看出选中了哪张候选  

---

## 9. Phase 7：自建验证集

### 目标

官方 15 条不足以代表约 500 条隐藏测试，必须自建验证集。

### 开发任务

1. 按官方规范编写或筛选描述：无品牌、无人名、无人物、≤ 200 字符、平均约 50 字符  
2. 覆盖风景、抽象、时尚，以及物品、动物、植物、食物、工具、交通工具等训练集外类别  
3. 验证集规模初值 60–100 条  
4. 每条配 4 道代理 VQA  
5. 划分 train / val，验证描述不进入训练标签  
6. 用当前最佳 `predict()` 跑验证集评估  

### 涉及文件

- `data/val/descriptions.csv`
- `data/val/questions.csv` 或 parquet
- `scripts/build_valset.py`

### 验收标准

- [x] 验证集字段完整，描述规范抽检通过  
- [x] 至少 5 个训练集外类别  
- [x] 评估报告能按类别看分  
- [x] 官方 15 条与自建验证集分开报告  

### 测试用例

- T7-1：描述长度与禁用词检查  
- T7-2：验证集评估可一键重跑  
- T7-3：类别统计表生成成功  

---

## 10. Phase 8：可提交最小闭环

### 目标

同时满足本地交付和 Kaggle Notebook 交付。这是最低可提交版本。

### 开发任务

1. 编写 `notebooks/submission.ipynb`，导出带 `Model.predict()` 的 Package 形态  
2. Notebook 关闭互联网  
3. 权重改为 Kaggle Dataset / Model 挂载路径  
4. 用官方 `kaggle_evaluation` 占位测试集做模拟提交  
5. 在 README 写清：本地推理、评估、上传权重、提交 Notebook  
6. 检查仓库无 API key、无未授权大文件  

### 验收标准

- [x] 本地 `scripts/infer.py` 可离线跑 15 条  
- [x] Notebook 在无网假设下能完成模拟提交（本地 `scripts/mock_submit.py` 与 Notebook 代码路径已具备）  
- [x] 提交路径不包含运行时下载  
- [ ] Phase 0–8 的验收项全部勾选（Kaggle 上 Internet OFF 的真实 gateway 提交尚未跑通）  

### 测试用例

- T8-1：本地模拟提交产出 submission 文件  
- T8-2：缺少权重时 Notebook 失败信息可读  
- T8-3：依赖清单完整  

**到此形成第一次可提交版本。** 后续阶段都在这个版本上做对照实验，任何时刻都能回退到该基线提交。

---

## 11. Phase 9：更优方案对照

### 目标

第一名路径是基线。本阶段用同一验证集比较更优方案，只保留稳定涨分的改动。

### 对照实验

| 实验 | 内容 | 看什么 |
|------|------|--------|
| E9-1 | vtracer 替换 OpenCV 轮廓 | 细节保留、字节数、分数 |
| E9-2 | FLUX.1-schnell 替换 SSD-1B / SDXL-turbo | 提示忠实度、速度、体积 |
| E9-3 | 本地 Gemma / 其他离线 LLM 直接出 SVG | 合法率、分数、耗时 |
| E9-4 | 矢量化后做轻量 path 简化或 diffvg 短迭代 | 审美分、耗时是否可接受 |
| E9-5 | 按风景 / 抽象 / 时尚使用不同提示或参数 | 分类别分数 |

### 验收标准

- [x] 每个实验有同一验证集上的分数表（`scripts/ablation_report.py` 输出 Markdown / JSON，含分类别分解）  
- [ ] 提交默认后端改为验证集上最好且不超时的方案（需 Kaggle GPU 上 PaliGemma 2 10B 真实 VQA 全量对照后才能改默认）  
- [x] 失败实验保留记录，避免重复踩坑  

---

## 12. Phase 10：自建数据与训练

### 目标

按作业建议，自建 SVG / 图文数据并训练或微调本地模型，争取更高分。

### 开发任务

1. 确定训练目标，三选一或并行小规模尝试：  
   - 微调扩散模型，使其更偏扁平矢量插画、更少文字  
   - 训练 / 微调 text-to-SVG 模型  
   - 训练栅格到 SVG 的转换或排序模型  
2. 数据来源优先级：  
   - 用当前生成器产出的高分图 / SVG 做自蒸馏  
   - 公开 SVG 数据集，过滤许可和内容  
   - 自建描述，再用本地生成器制作配对数据  
3. 数据过滤：去文字、去商标、去人物、控制复杂度，便于 10KB 内表达  
4. 训练脚本可断点续跑，产出放到 `weights/`  
5. 训练后模型必须仍能离线 `predict()`  
6. 与未训练基线在验证集上对比  

### 验收标准

- [x] 数据清单含来源、数量、过滤规则  
- [x] 训练可复现到同一配置（`scripts/train.py` 支持 dry-run 与断点续跑元数据）  
- [ ] 训练后模型通过 Phase 1 约束和 Phase 8 离线推理（训练入口已具备；完整微调与训后推理尚未在 GPU 上跑完）  
- [ ] 验证集代理分相对基线有记录；若未涨分，不替换提交默认模型（真实训练后对照尚未在 GPU 上跑完）  

### 测试用例

- T10-1：小数据过拟合冒烟，确认训练闭环  
- T10-2：训练后 15 条官方描述仍全部合法  
- T10-3：训练权重不会在推理时触发下载  

---

## 13. Phase 11：评分优化模块

### 目标

把面向最终指标的后处理做成可开关模块，用消融实验决定是否进入提交默认配置。

### 开发任务

1. 主生成路径与后处理解耦  
2. 实验项包括但不限于：OCR 幻觉抑制、画面文字抑制、审美装饰、候选排序特征  
3. 每项都测 VQA 代理分、OCR 分、审美分、字节占用  
4. 模块开启后仍必须通过 SVG 约束  
5. 默认提交配置只打开验证集上稳定正收益的项  

### 验收标准

- [x] 开关关闭时，输出等于主生成路径  
- [x] 开关打开时，有分项对比表（`scripts/ablation_report.py` 可开关 `ocr_guard` / `metric_opt`）  
- [x] 文档写明哪些后处理进入最终提交（默认仍关闭 `ocr_guard` / `metric_opt`，待真实 VQA 消融确认正收益后再打开）  

---

## 14. Phase 12：稳定化与交付

### 目标

把当前最佳方案收成可重复交付包。

### 开发任务

1. 固定随机种子、候选数、超时、默认后端  
2. 回归：15 条官方描述 + 自建验证集  
3. 整理 README、权重放置说明、提交步骤  
4. 清理临时文件，确认无密钥入库  
5. 记录最终方案相对 Phase 8 基线的分数变化  

### 验收标准

- [ ] PRD 第 11 节验收全部满足（仍缺 PaliGemma 2 10B 真实 VQA 全量对照，以及相对 Gemma starter 的验证集涨分记录）  
- [ ] 本地与 Notebook 两条交付路径都可用（本地路径可用；Kaggle Internet OFF 真实提交尚未完成）  
- [x] 最终评估报告可复查（本地代理报告与 `ablation_report.md` / `.json` 可复查；真实权重全量报告待 Kaggle GPU 产出）  

---

## 15. 风险管理

| 风险 | 影响 | 缓解 |
|------|------|------|
| 本机与 Kaggle 设备不一致 | 本地能跑、提交失败 | Phase 8 就做 Notebook 模拟提交；CUDA / MPS 分支分开测 |
| 模型太大或太慢 | 500 条超时 | 先保时间预算，再加候选数；准备快模型后端 |
| 只在 15 条上调参 | 隐藏类别掉分 | Phase 7 起以自建跨类别验证集为准 |
| 扩散图带字 | OCR 重罚 | 负向提示 + 出图后文字检测 + 评估单列 OCR |
| 矢量化后超过 10KB | 提交无效 | 排序截断 path，失败则回退 |
| 训练耗时长且不涨分 | 挤占提交准备时间 | 先完成 Phase 8；训练失败不替换基线 |
| 一次改太多模块 | 无法判断涨分来源 | 每阶段只验证一个主变量 |
| 仓库误提交密钥或权重 | 违规与体积问题 | `.gitignore` + 提交前扫描 |

---

## 16. 增量开发执行约定

1. 每次只实现一个 Phase，完成该 Phase 验收后再进入下一阶段。  
2. Phase 8 之前不把训练、评分后处理、多后端对照混进主路径。  
3. 任何新后端都必须先接入 `Model.predict()` 和 SVG 校验。  
4. 冲分改动必须附带验证集对比；没有对比就不替换默认提交方案。  
5. 推理代码保持离线；下载权重只放在单独的准备步骤。  

---

## 17. 当前进度与下一步

`dev` 上 Phase 0–8 的本地闭环已经落地并有单测覆盖：工程骨架、SVG 约束与渲染、`Model.predict()` / CLI、本地评估代理、扩散离线加载、OpenCV 轮廓转 SVG、多候选与超时回退、80 条自建验证集、Notebook 与 `scripts/mock_submit.py`。Phase 9 已接入 vtracer、类别提示和离线 LLM SVG 后端；FLUX.1-schnell 与 diffvg 仍未实现，不进入当前提交默认路径。Phase 10 已有配对数据脚本和可断点续跑的 `scripts/train.py`（含 dry-run）。Phase 11 的 `ocr_guard` / `metric_opt` 默认为关闭，打开后仍须通过 SVG 约束。Phase 12 补齐了消融矩阵脚本与 Kaggle 运行手册。

当前可提交相关用法：

- 本地模拟提交：`python scripts/mock_submit.py --backend template --candidates 2`。若环境中存在 `kaggle_evaluation`，脚本会优先调用 `kaggle_evaluation.test(Model)`；否则走与官方网关一致的本地循环（`Model()` → `predict(description)` → 校验 SVG → 写出 `id,svg`）。
- 提交 Notebook：`notebooks/submission.ipynb`。关闭互联网后，从挂载的 wheelhouse 执行 `pip install --no-index --find-links ...`，用 `PICGEN_SRC` / `PICGEN_WEIGHTS`（或 `/kaggle/input/...`）加载源码与权重，默认 `candidates=2`。缺权重时打印明确警告；设置 `STRICT_WEIGHTS = True` 或 `PICGEN_STRICT_WEIGHTS=1` 则直接失败。
- 开发机下载权重（需联网，推理代码不会调用）：
  - 扩散模型：`python scripts/download_weights.py --model sd-turbo`
  - 评估模型：`python scripts/download_weights.py --eval`  
    写入 `weights/clip-vit-large-patch14`、`weights/aesthetic/sac+logos+ava1-l14-linearMSE.pth`、`weights/paligemma2-10b-mix-448`，目录名与 `src/picgen/eval/` 读取路径一致。也可 `--eval-model clip|aesthetic|paligemma` 单独下载。
- 消融矩阵：`python scripts/ablation_report.py --configs default --datasets official,val --output outputs/eval/ablation_report.md`。失败或超时实验会保留精确错误原因。GPU 全量对照用 `--configs full --weights-dir ...`。
- Kaggle 步骤见 [KAGGLE_RUNBOOK.md](./KAGGLE_RUNBOOK.md)。16 GiB Mac 设置 `PICGEN_DISABLE_PALIGEMMA=1`，OCR / VQA 走代理分，CLIP 审美与 MPS 扩散仍可用。

仍需 Kaggle GPU 才能收口的事项：

1. 加载 PaliGemma 2 10B，对官方 15 条和验证集做真实 VQA / OCR + CLIP 审美全量对照，并用该结果决定是否替换提交默认后端与后处理开关。
2. 在 Internet OFF 的竞赛环境运行 `notebooks/submission.ipynb`，确认 gateway 写出合法 `submission.csv`。

在这两项完成前，提交默认保持可离线回退的基线：扩散权重可用时 `backend=auto` 走出图，否则模板后端；`ocr_guard` 与 `metric_opt` 保持关闭。
