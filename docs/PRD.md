# Picgen 产品需求文档（PRD）

| 字段 | 内容 |
|------|------|
| 产品名称 | Picgen |
| 文档版本 | v1.0 |
| 状态 | 需求已确认，实现前定稿 |
| 适用阶段 | 课程作业 / Kaggle Drawing with LLMs 复现与冲分 |
| 关联文档 | [DEVPLAN.md](./DEVPLAN.md) |
| 确认日期 | 2026-12-23 |

---

## 1. 背景

Kaggle 赛题 **Drawing with LLMs** 要求：给定一段英文图像描述，生成能把该描述画出来的 **SVG**（可缩放矢量图形）代码。SVG 用 XML 描述二维图形，放大缩小不会失真。

本次作业按真实 Kaggle 比赛流程进行：先熟悉官方示例代码，再构建数据集、搭建离线生成方案，并同时交付本地可运行模型与可提交的 Kaggle Notebook。

官方只公开了 **15 条训练描述**。要在隐藏测试集约 **500 条** 描述上取得更好分数，需要自建验证集，并允许自建 SVG / 文本数据集后训练或微调本地模型。

评分时容器 **不能联网**。因此推理阶段禁止调用任何大模型 API；允许使用本地离线加载的开源模型和自行训练的模型。

参考：

- 赛题页：https://www.kaggle.com/competitions/drawing-with-llms
- 第一名 writeup：https://www.kaggle.com/competitions/drawing-with-llms/writeups/new-team-name-1st-place-solution
- 官方 starter：https://www.kaggle.com/code/dster/drawing-with-llms-starter-notebook
- Gemma 2 starter：https://www.kaggle.com/code/ryanholbrook/drawing-with-llms-getting-started-with-gemma-2
- 评分实现：https://www.kaggle.com/code/metric/svg-image-fidelity
- SVG 约束：https://www.kaggle.com/code/metric/svg-constraints

---

## 2. 已确认决策

| ID | 事项 | 确认结果 |
|----|------|----------|
| D1 | 评分标准 | 作业评分优先按 **Kaggle 最终指标**（SVG Image Fidelity Score 最终版） |
| D2 | 网络与模型 | 推理与评分 **不联网**；**本地模型可用**；允许 **自建 SVG 数据集并训练模型** |
| D3 | 技术方案 | 第一名方案可作为目标基线：文本 → 扩散模型出图 → 轮廓提取 → SVG；同时允许探索更优方案 |
| D4 | 交付形态 | **本地 `Model.predict()`** 与 **Kaggle Notebook 提交** 两者都要 |
| D5 | 截止日期 / 算力 / 报告格式 | 暂时没有明确要求；计划按可增量交付设计，后续有通知再收紧 |

---

## 3. 产品定位

> 一个离线、可提交、可复现的文本生成 SVG 系统，按 Kaggle 最终指标打分。

- **是什么**：输入英文 description，输出合法 SVG 字符串的生成系统
- **核心用户**：完成本次作业的开发者本人；评分方使用隐藏测试集调用模型
- **主要场景**：本地调试与验证、Kaggle Package 提交、对 15 条公开样例和自建验证集做离线打分

---

## 4. 任务定义

### 4.1 输入输出

| 项 | 约定 |
|----|------|
| 输入 | 一条英文文本 `description` |
| 输出 | 一段完整 SVG 字符串 |
| 调用接口 | `class Model`，方法 `predict(description: str) -> str` |
| 失败兜底 | 超时、异常、非法 SVG 时返回一张合法的默认 SVG，保证单条不会把整次评分打崩 |

### 4.2 描述数据特征

测试集约 **500** 条描述，覆盖日常物品、场景等多个领域。

描述必须按以下分布理解：

- 题材为常见、通用对象
- **不含品牌名、商标、具体人名**
- 官方数据页写明：描述中 **不出现人物**，即使是泛指的人也没有
- 单条长度 **不超过 200 字符**，平均约 **50 字符**
- 约十几个类别

类别划分：

- **风景 / 抽象 / 时尚**（`landscapes` / `abstract` / `fashion`）同时出现在训练集、公开测试集、私有测试集
- 这三类合计占全部描述的 **一半以上**
- 其余类别只出现在公开测试集或私有测试集，两边互不重叠

官方公开文件：

| 文件 | 作用 |
|------|------|
| `train.csv` | 15 条样例描述，只覆盖风景、抽象、时尚 |
| `questions.parquet` | 给这 15 条描述配的 VQA 问题，每条 4 题 |
| `kaggle_evaluation/` | 本地模拟评分辅助包 |
| `kaggle_evaluation/test.csv` | 占位测试集；真正评分时替换为隐藏测试集 |

15 条官方训练描述：

| 类别 | 描述 |
|------|------|
| 风景 | a purple forest at dusk |
| 时尚 | gray wool coat with a faux fur collar |
| 风景 | a lighthouse overlooking the ocean |
| 时尚 | burgundy corduroy pants with patch pockets and silver buttons |
| 时尚 | orange corduroy overalls |
| 时尚 | a purple silk scarf with tassel trim |
| 风景 | a green lagoon under a cloudy sky |
| 抽象 | crimson rectangles forming a chaotic grid |
| 抽象 | purple pyramids spiraling around a bronze cone |
| 抽象 | magenta trapezoids layered on a transluscent silver sheet |
| 风景 | a snowy plain |
| 时尚 | black and white checkered pants |
| 风景 | a starlit night over snow-covered peaks |
| 抽象 | khaki triangles and azure crescents |
| 抽象 | a maroon dodecahedron interwoven with teal threads |

自建数据必须遵守同一描述规范，并额外覆盖公开测试可能出现、训练集没有的类别（物品、动物、工具、食物、交通工具、植物等）。

---

## 5. 运行与提交约束

### 5.1 官方提交约束

- 提交物是 Kaggle Package / Notebook 中的 `Model.predict()`
- 评分容器按 Notebook 的加速器和环境安装该包
- **评分时关闭互联网**
- CPU / GPU Notebook 运行时间均 **不超过 9 小时**
- 单条描述必须在 **5 分钟内** 返回 SVG
- 全部 SVG 必须在 **9 小时内** 生成完
- 公开且可自由使用的外部数据和预训练模型可以使用
- 模型权重、依赖、转换器必须能在离线环境加载

### 5.2 作业额外约束

- 推理阶段 **禁止调用大模型 API**（含 ChatGPT、Gemini、Claude、国内云端大模型等任何需联网的接口）
- **允许** 本地加载开源 LLM、扩散模型、向量化模型、评分代理模型
- **允许** 在开发阶段联网下载公开权重和公开数据；这些资源必须在提交前固化到本地或 Kaggle Dataset / Model
- **允许** 自建 SVG 数据集并训练 / 微调模型，作为冲分手段

### 5.3 时间预算（设计约束）

500 条、总时长 9 小时，平均每条约 **1 分钟出头**。产品默认按以下预算设计：

| 预算项 | 目标 |
|--------|------|
| 单条硬上限 | < 5 分钟 |
| 单条目标耗时 | ≤ 60 秒 |
| 全量目标耗时 | ≤ 8 小时，留出加载与异常余量 |
| 超时策略 | 到点返回当前最佳合法 SVG 或默认 SVG |

---

## 6. SVG 硬约束

每个输出 SVG 必须通过官方 `svg_constraints` 检查，否则该条无效。

1. 大小 **不超过 10,000 字节**（按 UTF-8 字节计）
2. 只能使用允许名单中的元素和属性
3. **禁止 CSS `style` 元素**
4. **禁止栅格图嵌入** 和外部资源引用
5. 属性值不能包含 `data:` 或 `;base64`
6. `href` 只能是以 `#` 开头的内部引用
7. XML 必须可解析；DTD、外部实体、脚本均不允许

允许的主要元素包括：`svg`、`g`、`defs`、`symbol`、`use`、`marker`、`pattern`、`linearGradient`、`radialGradient`、`stop`、`filter` 及部分滤镜子元素、`path`、`rect`、`circle`、`ellipse`、`line`、`polyline`、`polygon`。

允许名单中 **没有 `<text>` 和 `<image>`**。画面中如需出现字形，只能用路径绘制。

系统必须在返回前做约束清洗或校验：超限则压缩或回退，保证交给评分器的字符串始终合法。

---

## 7. 评分指标（Kaggle 最终版）

作业评分优先对齐 **SVG Image Fidelity Score** 最终版。早期 SigLIP 相似度指标不作为本项目验收标准。

评分流程：

1. 检查 SVG 约束
2. 用 `cairosvg` 将 SVG 转为 PNG
3. 对 PNG 做预处理，抑制噪声攻击，并强调整体构图忠实度
4. 用 **PaliGemma 2** 做 VQA：每条描述 4 道是/否题或选择题，检查图是否画出描述中的关键信息（TIFA 思路）
5. 用 PaliGemma 做 OCR：检测到的文字 **超过 4 个字符** 时，对该图施加指数惩罚；前 4 个字符用于缓冲 OCR 幻觉
6. VQA 分数 = OCR 惩罚 × TIFA/VQA 分数
7. 用 CLIP 审美模型计算 **Aesthetic Score**
8. 最终分为 VQA 分与审美分的调和平均，`β=2`，更偏向 VQA

本地评估要求：

- 复现或近似官方评分流水线
- 审美分、OCR 分应尽量接近官方实现
- 真实测试集 VQA 问题不可见，因此本地用公开 15 条的 `questions.parquet` + 自建 VQA 作为代理
- 预处理含随机性，本地分数允许小幅波动，但排序应稳定

产品要同时优化三件事：

- **忠实**：图能回答“是什么、什么颜色、什么位置、什么材质”
- **干净**：画面尽量不被 OCR 读出超过 4 个字符的文字
- **好看**：构图、配色、简洁度能拿到审美分

---

## 8. 功能需求

优先级：P0 = 必须交付；P1 = 冲分需要；P2 = 有余力再做。

### 8.1 推理接口与合法性

| ID | 需求 | 优先级 |
|----|------|--------|
| F-INF-01 | 提供 `Model.__init__` 与 `Model.predict(description) -> str` | P0 |
| F-INF-02 | 本地 CLI：对单条描述生成 SVG 并渲染预览 | P0 |
| F-INF-03 | 批量推理：读取 csv，写出每条 SVG 与耗时 | P0 |
| F-INF-04 | 返回前执行 SVG 约束校验 | P0 |
| F-INF-05 | 非法、超时、异常时回退到默认合法 SVG | P0 |
| F-INF-06 | 全程可在无网络环境完成推理 | P0 |
| F-INF-07 | 单条耗时、是否回退、SVG 字节数写入日志 | P0 |

### 8.2 官方基线复现

| ID | 需求 | 优先级 |
|----|------|--------|
| F-BASE-01 | 能跑通官方 starter 的 Package / `predict()` 形态 | P0 |
| F-BASE-02 | 能理解并本地复现 Gemma 2 starter 的离线 LLM 生成 SVG 路径 | P1 |
| F-BASE-03 | 将官方 15 条训练描述作为最小冒烟集 | P0 |

### 8.3 目标基线方案（第一名主路径）

| ID | 需求 | 优先级 |
|----|------|--------|
| F-GEN-01 | 本地扩散模型根据 description 生成栅格图 | P0 |
| F-GEN-02 | 提示词导向扁平、少色、硬边、无文字的矢量插画风格 | P0 |
| F-GEN-03 | 同一描述生成多张候选图 | P1 |
| F-GEN-04 | 颜色量化后提取轮廓 / 多边形 | P0 |
| F-GEN-05 | 将多边形写成压缩 SVG path，并控制在字节上限内 | P0 |
| F-GEN-06 | 候选图转 SVG 后，用本地代理分数选出提交结果 | P1 |
| F-GEN-07 | 生成图中若出现文字，需检测并削弱，降低 OCR 惩罚 | P1 |

第一名公开主路径作为目标基线：

`文本描述 → 扩散模型 → 颜色量化 / OpenCV 轮廓 → SVG`

允许并鼓励对比更优路径，例如 FLUX + vtracer、diffvg 优化、本地 LLM 直接出 SVG、自训练 text-to-SVG 模型。最终提交采用验证集上稳定更高的方案。

### 8.4 评分技巧模块

第一名方案还包含面向最终指标的后处理（OCR 诱饵、审美装饰、候选筛选等）。本项目将其定义为 **可开关模块**，默认与主生成路径分离：

| ID | 需求 | 优先级 |
|----|------|--------|
| F-MET-01 | 主生成路径可独立运行，不依赖评分技巧模块 | P0 |
| F-MET-02 | 评分技巧模块可开关，便于对比“纯生成分”和“冲分后分数” | P1 |
| F-MET-03 | 模块开启后仍必须满足 SVG 硬约束与 OCR 规则 | P1 |
| F-MET-04 | 文档记录该模块对 VQA / OCR / 审美分的影响 | P1 |

### 8.5 数据集与训练

| ID | 需求 | 优先级 |
|----|------|--------|
| F-DATA-01 | 整理官方 15 条描述与公开 VQA | P0 |
| F-DATA-02 | 自建验证描述集，遵守官方描述规范，并覆盖训练集外类别 | P0 |
| F-DATA-03 | 自建描述配套代理 VQA（每条 4 题，是/否或四选一） | P1 |
| F-DATA-04 | 可构建 description–SVG 或 description–image 训练数据 | P1 |
| F-DATA-05 | 训练数据来源、许可证、过滤规则可追溯 | P1 |
| F-DATA-06 | 支持用自建数据训练或微调本地模型 | P1 |
| F-DATA-07 | 训练集与验证集分离，禁止用验证描述直接当训练标签泄漏 | P0 |

### 8.6 本地评估

| ID | 需求 | 优先级 |
|----|------|--------|
| F-EVAL-01 | SVG → PNG 渲染 | P0 |
| F-EVAL-02 | 约束检查报告 | P0 |
| F-EVAL-03 | 近似官方的审美分 | P1 |
| F-EVAL-04 | 近似官方的 OCR 惩罚 | P1 |
| F-EVAL-05 | 基于公开 / 自建问题的 VQA 代理分 | P1 |
| F-EVAL-06 | 输出总分、分项、耗时、失败条数 | P0 |
| F-EVAL-07 | 评估过程可离线运行 | P0 |

### 8.7 Kaggle 提交

| ID | 需求 | 优先级 |
|----|------|--------|
| F-SUB-01 | 提供可 fork 的提交 Notebook | P0 |
| F-SUB-02 | Notebook 关闭互联网后仍能加载模型并完成 `predict()` | P0 |
| F-SUB-03 | 权重通过 Kaggle Model / Dataset 挂载，运行时不下载 | P0 |
| F-SUB-04 | 用 `kaggle_evaluation` 在占位测试集上完成本地模拟提交 | P0 |
| F-SUB-05 | 提交包声明依赖，避免评分环境缺库 | P0 |

---

## 9. 非功能需求

| ID | 需求 |
|----|------|
| NF-01 | 推理路径无网络请求 |
| NF-02 | 同一输入在固定随机种子下结果可复现；提交时可关闭非必要随机 |
| NF-03 | 模型加载失败、CUDA/MPS 不可用时有明确错误或 CPU 回退策略 |
| NF-04 | 日志不打印密钥；仓库不提交 API key、token、私有权重下载凭证 |
| NF-05 | 依赖版本可锁定，便于本地与 Kaggle 环境对齐 |
| NF-06 | 目录清晰，本地推理、评估、训练、提交相互独立 |

---

## 10. 方案范围

### 10.1 纳入范围

- 离线 text-to-SVG 推理系统
- 官方 starter 复现与接口对齐
- 扩散出图 + 矢量化基线
- 本地评估与验证集
- 自建数据与可选训练
- Kaggle Notebook / Package 提交
- 可开关的评分优化模块
- 更优方案对照实验

### 10.2 明确不做

- 推理时调用任何云端大模型 API
- 依赖评分时联网下载权重
- 把 PNG / JPEG 直接塞进 SVG
- 使用 `<text>`、`<image>`、外链、脚本
- 面向真人、品牌、商标的生成能力
- 完整复现 Kaggle 当年全部 1300+ 队伍方案

---

## 11. 验收标准

### 11.1 功能验收

1. 本地无网络环境下，对 15 条官方描述都能返回可被 `cairosvg` 渲染的 SVG。
2. 上述 SVG 全部通过 10,000 字节、允许名单、无外链、无栅格嵌入检查。
3. `predict()` 单条耗时不超过 5 分钟；批量 15 条可在本地跑完并给出耗时统计。
4. 异常描述、空描述、超长描述都会得到合法 SVG，进程不崩溃。
5. 本地评估能输出约束结果、渲染图和分项分数。
6. Kaggle 风格 Notebook 在关闭互联网后，能用占位测试集跑通模拟提交。

### 11.2 质量验收

1. 官方 15 条上，扩散 + 矢量化基线的图应能看出描述中的主体、主色和大致构图。
2. 自建验证集覆盖风景、抽象、时尚，以及至少 5 个训练集外类别。
3. 提交方案在验证集上的代理总分，高于“纯色块默认 SVG”和官方 Gemma starter 的本地复现结果。
4. 若启用训练或评分技巧模块，必须给出开关前后的分数对比。

### 11.3 交付验收

1. 仓库包含本地推理入口、评估入口、提交 Notebook。
2. README 写明离线安装、权重放置、本地推理、评估、提交步骤。
3. 文档与代码均不含 API key。

---

## 12. 风险与假设

| ID | 内容 | 应对 |
|----|------|------|
| R1 | 本机可能是 Apple Silicon，Kaggle 提交多为 T4 GPU | 本地以 MPS/CPU 调试；提交 Notebook 按 CUDA 路径打包 |
| R2 | 大模型权重体积大，Kaggle 磁盘和加载时间有限 | 优先小而快的扩散模型；权重提前做成 Dataset/Model |
| R3 | 9 小时内要跑完约 500 条 | 控制候选数量、推理步数、分辨率；预留超时回退 |
| R4 | 官方只给 15 条，验证容易过拟合 | 自建跨类别验证集，风景/抽象/时尚与其他类别分开看分 |
| R5 | OCR 容易把纹理误检成文字 | 生成阶段抑制文字和细碎纹理；评估时单独盯 OCR 分 |
| R6 | 扩散模型可能画出文字或写实照片 | 正向提示强调 flat vector，负向提示排除 text / photorealistic |
| R7 | 第一名后处理依赖特定预处理差异 | 作为可开关实验，主分仍建立在画面忠实度上 |
| R8 | 作业截止日期尚未公布 | 先交付可提交基线，再迭代冲分 |

假设：

- H1：作业最终按 Kaggle 最终指标给分；若老师另发评分脚本，以老师脚本为准并回写本文档。
- H2：开发机可以联网下载公开权重；提交与评分必须离线。
- H3：允许使用公开预训练扩散模型和本地 LLM。
- H4：没有明确报告模板前，以代码、README、本地评估结果作为主要交付。

---

## 13. 参考方案（用于选型，不作为唯一实现）

| 方案 | 要点 | 对本项目的意义 |
|------|------|----------------|
| 官方 Gemma starter | 本地 LLM 直接写 SVG | 接口与约束对齐的起点 |
| 第一名 | SSD-1B 出 64 张图，6 色量化，OpenCV 轮廓转 SVG，再按审美分筛选 | 目标基线 |
| 第三名 | FLUX 出图 + vtracer 转 SVG + diffvg 优化 | 更干净的生成路线，适合作为更优方案候选 |
| 第五名 | SDXL-turbo + vtracer | 速度快，适合时间预算紧张时 |
| 自训练 | 自建 SVG / 描述数据，微调扩散模型或 text-to-SVG 模型 | 作业明确鼓励的冲分路径 |

---

## 14. 交付清单

1. 本地可运行的 `Model.predict()`
2. 本地批量推理与评估脚本
3. 官方 15 条冒烟结果与自建验证集评估结果
4. 离线可提交的 Kaggle Notebook
5. README：环境、权重、运行、评估、提交
6. 本 PRD 与 DEVPLAN

---

## 15. 待后续补充

当前没有明确的作业截止日期、机器配置和书面报告格式。一旦课程方补充这些信息，更新本节并回写 DEVPLAN 的排期。
