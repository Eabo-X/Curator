# 预训练数据主流程与验证规范

本目录是个人 fork `Eabo-X/Curator` 的项目改造入口，其上游为 `neuralands/Curator`。目标是把 NVIDIA NeMo Curator 的处理组件，Marin 的去重、去污、聚类与追踪机制，以及 CLIMB 的配比搜索，组织成可追溯、可复验的预训练数据管线。

**v0.2 的正式 `run` 使用 NeMo `Pipeline`、原生执行器和 Stage 组合，当前接线到接入、清洗与合流。Linux 集成运行尚未验证；Marin 去重 Workflow、正式去污、评分模型、20 域及训练搜索仍待连接。** `plan` 展示实际边界，缺少 NeMo 时直接报错，不退回本地执行器。

v0.1 的 Python/Arrow 有界实现现为 `run-reference`，用于 CPU golden 对照。它通过的检查仅证明参考实现与追踪契约，不证明 NeMo 主流程已经跑通。`curator_pretrain` 是本项目的 recipe/adapter 命名空间，正式执行仍由 NeMo 承担。

正式 eval 集尚未提供。所有依赖它的去污索引、正式去污、质量策略效果验证、Proxy/CPT、Predictor 拟合和发布验收保持等待。文档里的验证步骤是后续必须完成的协议，不代表已经跑过。

## 阅读入口与状态

| 内容 | 位置 |
| --- | --- |
| 配置及 CLI | `configs/main.json`、`curator_pretrain/config.py`、`curator_pretrain/cli.py` |
| 身份、来源与 eval 契约 | `curator_pretrain/contracts.py` |
| 不可变快照、提交、校验、运行和尝试 | `curator_pretrain/artifacts.py`、`curator_pretrain/tracking.py` |
| Curator 分片写出与完整性提交协议 | `curator_pretrain/curator_stages.py`、`curator_pretrain/fragments.py` |
| 正式 NeMo Stage 编排 | `curator_pretrain/pipeline.py` |
| 来源字段、原始行定位和坏行适配 | `curator_pretrain/source_adapter.py`、`SourceNormalizationReader` |
| CPU 对照入口；不承担正式调度 | `curator_pretrain/reference_pipeline.py` |
| Marin 内核适配、政策及有界参考函数 | `curator_pretrain/dedup.py` |
| 已归属和注明修改的 Marin 核验内核 | `curator_pretrain/_vendor/marin_cluster.py`、`NOTICE.md` |
| 真实 Qwen token 加权 percentile 算法 | `curator_pretrain/quality.py` |
| 20 域 token 库存、初始候选与曝光约束 | `curator_pretrain/mix.py` |
| 新数据及组件的验证计划、阶段等待状态 | `curator_pretrain/validation.py` |

当前提交没有运行真实语料、模型训练或真实评测。临时验证脚本、测试数据、依赖环境和输出不放入仓库；仓库保留正式源码、配置、文档及归属声明。

## 1. 已确认的要求

1. 主体固定为四阶段：**接入归一化 → 清洗、去重、去污染 → 质量评分与 percentile 分桶 → Data Mix**。新增数据必须完整经过前三阶段。
2. Dedup、Decontamination 的算法和政策以 Marin `e19b29901a8da95c5898d38973448ecf61509fa2` 为参考；匹配视图、截断和比较限制分别记录。
3. 质量暂用 Nemotron-CC 或 CLIMB。Marin 的质量校准和绝对分桶不属于当前主线。
4. Domain 参考 Marin 的 spherical K-means、余弦距离及 average-linkage，合并为 **20 个语义域**。CLIMB 的 Ward 合并不作为替代。
5. 训练分词、长度档、库存和有效 token 预算使用同一固定版本的 Qwen tokenizer。评分或 embedding 模型内部 tokenizer 与其 checkpoint 配套。
6. Data Mix 保持 CLIMB 四步结构：候选采样 → Proxy Training → Evaluation → Predictor/Selection。候选迭代回到训练与评测。
7. 方法验证是并行支线。已有主线继续使用已发布 recipe/Pool；通过验证后发布新版本，不覆盖历史数据。
8. 原始字节、每个逻辑操作的完整结果、排除记录和失败尝试均保留。相同配方主动重跑也创建新运行和独立物化结果。
9. 正式 eval 清单由项目提供；不自动使用 Marin、CLIMB 示例评测集填补缺失。

参考 Curator 基线为 `5a781387ff6b9b4644da3e42168cee2240bc0a42`。变更代码时更新实际提交和源码快照，不把参考提交当作当前运行版本。

## 2. 安装与当前可运行入口

正式 `run` 需要已有的 Linux NeMo/Ray 环境，并检查 NeMo 与本 recipe 来自同一 fork checkout。`plan`、追踪查询及显式 `run-reference` 可在不导入 NeMo 的 CPU 环境使用；不会将参考执行当成原生执行。

本 recipe 使用 Python 3.12/3.13；上游允许的 Python 3.11 环境不能直接安装本 recipe。生产执行使用当前 Git checkout 的 editable 安装，以便保存实际源码、提交和补丁；普通 wheel 安装不支持启动协调器。项目依赖的 PyArrow 固定在 `>=23,<24`，与 Curator 的 RAPIDS 上限一致；不要为了安装 recipe 升级到 PyArrow 24 或更高版本。

先按根仓库安装说明准备现有 Linux 环境、安装当前 fork 的 NeMo，再安装本目录。这里不重新实现安装器或执行器：

```bash
python -m pip install -e recipes/pretrain
python -m curator_pretrain plan --config recipes/pretrain/configs/main.json
python -m curator_pretrain validation-plan --kind quality_classifier
python -m curator_pretrain validation-plan --kind new_data
```

安装前遵守仓库 `AGENTS.md` 的环境规则。开发验证使用仓库外的临时环境，结束后清理；生产数据、模型、checkpoint 和验证输出也存放在源码仓库外。

若用 `uv sync` 管理上游环境，先完成 sync，再安装此独立 recipe；重新 sync 可能移除这个未登记在根 lockfile 中的附加包，届时需重新安装。已按根 `uv.lock` 准备好依赖时，可用 `python -m pip install --no-deps -e recipes/pretrain`，保留现有依赖版本。

复制 `configs/main.json` 到工作配置目录，替换来源、实际文件、来源 revision 和存储根目录。`/mnt/shared/public/pretrain-data` 目前只是候选挂载路径，使用前确认实际挂载及读写语义。未知 revision 用 `null` 明确保留，不编造版本。

来源文件、tracking root 和 Eval Manifest 的相对路径均以配置文件所在目录解析，与启动目录无关。未知顶层或分区配置键、重复物理文件、无效类型和非正整数的有界容量均拒绝；尚待实现的质量/域/训练配置只用于计划，不会因字段存在就触发执行。

```bash
python -m curator_pretrain run --config /path/to/main.json --until normalize
python -m curator_pretrain run --config /path/to/main.json --until clean
python -m curator_pretrain inspect --root /path/to/tracking_root --artifact-id artifact_...
python -m curator_pretrain trace --root /path/to/tracking_root --artifact-id artifact_... --record-id record_hash
python -m curator_pretrain compare --root /path/to/tracking_root --left artifact_... --right artifact_...
python -m curator_pretrain run --config /path/to/main.json --until clean --resume-run-id run_...
```

`run` 每次默认新建运行。`--resume-run-id` 只用于同一次逻辑运行的失败恢复或继续执行：输入、配置、代码和依赖不一致时拒绝恢复。已提交快照仅验证读取，未完成应用产生新 attempt，旧尝试保留。

`execution.backend` 选择原生 `xenna`（默认）或 `ray_data`，`executor_config` 直接传给对应 NeMo 执行器。`RayClient` 管理连接；已有 `RAY_ADDRESS` 时复用集群。所有 worker 必须安装同一 fork 与 recipe。执行模式、实际源码和 NeMo/Ray/Xenna/pandas 等依赖版本进入运行记录；参考与原生运行不能混用恢复。

**当前正式入口只允许 `normalize` / `clean`，不会运行有界 Python 去重作为下一步。** 清洗后输出 `marin_workflow_integration_pending`、`eligible_for_training=false`。缺失的正式 Workflow 不能通过更换默认算法绕过。

仅作算法对照的 CPU 参考命令：

```bash
python -m curator_pretrain run-reference --config /path/to/main.json --until exact
python -m curator_pretrain run-reference --config /path/to/main.json --until verify
```

参考命令中的 `verify` 也要求固定 Marin 源码所对应的 `dupekit` 原生后端。该源码声明的 companion wheel 不能假设已发布到公共 PyPI，因此本项目不声明一个无法解析的原生 extra，也不自动安装近似替代包。准备后端遵循固定 Marin checkout 的 `lib/dupekit/README.md` 与 `scripts/rust_mode.py`，在其支持的 Linux 构建环境完成；本适配器先检查该提交的 ASCII/Unicode MinHash 和 CleanText golden vectors，再调用真实内核。

当前追踪协调器仍默认限制 5000 条、64 MiB 输入，记录上限最多 100000。NeMo 承担分片执行，但现有去重参考和追踪唯一性索引仍使用有界内存结构；不能靠提高参数宣称 TB 级可用。union-find 仅留在参考入口。生产大簇拆分、分布式 CC、追踪 join、峰值内存和共享盘故障测试待完成。

## 3. Main pipeline

![Main pipeline：四阶段主流程、并行清洗方法验收与共享 SSD 产物追踪](assets/main-pipeline.png)

原图保留 3840 × 4576 分辨率，可点击查看。图中的 Olmix 增量扩展暂不纳入当前范围；阶段②的去重、去污以本文固定的 Marin 标准为准；所有依赖正式 eval 集的步骤保持 `eval_pending`，等待评测集提供后执行。

箭头表示逻辑依赖。检测属性固定到明确的输入快照，逐步保留；最终决定合并全部标记和政策。`dedup_preview` 只来自参考入口，不属于原生主流程的完成证据。两种入口在完成正式去污与验收前均不得作为训练 Pool 发布。

### 复用边界与当前接线

| 部分 | 正式主线如何复用 | 项目层增加什么 |
| --- | --- | --- |
| 调度和任务 | `Pipeline.run`、`RayClient`、`XennaExecutor` / `RayDataExecutor`、`FileGroupTask` / `DocumentBatch` | 逻辑操作的快照事务；不自建线程池或调度器 |
| 分片和读取 | `FilePartitioningStage`、`BaseFileReader`、`ParquetReaderStage` | 原始行定位、统一字段、坏行通道 |
| 清洗和筛选 | `Modify` → `Score` → `Modify`；`Filter` 正向/反向两路 | Marin 空白规则这个小型 `DocumentModifier`、决定记录和 rejected 留存 |
| Parquet 写出 | `TrackedParquetShardWriter` 委托 `ParquetWriter.write_data` | 独立 attempt 路径、receipt、校验和与提交 |
| Marin 去重/去污 | 需要在 NeMo Stage/Workflow 上接入固定 Marin 内核；尚未接通 | XXH3/代表选择、MinHash 兼容、包含率核验、来源政策与证据 |
| 质量与分词 | 使用现有分类器、`Score`/`Filter`、`MegatronTokenizerWriter`；待接线 | 固定 Qwen 库存和 percentile policy、追踪与准入 |
| 域与配比 | 复用 embedding 与 CLIMB Step 5–8；Marin 聚类适配待接 | 20 域映射、库存/曝光约束、实验快照与验证门槛 |

原生 `ExactDeduplicationWorkflow` 当前使用 MD5 和其自身代表选择规则；原生 fuzzy 的签名实现也不能假设与固定 Marin golden vectors 相同。因此不直接替换你要求的 Marin 标准。应复用 NeMo 的执行、分片、IO 和合适的 shuffle 基础，只扩展经过验证的算法差异；本地参考算法不再充当正式实现。

### 3.1 阶段一：接入与归一化

| 操作 | 现成能力 | 项目实现与规则 |
| --- | --- | --- |
| CC 下载和正文提取 | Curator `CommonCrawlDownloadExtractStage` | 生产适配入口待接；按来源保存 WARC/URL/快照，原始字节不改写 |
| 已有数据读取 | NeMo `BaseFileReader` / `ParquetReaderStage` | 已接入 `SourceNormalizationReader`；在 NeMo reader 生命周期中完成来源适配，Linux 运行待验证 |
| 字段映射 | Reader 基础能力 | 映射 `text_field`、`id_field`；原始字段完整保存到源快照与 `source_payload_json` |
| 业务记录身份 | 本项目实现 | 同内容的不同来源/不同行仍有不同 `trace_record_id`；内容 ID 单独存放 |
| 语言、类型 | Curator 有语言识别组件 | 当前读取来源显式配置；自动语言识别、领域专用 Adapter 待接 |

JSONL 定位保留文件次序、原始行号和字节偏移；Parquet 定位保留 row group 和组内行号。无法解析、非对象、缺少正文，或正文/原始 ID 含不可编码 Unicode 的记录进入独立错误通道，不能静默丢弃。原始字段在 `source_payload_json` 中以可逆 JSON 转义保存，元数据中的异常转义不会中断其他合法记录；原始文件字节始终完整保留。

通用 `JsonlReader` 没有本项目的逐坏行输出和字节定位契约，所以 JSONL 入口扩展 `BaseFileReader`，保留必要的逐行适配；不是另写通用读取框架。Parquet 的正文读取委托原生 `ParquetReaderStage`，项目仅补 row-group 定位。后续逻辑操作读取已封存分片时直接使用原生 Reader。

### 3.2 阶段二：清洗、Marin 去重和去污

| 环节 | 基线规则 | 当前状态 |
| --- | --- | --- |
| 清洗 | 超过 128 字符的连续空白截为原串前 128 字符，更新内容 ID；排除空正文 | NeMo `Modify` / `Score` / `Filter` 已接线，Linux 运行待验；领域原生规则待逐项配置验收 |
| 全局精确标记 | XXH3-128 正文 ID；来源名称、分片、行顺序选代表 | 仅有 CPU 对照；正式 NeMo Workflow 适配待接 |
| 模糊特征 | 先截前 500000 字符，再 CleanText；字符 5-gram；286 permutations、26 bands、每 band 11 行、seed 42 | Marin 后端包装与 golden 检查已有；NeMo 分布式接线待完成 |
| 候选图 | LSH 碰撞形成候选，CC 本身不删除记录 | union-find 仅供有界参考；正式分布式 CC 待接 |
| 文本核验 | casefold 后不同 word 3-gram；成员 containment≥0.75；长度优先，已删除成员不再作代表 | Marin 内核已有归属与包装；NeMo 分片/大簇路径待接 |
| 去污 | 空行分段、空白词 13-gram、Bloom、普通 overlap≥0.5 且至少两个不同命中特征 | 接口与等待状态已定义；执行器尚未迁入，正式 eval 未提供 |
| 最终筛选 | 合并 exact/fuzzy/contaminated 与来源政策 | 参考入口可生成去重预览；正式去污后筛选待接 |

不能把字符 5-gram、word 3-gram、word 13-gram 替换为统一 Qwen BPE 特征。模糊核验的 0.75 是非对称成员包含率，不是 Jaccard。Jaccard、distinct novel words、实际比较次数另作证据保存。

固定源有 16 个模糊豁免 source key，见 `FUZZY_EXEMPT_SOURCES`，必须精确匹配。它们仍参加候选及核验，最终政策允许保留；原始重复标记继续保留。精确重复与污染记录不受该模糊豁免保护。`level=L3`、来源名字包含 synthetic 或某个内容类型均不自动产生豁免。

去污迁入必须同时带入：短记录与单特征例外、公共特征的本地及跨来源 DF 排除、评测字段提取、实际共享片段证据、sealed manifest 校验和最终 `contaminated` 标记。不能用 `max_overlap` 单独重建最终判定。公共特征从分子和分母同时排除。

500000 字符签名前缀、8 Mi 字符核验前缀、256 条小簇边界、32 个探查与候选、512 posting 限制，以及生产大簇/缓冲切分都影响覆盖率。必须记录实际限制。无空白语言、长段稀释、翻译改写和窗口布局属于待验证边界，不声称已被参考算法完整解决。

### 3.3 阶段三：质量评分与 percentile 分桶

基线保留两种评分 profile：Nemotron-CC ensemble 或 CLIMB FastText。每轮显式选择并冻结模型和字段；不同 profile 不共享未经验证的阈值。

已有源码入口是 Curator `FineWebNemotronEduClassifier`、`FineWebMixtralEduClassifier`、`FastTextQualityFilter` 和 CLIMB `3_prune.py` 的打分部分。CC 完整配方位于 NVIDIA-NeMo/Nemotron 的 `step_3-quality_classification.py`，不在本目录伪装成已迁入的模型执行器。

本项目已经实现 `fit_percentiles`、`PercentilePolicy`、`assign_buckets`、`ensemble_max_buckets`。它们是可验证的计算内核；正式模型推理、跟踪 Writer、Qwen 计数接线仍待集成，并须消费已完成去污的产物。

规则：

- CC 参考代码中名为 token_length 的字节长度须替换为真实 Qwen token 数；不能用文档数或字节数替代预算。
- 阈值绑定固定参考 Pool、评分 profile、Qwen tokenizer revision 和 percentile 列表。新增来源使用固定阈值，不在每个来源独立重算。
- 保存原始分数、桶号、缺失/错误情况和各桶真实 token 库存。离散分数和 ensemble 可产生空桶或不等大小桶，不能强行按行号凑比例。
- 评分、分桶和过滤分别留存；修改模型、阈值、标签或人工修订产生新结果。
- 内部模型 tokenizer 与 checkpoint 配套；训练计数统一 Qwen。若换模型，需要重新验证适用语种和领域。

### 3.4 阶段四：20 域与 CLIMB Data Mix

域准备只是一条输入准备流程：embedding → spherical K-means → cosine average-linkage → 20 域固定映射 → Qwen `.bin/.idx`。算法复用 Marin 的训练/分配代码；Curator 已有 embedding 和 Megatron writer。分布式封装、固定模型及逐文档 token 映射待接。

搜索主体固定四步：

1. **Mixture sampling**：按真实 token 库存生成候选；本项目已有 20 域库存校验、Dirichlet 初始提案和曝光限制。
2. **Proxy training**：复用 CLIMB `6_train.sh` 的训练入口，适配 Qwen 架构、checkpoint、tokenizer 和有效 token 停止条件。
3. **Evaluation**：复用 `7_evaluate.sh` 的框架，使用项目最终评测清单和固定提示/评分器；去掉示例三项英文指标绑定。
4. **Predictor / selection**：复用 `8_predict.py` 的 LightGBM 结构，接入本项目指标，保留 predictor holdout、候选约束检查和真实复训。

当前库存及初始提案是库函数；训练器、评测器、Predictor 的项目驱动和正式训练包发布尚未接入，CLI 不会启动它们。`initial_mixtures` 是 CLIMB 思路的项目适配，不宣称与原脚本逐位相同的 RNG 序列。

训练分组固定 Base 和初始化方式。当前方案使用 Qwen3.5-0.8B-Base 做 CPT Proxy；实际 checkpoint 和 revision 必须由运行环境提供。from-scratch 实验单独成组，不与 CPT 结果一起拟合。入围方案再按同预算放大到目标 Qwen3.5-35B-A3B-Base，支持性和实际路径均需先核对。

20 个语义域、来源、语言、质量桶、长度档是不同维度。比较来源比例时冻结长度分布；比较长样本比例时冻结来源份额。实际曝光为 `预算 × 域权重 / 域可用 Qwen tokens`，记录计划和实际值，每个实际训练 token 只记一次来源。packing 同时保留训练序列区间映射。

## 4. L1 / L2 / L3 数据标签

| level | 含义 | 使用约束 |
| --- | --- | --- |
| L1 | 原始 raw data | 原始快照不改写；仅字段映射的初始结果仍可标 L1 |
| L2 | cleaned data | 清洗后的层级；去污与验收状态独立记录 |
| L3 | 高质量 synthetic / long_context / reasoning / agentic | 有明确专项类型及升级依据；不因高 percentile 自动升级 |

`level` 与 `data_types` 是产物和逐记录的正式元数据。类型可多选。原始来源自称 L3 时保留 `upstream_level`，首次接入仍保存本地 L1 原始快照并执行完整①②③。当前主流程产生 L1/L2；L3 发布需要独立通过的升级/专项配方，尚无自动升级入口。

L3 不代表评测已通过，也不产生去重豁免。混合训练包保留每个组件的 level 和 token 占比，不把混合包全部强行标成 L3。

## 5. 新数据验证路线

新增来源和新增清洗方法分开建实验，均是主线之外的验证支线：

```text
新增来源 → ①②③完整处理 → 候选产物
  → 来源/语种/长度/质量/重复度审计
  → 同 Base、同有效 token 的加入数据 A/B
  → 换 seed 复验 → 入池报告 → 新 Pool 快照

同一原始快照 → A旧方法 / B新方法
  → 两边各自走相同去重、去污、质量策略
  → 固定背景与注入比例的配对 Proxy/CPT
  → 换 seed 复验 → 新 recipe / 数据版本
```

新数据加入实验可从原规划的 A=100% baseline、B=80% baseline+20% candidate 开始。20% 是实验配置，不是写死在主流程的质量标准；baseline 内部相对权重、语言、长度和其他控制量均冻结。候选数据依照来源×长度统计，避免重复归属。

每份验证报告保存实验类型、基线/候选 artifact、代码及参数、Base 与 tokenizer revision、有效 token、背景 Mixture、seed、Eval Manifest、分项指标、逐题配对结果、置信区间及通过/拒绝/待定原因。阈值、指标方向和退化容差必须在训练前登记。

只有待办计划的 CLI：

```bash
python -m curator_pretrain validation-plan --kind new_data
python -m curator_pretrain validation-plan --kind cleaning
```

输出 `promotion_allowed=false`，各检查 `not_run`；缺 eval 时输出 `eval_pending`。此命令不执行训练、不生成通过证据、不发布候选 Pool。目前没有绕过验收的 promote 命令。

## 6. 任意组件的验证流程

组件包括 Adapter、清洗规则、Dedup、Decontam、quality classifier、聚类、tokenizer、data mix structure、追踪层。每次修改先定义可复现的单一变更和预期行为，再依次通过以下门槛：

| 门槛 | 内容 | 必须留下的证据 |
| --- | --- | --- |
| 契约与边界 | 输入输出字段、异常、空结果、必需追踪列 | schema、逐条结果、错误和排除原因 |
| 算法对照 | 固定参考版本的 golden cases；一次只改一个维度 | 参考与候选身份、差异记录、参数 |
| 管线集成 | 多来源、重分片、重启读取、父子映射 | 完整快照、manifest、校验和、追踪覆盖 |
| 机制质量审计 | 分来源、语种、类型、长度、模板强度的误删/漏检 | 标注规则、实际样本、分层指标和命中证据 |
| 配对 Proxy/CPT | 固定 Base、预算、背景和评测协议 | 分项得失、配对统计、有效 token 及训练配置 |
| 复验与放大 | 换 seed、入围配方实训、目标规模确认 | 独立重复运行及最终验收报告 |
| 发布 | 校验所有输入、模型、政策与结果版本 | 新 recipe、产物/Pool/训练包 manifest；旧版本保持只读 |

不是所有基础设施组件都需要模型效果实验。追踪层重点是完整性、失败恢复、并发提交和不可变性；改变训练数据或配方行为的组件必须做效果验证。所有需要正式 eval 的门槛当前等待，不使用占位指标。

### Quality classifier 专项

1. 固定模型文件、revision、内部 tokenizer、窗口、截断、batch size 和原始输出字段；检查 NaN、异常和缺分。
2. 按语种、Web/Code/Math/Reasoning/Agentic、长度与模板强度审查评分；英文模型不能默认视为多语言通用质量模型。
3. 固定参考 Pool，以真实 Qwen token 权重拟合 percentile；验证并列分数、极端分布、空桶和新增来源使用旧阈值。
4. 比较原评分策略和候选策略，固定数据版本、背景、有效 token 和训练配置。报告所有共用指标及专项指标，收益与退化分别展示。
5. 换 seed 复验，入围后放大；模型换版、融合方式或桶采样规则变化都生成新实验和新产物。

### Data mix structure 专项

1. 冻结已完成去污和评分的同一 Pool、20 域映射、Qwen tokenizer 和 token 库存。
2. 验证非负且和为一的权重、来源/长度控制、曝光限制；拟合后提案同样重新检查。
3. 所有 Proxy 固定模型结构、初始化 checkpoint、训练预算及评测协议；不能用时间上限代替同 token 比较。
4. Predictor 在独立 holdout 上检查预测误差和排序，不只报告训练拟合分数；搜索使用的评测与最终验收题分开管理。
5. 最优预测配方必须实际训练，与已测基线比较；换 seed 再放大。新增/改变域划分、embedding、质量采样或长度配额，视为结构变化重新验证。

### Dedup / Decontam 专项

Dedup 覆盖跨来源同正文、A-B/B-C 传递簇、containment 0.75 边界、低 Jaccard 包含关系、代表已删除、等长平局、候选限制、长文独特尾部、空属性与稀疏属性、16 source key 豁免。

Decontam 待 eval 到位后覆盖真实题目注入、空行/换行/填充、短记录与单特征例外、公共 DF、数学模板/许可证/公共代码/阅读背景等困难阴性。报告逐机制 precision/recall 和真实重合片段，不用高删除率证明效果。

新增多语言特征、滑动窗口恢复、按单 eval 条目覆盖率等属于新算法版本，经过独立验证后才允许切换；不混入参考基线。

## 7. 数据追踪、结果保留与恢复

```text
tracking_root/
  sources/<source_slug>/<artifact_id>/raw/    原始实际字节
  artifacts/<artifact_id>/
    data/                                   本次完整主结果
    attributes/                             分数、标签、检测属性
    rejected/                               完整排除记录
    errors/                                 完整错误记录或原始字节引用
    decisions/                              逐条决定及原因
    lineage/                                输入输出关系
    manifest.json
    files.jsonl
    _SUCCESS
  catalog/<artifact_id>.json                 固定身份到结果地址
  runs/<pipeline_run_id>/                    配置、源码快照、事件和各 attempt
  checkpoints/<pipeline_run_id>/             独立的恢复命名空间
```

身份职责：`pipeline_run_id` 是主动启动一次管线；`application_id` 是一次逻辑操作；`attempt_id` 是失败/恢复尝试；`artifact_id` 是不可变结果；`recipe_fingerprint` 表示输入内容与配方。相同配方主动重跑可以有相同指纹，但有不同运行和物化产物。

业务记录使用 `trace_record_id`、`trace_source_snapshot_id`、`trace_source_id`、原始行定位和 `trace_content_hash`；Curator 内部 `task_id` 由框架管理。Marin 正文 id、Marin 标准化 source_id 和项目 source_id 不混用。

当前处理包括一对一改写、合流及去重预览的逐记录关系。未来 Split/Merge/packing 必须显式输出多行边，含全部输入 artifact/record、输出 artifact/record、顺序和字符/token 区间；不得因存在通用 Writer 就声称这类 Stage 已支持。

原始 `.provenance.json` 说明从哪里获取；`manifest.json` 说明怎样处理。文件 SHA-256、正文 XXH3、来源快照和配方指纹各有职责。manifest 保存父产物的固定身份与校验值，模型、tokenizer、Eval Manifest、聚类映射和政策版本同样固定。

每个逻辑操作完整物化。成功结果先完成分片、schema、计数和校验，再以同文件系统 rename 发布目录；`_SUCCESS` 绑定 manifest 与文件清单校验值，读取时验证。对象存储尚不支持此提交协议，不能把目录 rename 当作对象存储原子提交。共享文件系统的多机故障语义需在实际挂载上验证。

失败尝试保留，不清理部分输出；同一应用只产生一个权威成功产物。已成功应用再次主动执行创建新应用。显式引用历史结果是单独事件，不伪装成重新执行。当前 resume 验证已完成产物后复用，失败应用从新 attempt 完整重做；分片级断点续写尚未实现。

### 接入 Curator 的 Writer

`TrackedParquetShardWriter` 是 `ProcessingStage[DocumentBatch, FileGroupTask]`，实际调用 NeMo `ParquetWriter.write_data` 完成格式写出，项目只补 attempt 路径、保护列及 receipt。每个 worker 产生独立 Parquet 和 `project_fragment_receipt`，不发布正式 artifact，也不修改框架 task_id。

协调器用原生 `FilePartitioningStage` 预先得到完整任务清单，并登记 `project_partition_id`。receipt 的历史字段 `task_id` 绑定这个项目分片键；`framework_task_id` 单独保留实际 NeMo ID。两者职责分开，避免根据运行后返回的任务猜测完整性。

正式编排已把 Writer 接在归一化、清洗改写、非空标记、保留/拒绝及合流操作出口；每个逻辑操作独立封存。协调器使用 `adopt_fragments(snapshot, receipts, expected_task_ids)` 收集结果，再调用 `snapshot.commit(...)`。丢分片、重复分片键、跨 attempt、跨分片重复业务 ID、不存在的父记录、错误输入及文件校验不符都拒绝提交。清洗决定在原生 `Filter` 之前留存，拒绝路使用同一 `Filter(invert=True)`。

正文快照保留所有记录中出现的字段，缺失可选值写为 null；核心文本/来源列使用固定 Arrow 类型，避免某个来源全为 null 时产生不兼容的 null schema。受保护追踪列必须为非空字符串，level 必须在 L1/L2/L3 中。普通透传核验父 `data` 中已有业务 ID；归一化单独使用 `source_normalization=True`，校验原始快照、来源、文件定位和从定位计算的 ID，再写 `raw_record` 关系。分裂或新生成 ID 仍需对应 Stage 明确输出 lineage。父记录/输出唯一性核验目前使用有界内存集合，海量执行需换分片 join 后验收。

接口与 NeMo 组合已写入源码；Linux Ray/Xenna 的实际运行仍待集成验证。过滤、去重、Split/Merge 的决定与多父关系必须在相应 Stage 明确采集，Writer 不推断业务关系。

## 8. Eval 等待与接入规则

`eval_manifest=null` 是正式等待状态。`require_eval` 拒绝缺失、未 sealed、空文件清单、版本缺失、文件越界和 SHA-256 不匹配。正式 manifest 由实际评测材料准备后生成，至少含：

- `status=sealed`、固定 `eval_suite_id` 与 revision；
- 相对文件地址、实际 SHA-256、每份材料 revision 和 extraction_policy_version；
- 后续正式执行器还必须验证记录数、eval ID、提取字段、段落/特征策略和公共集合版本。

现阶段即使提供一个合法 manifest，`plan` 仍显示去污执行器 `integration_pending`，不会自动把未迁入的下游视为可运行。

允许继续接入、清洗、Dedup、追踪和不依赖正式 eval 的算法边界检查。正式去污、质量/配方效果验证、Proxy/CPT 和发布等待用户提供实际清单及 Linux 训练环境。

## 9. 后续实施顺序与贡献规则

1. 在 Linux 当前 fork 环境验证原生 ingest/clean 组合、空分片、错误通道、重试及实际共享挂载；当前接线未完成该运行验证。
2. 将固定 Marin 去重与去污适配成 NeMo Stage/Workflow，复用底层分片、IO、执行和适合的 shuffle；参考入口只作对照。去污保持 eval 等待。
3. 适配 Nemotron-CC/CLIMB 模型执行器和固定 Qwen token 计数，连接已完成去污的产物。
4. 迁入 Marin 20 域训练/分配，连接 Curator Qwen `.bin/.idx` 与逐文档映射。
5. 在 eval 和训练配置到位后，接入 CLIMB Proxy、评测、Predictor、验收及训练包发布。

每次改变检测、清洗、标签、阈值、模型、tokenizer、域映射、采样或政策都新建版本。提交说明修改位置、行为变化、实际验证和仍未支持的执行器。测试脚本、测试数据、临时环境和运行输出保留在仓库外；验证后按约定清理，正式验收报告存入资产目录。

新增组件先列出可复用的 NeMo 类或现有 recipe。只有来源契约、算法标准或审计语义不满足时，才增加薄适配/扩展 Stage，并说明差异。不能因为本机没有 Linux/CUDA 就用另一个执行器代替正式路径；应保留待验证状态。不得把自写的 Reader/Writer、模型推理循环、任务调度或通用去重算法包装成“复用 NeMo”。

## 10. 本次改造验证记录

以下 29 项及 42 项是 v0.1 CPU 参考实现的历史记录；v0.2 已将它显式隔离为 `run-reference`。它们不构成 NeMo 原生执行、Marin 分布式适配或 GPU 集成通过的证据。

2026-11-28 的临时 CPU 检查共 29 项通过，覆盖真实 JSONL/Parquet、原始行位置、历史不可覆盖、主动重跑与恢复、失败尝试、同应用并发提交、分片遗漏/重复/篡改、逐条回溯、Marin 包含率及来源豁免、Qwen token 权重分桶、20 域权重/曝光、eval 等待及 sealed manifest 字节校验。CLI 的 plan 与 validation-plan 输出检查通过，仓库提交前 hooks 通过。

这些检查使用临时构造的数据，不是正式评测。临时脚本、输入、结果、依赖和缓存按要求保留在仓库外并在检查结束后清理；未向仓库添加测试文件。Linux/Ray/Xenna 实际 Stage 执行、实际共享挂载、原生 MinHash 后端及模型/GPU/正式 eval 均未完成验证。缺少原生后端的拒绝行为已检查，不能据此宣称 MinHash golden vectors 已运行通过。

### 兼容性复查（2026-11-28）

本轮另有 42 项临时 CPU 检查通过，覆盖复现用例以及真实 JSONL/Parquet 多来源接入、异常 Unicode 隔离、清洗、精确标记、回溯、重跑/恢复、有效分片与空分片、篡改拒绝、质量内核、20 域候选和 eval 等待。已修复以下接口边界：

| 问题 | 修复后的行为 |
| --- | --- |
| recipe 的 PyArrow 没有上限，可能升级到 Curator RAPIDS 不支持的版本 | 对齐 `>=23,<24`；保留独立安装及 Python 3.12/3.13 要求 |
| 从第一行推断表结构会丢掉后续记录才出现的字段；全 null 来源列类型不稳定 | 对全部记录取字段并集，核心列固定 Arrow 类型，验证非空追踪列 |
| JSON 中的非法 Unicode 转义会中断整次接入 | 正文/ID 异常逐记录隔离，其余原始字段可逆转义保存 |
| 任务 ID 不重复仍可能重复发布同一业务记录，或生成不存在的父记录关系 | 收集器检查跨分片业务 ID 唯一性和父输入中的 ID 存在性；文本 Writer 必须保留正文 |
| 相对路径受启动目录影响，部分分区参数拼错或类型错误未被拒绝 | 路径固定到配置目录；未知参数、无效容量与 MinHash 原生整数参数明确报错 |
| 质量分桶可接受矩阵分数或非整数桶号 | 限定一维分数及非负整数桶号，错误输入不能进入后续采样 |
| 超大输入在容量检查前就可能开始全量哈希；非源码安装缺乏明确失败提示 | 先检查物理大小；协调器先验证 editable Git checkout |

本轮只改项目 recipe、文档和指定图片的大小检查例外，未改 Curator 核心执行器或根依赖锁。已对照当前 `ProcessingStage`、`DocumentBatch.to_pyarrow()` 和 `FileGroupTask` 的源码接口；Linux worker、Ray/Xenna 和 CUDA 的实际执行仍待验证。正式去污、评分模型、20 域训练/分配、Qwen 训练、评测和 Predictor 驱动仍按上文标记等待或待集成。

### v0.2：将正式执行交还 NeMo（2026-11-28）

正式入口改为 NeMo `Pipeline.run` 和原生 Stage 组合；原有 CPU 执行器改名 `ReferencePipeline`，仅由 `run-reference` 调用。原生与参考模式进入运行记录、配方指纹和恢复校验，不能交叉恢复。Writer 委托原生 `ParquetWriter`，项目不再在正式路径直接调用自己的 Parquet 序列化实现。

本轮 34 项检查通过：25 项覆盖共享适配、参考回归、收据、源码身份、模式隔离、CLI 与 eval 等待；9 项对照当前 fork 的原生构造参数和方法做静态接口检查。使用仓库外临时样例，未新增仓库测试文件。**没有执行 NeMo 的 Linux worker、Ray/Xenna 集成或 GPU 测试。** `plan` 保留 `linux_integration_validation_pending`；CPU 或静态检查不会把此状态改为通过。

## 11. 参考资料

- [项目数据追踪与结果保留规范](https://chatgpt.com/space/page_191f8f1c710881919a2a34dcd588add0)
- [Marin 去重去污机制与改造交接](https://chatgpt.com/space/page_deeebe680dd481919211142cc5c70746)
- [固定 Marin reference pipeline](https://github.com/marin-community/marin/blob/e19b29901a8da95c5898d38973448ecf61509fa2/experiments/datakit/reference_pipeline.py)
- [Marin 去污源码](https://github.com/marin-community/marin/blob/e19b29901a8da95c5898d38973448ecf61509fa2/lib/marin/src/marin/datakit/decon.py)
- [Curator CLIMB Step 1–8](../../tutorials/text/nemotron-climb-data-curation/README.md)
- [NVIDIA Nemotron-CC 配方](https://github.com/NVIDIA-NeMo/Nemotron/tree/4bdc0d7bcf304675232955208393273b2fdd0e76/src/nemotron/recipes/data/curation/nemotron-cc)
