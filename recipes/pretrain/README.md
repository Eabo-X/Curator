# 预训练数据与组件贡献指南

已有去污染记录、CPT 报告和准入决定时，可用 `curator-pretrain import-pool` 导入语料或扩充历史 Pool。清单示例和重试方法见[已验收语料的 Pool 导入指南](../../fern/versions/main/pages/curate-text/tutorials/pretrain-pool-import.mdx)。

本指南面向两类贡献者：

- **贡献数据与清洗结果**：接入一个新数据集，或从同一个 L1 用不同清洗方法生成可比较的 L2。
- **贡献组件**：实现或替换 Adapter、Cleaner、Dedup、Decontamination、Scorer、Clustering、Tokenizer、Data Mix 或追踪组件。

先完成与你的任务对应的路线。需要查参数时，跳到文末的组件参数参考；需要新增代码时，使用第二类贡献路线的接口与验证规范。

本项目以 NVIDIA NeMo Curator 的组件与执行器为基础，Marin 提供去重、去污和聚类标准，CLIMB 提供 Data Mix 结构。`curator_pretrain` 是项目的配方、追踪与必要适配层；正式计算通过 NeMo Stage 编排。

## 开始前：管线、运行条件与执行边界

![四阶段主流程与并行方法验证](assets/main-pipeline.png)

主流程为：① 接入与归一化 → ② 清洗、跨源去重、去污染 → ③ 质量评分与 percentile 分桶 → ④ 20 域与 CLIMB Data Mix。

图中的 Olmix 备注不属于当前实施范围。阶段②的实际去重、去污规则采用固定版本 Marin 标准，具体定义见参数参考。

**数据存储统一使用 Parquet。** L1、L2、L3、质量分数、桶号、域分配、token 表、排除记录、错误记录、逐条决定和 lineage 等数据表，均以 `.parquet` 分片保存。配置、manifest、校验清单和提交标记属于运行控制元数据，保留各自格式，不用于承载样本数据。

图中的 `.bin/.idx` 只表示 Megatron-LM 训练读取边界需要的格式；正式数据版本仍保存为 Parquet。若训练器要求二进制索引，在该边界按需生成可重建缓存，并记录其 Parquet 输入版本。这一转换出口尚未接入。

| 操作 | 当前入口与组件 | 实现及验证边界 |
| --- | --- | --- |
| 正式接入 Parquet、归一化 | `run --until normalize`；NeMo `Pipeline`、`FilePartitioningStage`、`BaseFileReader` 扩展及 `ParquetReaderStage` | 原生接线已写入；需要已有 Linux NeMo 环境，实际 Linux 集成待验证 |
| 正式清洗、标记非空、保留/拒绝及合流 | `run --until clean`；NeMo `Modify`、`Score`、`Filter`、`ParquetWriter` | 当前正式停止点；尚未完成去重、去污，输出不可作为训练 Pool |
| 有界精确标记与模糊去重对照 | `run-reference --until exact/verify` | 只作 CPU/算法参考；`verify` 还需固定 Marin 的 `dupekit` 后端，不等于正式 NeMo Workflow 已接入 |
| 固定 L1 产出不同 L2 | `run --from-l1 <artifact_id> --until clean`，配方选择注册的 cleaner | 复用同一已封存归一化 L1；A/B 分别运行，后续效果实验与验收驱动仍待接 |
| 查看并选择贡献组件 | `components --config ...`；`ComponentSpec` / `register_component` / `extensions` | 清洗与 `after_clean` 已接线；后续 slot 仅登记，等待对应 Workflow |
| 正式去重、去污、模型评分、域构建、训练搜索与入池发布 | 完整项目执行入口待接 | 复用现有组件并接入项目标准；涉及正式 eval 的工作等待评测集 |
| 查看验证要求 | `validation-plan --kind ...` | 只生成检查计划，不执行验证、不判定通过 |

本项目包要求 Python 3.12 或 3.13；正式 `run` 需要 Linux，并检查 NeMo 与本 recipe 来自同一 fork checkout。缺少 NeMo 时直接报错，不回退到 `run-reference`。CPU 参考回归和源码接口检查不代表 Ray、Xenna 或 GPU 已经运行通过。

先按根仓库说明在已有 Linux 环境安装当前 fork 的 NeMo，再从同一 Git checkout 安装项目入口。仅安装本目录不会自动准备完整 NeMo/CUDA 环境：

```bash
cd /absolute/path/Curator
python -m pip install -e recipes/pretrain
python -m curator_pretrain --help
```

`/absolute/path/Curator` 表示你实际的仓库绝对路径。安装使用 editable checkout，以便运行记录能够采集代码版本和正式组件源码。环境创建与同步遵守仓库 `AGENTS.md`；开发检查的临时脚本、数据、缓存和输出放在仓库外，完成后清理。

项目的 PyArrow 约束为 `>=23,<24`，与当前 Curator/RAPIDS 上限对齐；已有根锁文件环境可用 `pip install --no-deps -e recipes/pretrain` 保留依赖。使用 `uv sync` 时先同步根环境，再安装 recipe；重新同步后可能需要重装这个独立附加包。

下面所有 `/absolute/path/...` 和 `<...>` 都需要替换为真实路径或运行返回的身份。`/mnt/shared/public/pretrain-data` 是候选共享存储位置，使用前确认挂载、权限与提交语义。数据、模型、checkpoint 和运行结果均位于源码仓库外。

<a id="data-contributors"></a>

## 第一类贡献：数据与清洗结果

这一类贡献有两种起点。**新来源从 L1 接入开始；新清洗方法从一个固定、已有的 L1 产物开始。** 两者最终都需要完成去重、去污、评分和相应验收，才能成为后续 Pool 的候选。

### 路线 A：贡献一个新数据集

#### A1. 准备输入文件与来源说明

新增来源提交 Parquet 文件，正文列必须是字符串。例如，`input.parquet` 可以包含以下字段：

| 列名 | 类型 | 含义与示例 |
| --- | --- | --- |
| `id` | string | 来源提供的原始身份，如 `doc-001` |
| `body` | string | 原始正文，如“这里是正文。” |
| `url` | string，可空 | 来源附加信息，如原文地址 |

用后面的字段映射配置指定正文列即可，不必为接入而删除其他原始字段。来源本身已经是 Parquet 时，原始文件作为 L1 输入快照保留；正文改写发生在独立派生结果中。

JSONL、WARC、HTML 等外部格式通过 Adapter 转为 Parquet 后进入正式存储。需要逐字节保留非 Parquet 原文件时，以 Parquet binary 列进行可逆归档；大文件分块需记录原文件身份、字节偏移、块顺序和 SHA-256，并验证还原后的文件校验和。原始归档 Adapter 尚需接入，不能用转成正文后的 Parquet 宣称原始字节已完整保留。

正式 `plan` / `run` 校验输入分片为 `.parquet`；模板也默认 Parquet。底层 JSONL 兼容代码只供参考工具或经过说明的适配使用，不能绕过正式提交规则。外部非 Parquet 原始字节的可逆归档 Adapter 尚未实现，当前不能直接用该类原文件启动正式贡献路线。

提交来源时，还需提供获取地址、真实版本依据、许可或使用限制、预期语种、数据类型、文件数量和体量。这些来源说明随贡献报告保存；不要把当前配置未定义的字段直接塞进 `sources`，配置会拒绝未知字段。

Curator 有 Common Crawl 提取组件，但当前项目 CLI 尚未提供完整的 CC 下载、提取及上述原始归档入口。

#### A2. 填写配置，并在这里决定标签

将 `recipes/pretrain/configs/main.json` 复制到仓库外的工作配置目录。填写 `tracking_root`，将 `sources` 中的条目替换为你的来源；下面只展示该条目的关键字段，不是完整配置文件：

```json
{
  "source_id": "my_org/my_dataset", "revision": null,
  "files": ["/absolute/path/input.parquet"],
  "text_field": "body", "id_field": "id",
  "language": "zh", "data_types": ["web"], "upstream_level": null
}
```

| 配置参数 | 定义与填写规则 |
| --- | --- |
| `schema_version` | 配置契约的版本号；当前为字符串 `"1.0"`。它描述配置结构，不是数据来源版本。 |
| `execution.backend` | 正式调度所用 NeMo 执行器，取 `xenna` 或 `ray_data`，默认 `xenna`；两者分别调用 `XennaExecutor`、`RayDataExecutor`。 |
| `execution.executor_config` | 传给所选原生执行器的选项对象，默认 `{}`，表示沿用该版本 NeMo 的默认设置；具体键由对应执行器 API 定义，不在此另造参数。实际对象进入运行记录与恢复校验。 |
| `extensions` | 版本化组件选择对象；不填写时使用内置 `marin_whitespace@1`，不附加额外 map。具体入口和参数见[组件接线](#component-interfaces)。 |
| `tracking_root` | 原始快照、派生产物、运行记录与恢复信息的存储根目录。必须在源码仓库外；不能为不同实验临时覆盖已有产物目录。 |
| `sources` | 本次接入的来源列表；参考去重只覆盖这些显式输入，正式 Workflow 还需固定完整参考 Pool。只列一个新来源不会自动检查历史 Pool。 |
| `source_id` | 来源的稳定语义身份，用于来源归属及政策匹配；建议使用 `组织/数据集`。同一来源换版本时沿用来源身份，在 `revision` 区分版本。不要为获得去重豁免而改名。 |
| `revision` | 来源实际发布版本、快照标识或其他可核实的版本字符串。未知时填 `null`；文件内容另由 SHA-256 固定。 |
| `files` | 该来源的实际 Parquet 输入文件列表。当前不自动展开目录或下载数据；同一物理文件不能重复注册。 |
| `text_field` | 原始记录中正文列的名称。本例为 `body`；省略时使用 `text`。 |
| `id_field` | 原始记录中来源身份列的名称，通常为 `id`。它保留为来源记录 ID，不替代项目生成的 `trace_record_id`。缺失时来源 ID 可为空。 |
| `language` | 本配置赋给该来源记录的语种字符串，如 `zh`、`en`；未知时 `null`。当前不是自动语言识别开关，也不会自动读取原始 payload 的同名字段。 |
| `data_types` | 内容类型标签列表，可多选。当前配置把它赋给该来源的全部正常记录；需要按记录区分时，应补相应 Adapter，或将可明确区分的来源子集分别配置。 |
| `upstream_level` | 外部来源声称的数据层级，仅作为来源说明保留。它不会决定本地处理后的 `level`。 |
| `limits.max_records` | 当前追踪协调器的记录数边界，默认 5000 条，允许 1–100000；约束单来源归一化的正常与错误记录总数，以及合流后的主结果数量。超限时报错，不表示自动抽样或全流程累计条数预算。 |
| `limits.max_input_bytes` | 物理输入总上限，默认 67108864 bytes，即 64 MiB；新来源计算输入文件，`--from-l1` 计算所选 L1 的 `data` 分片。它不是 Parquet 解压后的峰值内存上限。 |
| `eval_manifest` | 正式评测材料清单的路径；尚未提供时保持 `null`。不得用示例 benchmark 代替。 |

相对路径按配置文件所在目录解析；为跨机器交接减少歧义，优先使用实际绝对路径。

**标签选择规则如下，数据贡献者在填写配置时就应完成判断。**

| 字段或标签 | 定义 | 如何选择 |
| --- | --- | --- |
| `level=L1` | 本地接入的原始数据层级，包括保留原始字节、完成初始字段归一化的结果 | 新来源首次接入由管线生成；不要直接把外部标签当本地等级。 |
| `level=L2` | 清洗后的数据层级 | 当前清洗步骤生成；去污是否完成、验收是否通过另行记录。 |
| `level=L3` | 有专项质量依据的高质量 synthetic、long-context、reasoning 或 agentic 数据 | 必须有相应专项类型及升级依据；当前没有自动升级或直接发布 L3 的 CLI。 |
| `data_types` | 内容性质，可用值为 `web`、`code`、`math`、`synthetic`、`long_context`、`reasoning`、`agentic`、`other` | 按实际内容选择，可多选；它不是质量排名，也不是 20 域聚类编号。 |
| 质量桶 | 固定评分策略下的 percentile 分桶结果 | 由评分与分桶组件产生，不能手工以 L1/L2/L3 代替。 |
| `decontamination_status` | 去污染执行状态 | 当前相关产物为 `eval_pending`；没有正式去污证据时不能标记完成。 |
| `eligible_for_training` | 是否具备训练准入条件的显式标记 | 当前正式归一化、清洗及参考去重预览均为 `false`。字段缺失同样不构成准入证据。 |

三个例子：原始网页输入使用 `data_types=["web"]`，先得到 L1、清洗后得到 L2；清洗代码使用 `data_types=["code"]`，仍是 L2；外部高质量合成推理语料可登记 `data_types=["synthetic","reasoning"]` 和 `upstream_level="L3"`，但本地仍从 L1 开始处理。

`long_context` 描述长上下文数据类型。本项目尚未统一规定一个长度阈值；贡献报告必须说明本数据采用的 Qwen 有效 token 长度定义、范围及构造方式，不能自行把某个字符数写成全项目标准。

L3 不自动获得模糊去重豁免，不代表去污或效果验收已经通过。高 percentile 的普通网页也不会自动变成 L3。

#### A3. 检查计划，先运行接入与归一化

```bash
python -m curator_pretrain plan --config /absolute/path/main.json
python -m curator_pretrain run --config /absolute/path/main.json --until normalize
```

`--config` 指定配置文件。`plan` 展示配置与执行边界，不执行数据处理，也不证明所有路径和模型可用。`--until normalize` 表示处理到归一化边界后停止。

退出码为 0 只表示命令完成到其声明的边界；是否等待、是否具备训练条件仍读取输出状态。参数或配置错误通常返回 2，应先修正原因再重跑。

命令输出中的 `pipeline_run_id` 是本次逻辑运行身份；`artifacts` 列表引用各来源的归一化 L1；`status` 应为 `stopped_after_normalize`。保存这些实际身份，后续不要靠目录修改时间猜输入版本。

检查输入文件数量、记录数、正文映射、原始 ID、语言和类型是否符合预期。正文缺失或非字符串记录进入 `errors`，以 Parquet 保存并审查原因；后续非 Parquet Adapter 也必须保留解析错误，不能静默丢弃。

正文或原始 ID 含不可编码 Unicode 时逐记录隔离；附加字段使用 Parquet 内的可逆转义保留。文件级 Parquet 损坏可能使对应 attempt 失败，应检查失败事件与原始快照，不能把缺分片的结果继续提交。

来源清单变化时，可先保存并比较两次只读计划：

```bash
python -m curator_pretrain plan-update --config /absolute/path/v1.json > /absolute/path/v1.plan.json
python -m curator_pretrain plan-update --config /absolute/path/v2.json \
  --previous-plan /absolute/path/v1.plan.json > /absolute/path/v2.plan.json
```

`plan-update` 重新计算当前文件的 SHA-256，报告 `new`、`unchanged`、`append`、`changed` 或 `removed`，并保持 `execution_status=not_started`。它不创建 artifact store，也不执行处理或批准产物复用。当前记录身份绑定整个来源快照，因此追加分片仍需要重新归一化该来源；`unchanged` 只表示可继续检查已有产物，`removed` 不删除历史文件或产物。两次计划应保存到不同文件。

#### A4. 继续原生清洗，在真实执行边界停止

在输入、配置、代码及依赖都未改变时，可继续同一次运行：

```bash
python -m curator_pretrain run --config /absolute/path/main.json \
  --until clean --resume-run-id <pipeline_run_id>
```

`--until clean` 执行到原生清洗与合流，尚不执行正式去重；`--resume-run-id` 引用刚才的运行 ID，用于同一逻辑运行的恢复或继续。它不会忽略输入、配置、代码、依赖或执行模式变化。改配方后应开始新运行，不能拿旧 ID 继续冒充同一实验。

主线依次保存正文改写、非空标记、保留/拒绝与合流结果。成功到此输出 `status=marin_workflow_integration_pending`、`eligible_for_training=false`；正式去重、去污和评分尚待接入。`run --until exact` / `run --until verify` 不属于当前 CLI。

如需有界算法审计，单独运行参考入口；它不是上述正式运行的继续：

```bash
python -m curator_pretrain run-reference --config /absolute/path/main.json --until exact
python -m curator_pretrain run-reference --config /absolute/path/main.json --until verify
```

参考入口的 `exact` 包含清洗、合流和精确标记；`verify` 继续执行字符 MinHash、LSH 候选、有界候选聚合、word containment 核验和去重预览。后者会检查原生后端与固定 Marin 的 golden vectors；后端不兼容时停止。参考入口默认新建独立运行，不能拿正式 `run` 的 ID 交叉恢复。

原生安装遵循固定 Marin checkout 的 `lib/dupekit/README.md` 和构建说明，不假设同名公共 PyPI 包就是所需后端。

**新数据接入先使用已有基线参数。** 去重特征、阈值或清洗语义的修改应作为路线 B 的方法实验，避免把“新增来源”和“更换处理方法”同时放进一个无法归因的对照。

跨源检查只覆盖本次配置明确提供的输入。小规模联合样例可以检查接线；正式新增数据仍需与明确版本的完整参考 Pool 做跨源检查。当前有界协调器不能通过提高限制代替生产级分布式执行。

#### A5. 检查产物与回溯记录

```bash
python -m curator_pretrain inspect --root /absolute/path/pretrain-data \
  --artifact-id <artifact_id>

python -m curator_pretrain trace --root /absolute/path/pretrain-data \
  --artifact-id <artifact_id> --record-id <trace_record_id>

python -m curator_pretrain compare --root /absolute/path/pretrain-data \
  --left <baseline_artifact_id> --right <candidate_artifact_id>
```

`--root` 是前面配置的 `tracking_root`；`--artifact-id` 指定固定产物；`--record-id` 使用业务记录 ID，而不是 Curator 批次 `task_id`。`compare` 的 `--left`、`--right` 分别指定基线和候选产物，报告主数据中记录的增加、移除与内容变化，不计算模型效果。

检查以下内容：

- `data` 是本次完整主结果；`rejected` 保留完整排除记录；`errors` 保存解析或处理错误。
- `decisions` 能解释逐条保留或排除原因；`lineage` 能追到输入产物与原始来源。
- `attributes` 保留去重等检测属性；正文变更后内容 hash 与正文一致。
- `manifest.json`、`files.jsonl`、`_SUCCESS` 和校验和一致；旧版本未被覆盖。

检查正式产物的 `execution_mode` 为 `nemo_xenna` 或 `nemo_ray_data`；`cpu_reference` 只代表参考执行。正式清洗结果等待 Marin Workflow 接入；参考 `dedup_preview` 带 `eval_pending` 和 `eligible_for_training=false`，只用于检测审计。

#### A6. 验证并提交新数据贡献

```bash
python -m curator_pretrain validation-plan --kind new_data
```

`--kind new_data` 选择新增数据的验证协议；输出中的检查项是要求，`not_run` 表示尚未执行，`promotion_allowed=false` 表示没有获得发布准入。

新增数据的完整路线为：①②③完整处理 → 来源、语言、长度、质量及重复度审查 → 固定 Base 与有效 token 预算的加入数据 A/B → 换 seed 复验 → 入池报告 → 新 Pool 快照。

加入实验中，A 是固定原配方；B 可从 80% 原配方加 20% 候选开始。这里的 20% 定义为候选数据在有效训练 token 预算中的份额，只是实验起点，不是当前代码默认值或已验证最优比例；原配方内部相对权重保持固定。

正式 eval 尚未提供时，继续完成不依赖它的接入、溯源和算法检查；正式去污、效果验证及入池验收保持等待。提交时分别列出已经完成的证据和仍待完成的门槛。

贡献交付物包括：来源说明、实际运行配置、代码版本、输入及输出 ArtifactRef、标签依据、处理与排除统计、跨源范围、验证报告位置，以及等待中的步骤。原始数据和运行结果用固定产物引用交付，避免把数据文件放进源码仓库。

### 路线 B：从同一个 L1 贡献新的清洗方法或 L2

#### B1. 冻结一个共同的 L1 输入

本路线的比较单位是处理方法，而不是新来源：

```text
固定 L1 ArtifactRef
  ├─ 旧方法及参数 A → 完整 L2-A
  └─ 新方法及参数 B → 完整 L2-B

L2-A / L2-B 各自执行：相同范围的去重 → 相同去污策略
  → 相同评分器与冻结 percentile 策略 → 配对 Proxy/CPT
  → 通过后发布新方法及新 L2 版本
```

共同输入必须明确到 `artifact_id` 和 manifest SHA-256。两份文件名称相同或统计接近不等于同一输入。多来源方法实验需要冻结相同的一组 L1 引用，以及同一个外部参考 Pool 和去重范围。

A、B 分别指基线方法和候选方法；L2-A、L2-B 是两份独立的派生产物。两边仍标为 L2，方法身份和参数另外记录。

不要复用基线 L2 的去重或污染结论到改写后的候选正文。正文改变可能改变重复关系、污染命中和质量分数，必须在两边分别计算。

#### B2. 定义你改变了什么

方法说明至少包含：方法身份、实现版本、适用数据类型、输入与输出定义、全部有效参数、预期改善、可能损失，以及如何保留来源关系。

例如可比较“连续空白最多保留 128 个字符”和一个候选上限。参数 `max_whitespace_run_chars` 的定义是单个连续空白段保留的字符数上限，计量单位为 Unicode 字符；它不是空格总数，也不是 token 长度。候选值需要依据分层样例和代码／数学格式保留情况选择，不能仅依据压缩率判定更好。

新语义、新阈值或新实现均保留独立身份。已有 L1 和已发布 L2 保持原样。

#### B3. 从固定 L1 调用已有方法，生成独立 L2

使用 A3 返回的**归一化 L1**，其中已经有统一 `data` 表与追踪列；不能选只有原文件、没有 `data` 表的 ingest 快照。`--from-l1` 指定该产物 ID，可重复传入多个不重叠的 L1；两臂顺序保持一致。运行前校验 manifest、实际 L1 层级、文本类型、业务 ID 唯一性及容量边界。

复制两份工作配置，共用 `tracking_root`，设置 `sources=[]`。A 沿用基线方法；B 在 `extensions.cleaner` 选择已注册的候选方法。以下只是一个可运行的参数变化例子，96 不是推荐值或已验证最优值：

```json
"extensions": {
  "modules": [],
  "cleaner": {"name": "marin_whitespace", "version": "1",
              "parameters": {"max_whitespace_run_chars": 96}},
  "after_clean": []
}
```

组件的 `name` 和 `version` 标识实现；`parameters` 提供本次有效参数，未提供的值从组件默认值补齐。字段定义、注册与配置方法见[组件接口](#component-interfaces)。未显式选择内置 cleaner 参数时兼容 `dedup.max_whitespace_run_chars`；显式组件参数优先，运行记录保存最终值。

先检查已注册组件和有效参数，再分别运行两臂：

```bash
python -m curator_pretrain components --config /absolute/path/candidate.json
python -m curator_pretrain run --config /absolute/path/baseline.json --from-l1 <l1_artifact_id> --until clean
python -m curator_pretrain run --config /absolute/path/candidate.json --from-l1 <l1_artifact_id> --until clean
```

这两次运行**不重新接入原文件**，输入引用及其 manifest SHA-256 进入运行记录，分别产生完整 L2-A、L2-B。`plan` 同样支持 `--from-l1`，用于显示输入模式；实际输入完整性仍在运行前校验。已有源码/配置/依赖/组件定义或输入变化时，不能复用另一臂的 `--resume-run-id`。

自定义方法需要新增代码时，按第二类路线登记工厂，再配置模块和组件身份；不另写遍历语料的正式执行器。主流程负责 NeMo 调度、重算内容 hash、L2 标记、保留/拒绝两路、逐条决定与 lineage。每个 map 保留完整输入 ID 集；需要删除、Split/Merge 或生成新 ID 时，必须扩展对应输出和关系契约，不能直接丢行。

目前接口完成到清洗与合流，尚未完成后续处理时保持 `decontamination_status=eval_pending`、`eligible_for_training=false`。这是方法产物生成接口，不是已实现的训练实验调度或自动验收器。

拆分、合并、多文档重写或生成新样本需要额外定义子记录 ID 和多父 lineage；一对一透传关系不足以描述这些操作。

如果你只提供已经处理好的 L2，也需提供共同 L1 引用、方法与版本、参数、逐条来源映射和排除记录。当前没有通用外部 L2 导入 CLI；需补验证过的导入 Adapter 后登记为派生产物。

#### B4. 对两份 L2 执行相同的后续策略

两边冻结相同的去重参考范围、Marin 规则、Eval Manifest、质量模型、评分输出定义、参考 Pool 和 percentile 阈值。新的清洗文本两边分别评分；不能分别拟合一套 percentile 后直接比较“高质量桶占比”。

先比较完整性和机制行为：记录覆盖、正文变化、来源和语种分布、Qwen 长度分布、格式损失、重复率、去污命中及分数变化。保留率高、删除率高或平均分高都不足以单独证明新方法更好。

新增源数据走完整①②③；共同 L1 的方法实验复用已冻结的①产物，在②处分支，随后两边都走完②③。它不是另一个串行“Validated Corpus”阶段。

#### B5. 验证并发布新方法和新 L2

```bash
python -m curator_pretrain validation-plan --kind cleaning
```

配对 Proxy/CPT 固定同一个 Base checkpoint、背景配方、候选注入份额、Qwen tokenizer、有效 token 预算和评测协议。`seed` 表示随机初始化或采样状态；A/B 在一个配对内使用相同实验控制，随后更换 seed 重复对照。

收益目标、指标方向及可接受退化范围在实验前登记。训练预算使用实际参与 loss 的有效 token，不用字符数、运行时间或名义 batch 数代替。

其中，指标方向说明数值增加还是减少代表改善；收益门槛定义候选相对基线至少改善多少；退化容差定义其他指标允许损失的最大幅度，单位必须与对应指标一致。若用置信区间判定，需同时定义置信水平、配对统计方法和重复实验的汇总方式。正式评测协议尚未确定，当前不提供一组适用于所有任务的数值门槛，也没有自动通过判定器。

正式 eval 未到位时，效果验收保持等待；当前可提交机制审计和候选产物，但没有已通过的入池结论。通过后发布新方法版本、完整新 L2 与验收报告，供后续 Pool 快照选择；既有主线继续使用已发布版本。

本路线交付物：共同 L1 引用、基线及候选方法定义、两套有效参数、L2-A/L2-B 引用、共同后处理策略、逐条与分层差异、验证报告，以及发布决定。

<a id="component-contributors"></a>

## 第二类贡献：新增或替换组件

组件贡献的目标是提供可复用的处理能力。若你的任务交付物是“同一 L1 的新 L2”，先按路线 B 定义实验，再在本节完成必要的代码实现与接线。

### C1. 选择扩展位置

| 组件类别 | 接入位置与职责 | 主要代码入口 |
| --- | --- | --- |
| Adapter / Reader | ① 外部格式的可逆 Parquet 归档与统一记录，保留定位 | `source_adapter.py`、NeMo `BaseFileReader` 扩展；非 Parquet 归档入口待接 |
| Cleaner / map 扩展 | ② 一对一改写或增加字段；最终保留/拒绝由主流程记录 | `extensions.py` 的 `cleaner` / `after_clean`，已接入 `pipeline.py` |
| Dedup | ② 检测属性、候选与代表核验；最终政策另行执行 | `dedup.py`、固定归属的 `_vendor/marin_cluster.py` |
| Decontamination | ② 消费正式 Eval Manifest，输出命中证据和污染标记 | `contracts.py` 的 eval 契约；执行器待迁入 |
| Quality Scorer / Bucketer | ③ 评分、固定参考阈值和分桶，分别留存 | `quality.py`；模型适配待接 |
| Domain / Tokenizer / Mix | ④ 固定 20 域、Qwen 库存与 CLIMB 搜索 | `mix.py`；域训练和训练评测适配待接 |
| Artifact / Writer | 所有阶段的完整结果、提交与溯源 | `artifacts.py`、`tracking.py`、`fragments.py`、`curator_stages.py` |

通用 Curator 能力优先在 `nemo_curator/stages/...` 查找并复用；项目配方、政策和适配留在 `recipes/pretrain/curator_pretrain`。不要把来源专用例外写成全局默认行为。

### C2. 先定义接口和全部有效参数

每个新组件的使用说明至少定义：输入产物及前置状态、必需列、输出列及单位、正文是否改变、ID 是否改变、排除和错误行为、有效参数、资源需求、模型／tokenizer 版本，以及验证入口。

参数说明采用以下标准：

- 标识参数作用的对象，给出类型、单位或取值域。
- 说明默认值来自参考实现、项目约束还是待验证的实验起点。
- 说明改变该参数影响的是数据语义、近似覆盖率、数值结果还是执行资源。
- 公式出现的每个符号，在上下文定义；不同算法中的同名 `ngram_size` 分别说明特征单位。
- 运行记录保存实际生效值，包括未显式填写但使用了默认值的参数。

例如“`threshold=0.75`”是不完整定义；应说明它是成员 word 3-gram 被代表包含的比例下限，分母属于成员，匹配条件是大于等于 0.75。

### C3. 遵守记录与标签契约

| 记录字段 | 定义及组件行为 |
| --- | --- |
| `trace_record_id` | 项目业务记录身份。一对一变换保留；Split/Merge 按明确规则生成新身份并记录父子关系。 |
| `trace_source_snapshot_id` | 最初来源快照身份；下游组件保留，不换成当前输出 artifact。 |
| `trace_source_id` | 来源语义身份；组件不因改写正文而改变来源归属。 |
| `trace_content_hash` | 当前正文 UTF-8 字节的 XXH3-128 内容 hash；正文改变时重新计算。它不替代业务 ID 或文件 SHA-256。 |
| `level` | L1/L2/L3 数据层级，含义与升级约束见路线 A；组件不能按分数自行升级。 |
| `trace_source_locator` | 原始文件、行或 Parquet row-group 定位；保留以供回溯。 |
| `source_payload_json` | 原始记录 payload 的保留视图；当前为 Parquet 内的字符串列，名称不表示另存 JSONL 文件。正文改写不覆盖它，原始二进制字节另外可逆归档。 |
| `language`、`data_types` | 来源／记录语种和类型标签；按声明的适用范围保留或通过独立、可追溯组件更新。 |

前五项是当前保护列，必须保留非空字符串值；`text` 必须是非 null 字符串，空字符串交由非空规则标记并排除。保留其他输入列同样是默认要求；只输出 `id,text,score` 会丢失来源与后续条件，应在接口审查中被发现。

新 Scorer 应输出原始分数、分数方向、模型版本和错误状态，不直接删除记录。Filter 应另外保存完整 `rejected` 与逐条 `decisions`。Split/Merge/packing 应保存全部父记录及字符／token 区间。

<a id="component-interfaces"></a>

### C4. 通过贡献接口接入主流程

主线提供 `ComponentSpec` 与 `register_component(spec)`。优先将现有 NeMo `Modify`、`Score`、`Filter` 或已有 Stage 组合成工厂；只有现有组件不能满足算法/追踪契约时才扩展 `ProcessingStage`。

| `ComponentSpec` 参数 | 定义与要求 |
| --- | --- |
| `name` | 组件稳定身份，1–181 个字符，首字符为字母/数字，其后可用字母/数字及 `_ . -`；不随每个输入数据集改变。 |
| `version` | 实现版本，格式与 `name` 相同；同一 slot 中相同名称和版本不可覆盖注册。代码语义改变时发布新版本，参数实验另由配方指纹区分。 |
| `slot` | 接入位置；当前可执行 `cleaner`、`after_clean`，其他位置见下表。 |
| `factory` | 模块内的命名 Python 函数，接收一个完整有效参数字典，返回非空的 NeMo `ProcessingStage` 列表；组件计算仍由原生 Pipeline 执行。 |
| `parameter_definitions` | 参数名到说明字符串的映射；每个参数须解释定义、类型/单位或范围、默认依据和调整影响，不能只写一个阈值数字。 |
| `defaults` | 参数默认值字典；键必须已有定义，值必须可表示为有限 JSON 值。定义了但未给默认值的参数，选择组件时必须显式提供。 |

注册调用只需保留关键步骤，工厂实现放在正式组件源码中：

```python
register_component(ComponentSpec(
    name="my_cleaner", version="1", slot="cleaner", factory=build_stages,
    parameter_definitions=definitions, defaults=defaults))
```

其中 `build_stages(parameters)` 返回已有 NeMo Stage 的组合；`definitions` 和 `defaults` 分别是上表的定义与默认映射。未知参数或缺少必需参数会报错。注册模块放在被源码快照覆盖的 recipe 包中，例如 `curator_pretrain.my_cleaner`；模块顶层只登记组件，模型加载放在 Stage 的 `setup()` 中。

数据贡献者在 `extensions` 中选择已发布能力，不需要改主执行器：

```json
"extensions": {
  "modules": ["curator_pretrain.my_cleaner"],
  "cleaner": {"name": "my_cleaner", "version": "1", "parameters": {}},
  "after_clean": []
}
```

这个模块名是待实现组件的例子，先完成并提交注册模块再使用。`extensions.modules` 是显式导入的模块名列表，默认空；模块源码必须在 recipe 目录内。单个选择对象的 `name` / `version` 定位注册项，`parameters` 是参数覆盖字典，默认空；工厂收到默认值与覆盖值合成后的完整参数。组件源码 hash、定义、有效参数和固定 L1 引用进入运行记录与恢复校验。

| `extensions` 位置 | 选择形式与当前行为 |
| --- | --- |
| `cleaner` | 单个选择对象或 `null`；默认 `marin_whitespace@1`，替换基础清洗 Stage 组合。 |
| `after_clean` | 按执行顺序排列的选择对象列表，默认 `[]`；在基础清洗之后、非空判断与最终保留/拒绝之前逐个执行并独立留存。 |
| `dedup`、`decontamination`、`quality` | 单个选择对象或 `null`；允许注册、解析和记录，但对应 Workflow 未接入，当前不调用工厂。quality 不能提前放在清洗 slot 冒充正式评分。 |
| `domains`、`tokenizer`、`data_mix` | 单个选择对象或 `null`；同样是后续阶段的预留接口，必须等待上游和执行器，不会因配置出现而自动执行。 |

`components --config ...` 展示已注册能力、参数定义、默认值、必需参数及当前有效选择，不实例化工厂。`plan` 区分已接线与预留 slot；`run` 的 `pending_extensions` 列出尚未执行的选择。组件模块本身依赖的 NeMo 环境也必须提前准备。`run-reference` 不执行贡献扩展，避免把自定义配置静默忽略或当作原生验证。

Python 调用同样经过 `MainPipeline(config, input_artifacts=[l1_id]).run(until="clean")`：`config` 是 `load_config` 校验后的配置，`l1_id` 是同一 tracking root 下已封存的归一化 L1 产物 ID，`input_artifacts` 按给定顺序固定输入；省略该参数则接入 `sources`。构造时的可选 `resume_run_id` 对应 CLI 的 `--resume-run-id`，不能用于跨配置或跨输入恢复。

下面是新增 Stage 时仍须遵守的 NeMo 接口；优先复用已有 Stage，不需要再造调度或推理循环。

对于一对一文本组件，使用 `ProcessingStage[DocumentBatch, DocumentBatch]`；需要变更输出任务类型时显式声明。关键接口与步骤如下：

| 接口或步骤 | 需要完成的操作 |
| --- | --- |
| `name` | 声明 Stage 的逻辑名称，实现版本另由方法身份和源码记录固定。 |
| `inputs()` | 声明输入任务属性和必需列，包含正文及需要保留的追踪列。 |
| `outputs()` | 声明输出任务属性与新增或更新的列。 |
| `setup()` | 对有状态组件，在 worker 初始化时加载模型及固定资产；无状态组件可不实现。 |
| `process(batch)` | 处理框架提供的 DocumentBatch，保留输入字段并返回声明的输出任务；`batch` 定义一个框架任务中的数据表。 |
| 资源与参数 | `Resources.cpus` 是 CPU 核份额，默认 1.0；`gpus` 是 GPU 卡份额，默认 0；`gpu_memory_gb` 是单卡显存请求，代码按 `bytes / 1024³` 计量，默认 0，不能与正的 `gpus` 同时指定。资源选项属于 NeMo Stage API，不是任意 `main.json` 字段。 |
| Parquet 出口 | 在逻辑操作出口连接追踪 Writer，完整保存结果与对应 sidecar 表。 |

Linux 环境中，使用简短调用 `pipeline.add_stage(component)` 将实例加入已有 Pipeline：`pipeline` 是已创建的 Curator 管线对象，`component` 是你的 ProcessingStage 实例。框架负责分配 `task_id`，组件不要自行替换。

对已有清洗 slot，注册工厂并加入显式模块和选择即可接入；新执行位置还需同时修改 `config.py` 的白名单/校验、`pipeline.py` 的实际调用、计划状态、追踪出口和本说明。预留 slot 不等于已完成集成，仅增加 JSON 键不会产生已验证的新路径。map 工厂必须一对一保留所有记录；直接返回 `None`、丢行或改 ID 会导致提交失败。

### C5. 接入完整产物追踪

每个逻辑操作通过以下身份区分：`pipeline_run_id` 表示一次主动逻辑运行；`application_id` 表示其中一次逻辑操作；`attempt_id` 表示一次实际执行或失败恢复尝试；`artifact_id` 表示成功发布的不可变结果。它们不能互相替代。

`ArtifactRef` 包含 `artifact_id`、`relative_path` 和 `manifest_sha256`，分别定义结果身份、相对于 tracking root 的位置，以及固定 manifest 的 SHA-256。消费历史结果时传入该固定引用。

主线的逻辑操作顺序是 `new_application → start_attempt → NeMo Pipeline → adopt_fragments → commit`。组件工厂只返回 NeMo Stage，现有主流程负责事务、Writer 与提交，不需要另写语料循环。`new_application` 的 `parameters` 是全部实际生效参数，`inputs` 是全部父 ArtifactRef；提交 metadata 保存模型、政策、tokenizer、eval 等版本与执行状态。`Snapshot.write_rows` 是有界追踪/参考工具，不是贡献组件的正式计算入口。

| 输出通道 | 应保存的内容 | 数据文件格式 |
| --- | --- | --- |
| `data` | 本次完整主结果；空结果也显式物化 | Parquet |
| `attributes` | 分数、标签、重复或污染检测属性 | Parquet |
| `rejected` | 完整排除记录，不只保存数量 | Parquet |
| `errors` | 错误记录、原始字节或可回溯引用及原因 | Parquet |
| `decisions` | 逐条保留／排除／错误决定及 reason code | Parquet |
| `lineage` | 输入产物／记录到输出产物／记录的关系 | Parquet |

分布式出口使用 `TrackedParquetShardWriter` 委托原生 `ParquetWriter` 写分片及 receipt，由协调器 `adopt_fragments` 后统一提交。`attempt_root` 是当前 attempt 目录，且目录名等于 `attempt_id`；`application_id` 与 `attempt_id` 固定所属逻辑操作和尝试；`input_artifact_id` 指定声明的父产物，合流时可为空并从分区元数据读取；`channel` 指定上述通道，默认 `data`。Writer 的 `name` 是 NeMo Stage 名称，不替代产物身份。

`expected_task_ids` 定义执行前计划的完整逻辑分区集合；`receipt_paths` 是实际完成分片的收据路径。两者分别作为 `adopt_fragments` 的计划与实际输入，不能用返回结果反推计划。收据的 `task_id` 表示预先计划的逻辑分区，`framework_task_id` 单独记录 NeMo 分配的运行时任务身份；两者不能混用。

当前出口按父产物中的业务 ID 生成一对一 lineage；归一化使用 `source_normalization=true`，另行校验原始来源定位。清洗 map 必须覆盖相同的完整 ID 集，丢行、重复 ID 或新 ID 都不能提交；需要拒绝时按保留/排除两路显式接线。多父与 Split/Merge 需扩展关系契约，不能套用一对一透传。

修改数据或参数时创建新 application 和产物；主动重跑创建新运行。失败保留尝试与部分输出，成功结果不覆盖。共享存储上的实际并发和故障语义须在部署环境验证。

### C6. 验证组件，再决定是否发布

先生成对应组件的检查计划，例如：

```bash
python -m curator_pretrain validation-plan --kind adapter
python -m curator_pretrain validation-plan --kind cleaning
python -m curator_pretrain validation-plan --kind quality_classifier
python -m curator_pretrain validation-plan --kind data_mix_structure
```

`--kind` 可选 `tracking`、`adapter`、`cleaning`、`dedup`、`decontamination`、`quality_classifier`、`domain_clustering`、`tokenizer`、`data_mix_structure`、`new_data`。选择与你的实际行为变化对应的协议；命令本身不是测试执行器。

| 验证步骤 | 要回答的问题 | 交付证据 |
| --- | --- | --- |
| 输入输出边界 | 缺字段、空输入、异常、重复 ID、附加列和标签是否正确处理？ | 可复现的逐条输入输出及失败行为 |
| 算法对照 | 与固定参考实现的结果一致吗？新算法改变了什么？ | golden cases、差异与参数定义 |
| 管线集成 | 多来源、重分片、读写恢复、排除通道及 lineage 是否完整？ | 实际运行与产物引用 |
| 机制质量 | 是否损伤某些语种、格式、长度或来源？ | 分层样例、误删／漏检审计与统计 |
| 模型效果 | 改变训练数据或配方后，固定控制量是否带来目标收益？ | 配对 Proxy/CPT、分项指标和容差判断 |
| 复验与发布 | 换 seed、扩大规模后结论是否稳定？ | 独立运行、最终验收及新版本引用 |

追踪与纯基础设施变更重点验证完整性、恢复、并发和一致性；改变正文、筛选、评分、域划分或采样行为的组件还需模型效果验证。评测集缺失时，依赖它的门槛继续等待；不得把一份待办计划写成通过报告。

Quality classifier 专项要求：固定模型及内部 tokenizer、输入窗口和截断策略；定义原始分数含义与方向；检查缺分、NaN 和并列分数；分来源、语种和类型审计；用同一参考 Pool 拟合并冻结 Qwen-token 加权 percentile；通过配对效果验证后再发布新策略。

Data Mix 专项要求：固定 Pool、20 域映射、Qwen tokenizer、库存与有效 token 预算；检查候选及预测提案的权重和曝光约束；Predictor 在独立 holdout 检查误差与排序；入围配方必须实际训练，再换 seed 复验。CPT 与 from-scratch 分开成组，不能合并拟合。

提交包含实现、接线、参数定义、调用例子、输入输出契约、固定依赖或模型版本、实际验证及未完成门槛。开发测试文件和临时产物按项目约定放在仓库外；正式证据用产物／报告引用交付。

## 共用参考：组件参数与选择依据

以下值来自当前代码及项目配置。**参考默认值不是对全部语种或领域已经验证的最优超参数。** 数据贡献先沿用已发布策略；改变语义参数按路线 B 或组件协议验证。

### 清洗与 Marin 去重

Marin 参考提交为 `e19b29901a8da95c5898d38973448ecf61509fa2`。`dedup.reference_commit` 定义采用的算法与政策参考版本；当前适配器固定此值。修改参考版本需要新的兼容验证。

**用途与调用：** 基础空白清洗通过 `extensions.cleaner` 选择，执行 `run --until clean`；精确与候选核验分别使用独立的 `run-reference --until exact/verify` 做有界审计。正式去重 Workflow 尚未接入。输入为带追踪列的 L1/L2，清洗保留完整改写、标记与排除结果；参考去重另留属性、代表关系和预览产物，不能直接入池。未知参数、无效 cap、缺核验后端或参考不一致均须报错。

| 参数 | 定义、单位或范围 | 默认及选择依据 |
| --- | --- | --- |
| `dedup.max_whitespace_run_chars` | 单个连续空白段最多保留的 Unicode 字符数，正整数 | 128。改变它属于清洗方法变更，重点审查代码缩进、公式和格式。 |
| `dedup.minhash.ngram_size` | MinHash 匹配视图中的连续字符 shingle 长度，正整数；不是 word 或 Qwen BPE 单位 | 5。改变时重新生成特征，并审查候选召回与成本。 |
| `dedup.minhash.num_perms` | 每个文档 MinHash 签名的哈希分量数量，正整数 | 286。影响近似、计算和存储；需能被 `num_bands` 整除。 |
| `dedup.minhash.num_bands` | 将一个签名切分用于 LSH 的 band 数，正整数 | 26；每 band 11 个分量。应与签名长度联合验证。 |
| `dedup.minhash.seed` | 原生特征随机化种子，范围为 `[0, 2^64)` 的整数 | 42。固定参考实验；换 seed 生成新特征版本。 |
| `dedup.minhash.text_cap_chars` | 清理匹配视图前，正文参与签名的前缀字符上限，正整数 | 500000 Unicode 字符；它不是正文输出截断，长尾覆盖需审查。 |
| `dedup.verification.rule_version` | 候选核验规则的版本身份 | 当前为 `containment_ngram3_v2`。新规则不能沿用旧身份。 |
| `dedup.verification.ngram_size` | 核验时 casefold 后按空白切词得到的连续 word n-gram 长度，正整数 | 3。与字符 MinHash 的 5-gram 分开定义。 |
| `dedup.verification.minimum_containment` | 成员特征被代表包含的最低比例，取值 `[0,1]` | 0.75；改变后审查误删和漏检，不能解释为 Jaccard 阈值。 |
| `dedup.verification.exact_scan_maximum` | 使用小簇精确扫描的候选簇最大文档数，整数且至少为 2 | 256；超过后进入受限索引路径，因此也会影响覆盖率。 |
| `dedup.verification.probe_ngrams` | 大簇索引中每个成员最多探查的稀有 word n-gram 数，正整数 | 32；增加可能提高候选覆盖并增加成本。 |
| `dedup.verification.maximum_posting_length` | 优先使用的单个 n-gram 倒排 posting 长度上限，单位为文档数 | 512；当全部 posting 都超过限制时，参考规则仍使用它们。 |
| `dedup.verification.maximum_candidates` | 索引路径为一个成员保留的代表候选数量上限，正整数 | 32；参考规则先截候选，再排除已移除代表，不能随意交换顺序。 |
| `maximum_document_chars` | `verify_candidates` 函数参数：参与核验的正文前缀字符上限 | 默认 8388608 字符；当前不是 `main.json` 字段。改变须记录实际生效值。 |

为解释 LSH，记签名分量数为 k，band 数为 b，每 band 分量数为 r，则 r=k/b。若字符 shingle 集合的 Jaccard 相似度为 s，在理想独立 MinHash 假设下，至少一个 band 碰撞的概率近似为 `1-(1-s^r)^b`。这里 s 只用于解释候选概率，不是最终删除阈值。

对核验的成员 m 和代表 r，分别记其 distinct word n-gram 集合为 U_m、U_r；成员包含率定义为 `|U_m ∩ U_r| / |U_m|`，Jaccard 定义为 `|U_m ∩ U_r| / |U_m ∪ U_r|`。最终包含判断采用前者。代表按参考顺序处理，已经被移除的成员不再充当代表。

精确去重使用清洗正文的 XXH3-128，代表按来源名、文件顺序、row group 和行号的固定次序选择。`FUZZY_EXEMPT_SOURCES` 是固定参考的来源政策集合，不是可由数据贡献者任意添加的调参项；精确重复与污染不受该模糊豁免保护。

### Benchmark 去污染

去污染需要实际 sealed Eval Manifest；当前执行器待迁入。`status="sealed"` 定义评测材料已固定；`eval_suite_id` 是评测集合身份；`revision` 是集合版本；`files` 是材料列表；每个条目的 `path` 是相对清单目录的文件地址，`sha256` 固定实际字节，条目 `revision` 固定材料版本，`extraction_policy_version` 固定题目字段与文本提取策略。

**用途与调用：** 当前只能用 `validation-plan --kind decontamination` 查看门槛，没有正式数据处理命令。未来输入是去重后正文和封存评测清单，输出完整去污结果、命中属性、原文证据、排除与错误表。缺正式 eval 或校验和不符时保持等待/失败，不能生成“已去污”状态。

以下参数是固定 Marin 源码的参考定义，尚不是当前 `main.json` 可直接运行的去污配置。

| 参考参数 | 定义与参考值 |
| --- | --- |
| `ngram_length` | 每个匹配特征包含的连续空白分词数量，参考值 13；与字符 MinHash 和 Qwen token 分开。 |
| `stride` | 相邻 n-gram 起点之间额外跳过的位置数；实际步长为 `stride+1`，参考默认 0 表示逐位置连续提取。 |
| `paragraph_delimiter` | 将正文分成匹配块的分隔字符串，参考默认 `"\n\n"`；单个换行仍可留在块内。 |
| `overlap_threshold` | 一个匹配块的有效特征出现次数中，命中 eval Bloom 的次数比例下限，参考值 0.5。重复出现的同一特征在这个比例中按出现次数计算。 |
| `min_matched_features` | 普通匹配块至少命中的不同有效特征哈希数量；项目参考普通分支为 2，不是命中出现次数。 |
| `estimated_doc_count` | 上游 Bloom 容量估计参数；虽然名称含 doc，需按预计 eval 特征规模估计，不是简单按题目条数。上游函数默认 1000000，项目实际值需等 eval 到位后确定。 |
| `false_positive_rate` | Bloom 对未收录单个特征的目标误报概率；上游函数默认 `1e-9`。它不是整条文档最终污染判定的误报率。 |

更准确地，记一个匹配块过滤后剩余的有效特征出现总次数为 N，其中 Bloom 命中次数为 H；N 大于 0 时 overlap 为 H/N，N 为 0 时为 0。公共特征同时从 H 和 N 排除。再记命中哈希集合大小为 D，普通分支同时检查 overlap 达标及 D 达到最少不同证据数。上述 N、H 按出现次数计算，D 按不同哈希计算。[固定 Marin 去污源码](https://github.com/marin-community/marin/blob/e19b29901a8da95c5898d38973448ecf61509fa2/lib/marin/src/marin/datakit/decon.py)

短记录、单特征文档、过滤后仅剩单个 n-gram 等存在例外，还有本地及跨来源公共特征 DF 处理；普通分支不能独立替代完整判定。DF 表示某个特征出现于多少文档的 document frequency。迁入时须保留参考提取过滤、例外、DF 范围、版本及原文证据；Bloom 命中也不替代实际共享片段审计。

### 质量评分与 percentile

**用途与调用：** 模型评分与分桶分别留存，正文不因评分直接删除。当前可调用 `quality.py` 的 `fit_percentiles`、`PercentilePolicy` 和 `assign_buckets` 计算内核；模型 Stage 和 CLI 数据路径待接。输入为完成去污的正文及实际 Qwen token 数，输出原始分数、模型与政策版本、桶号和错误表。非法分数、非正 token 数或错误的冻结政策应拒绝；更换评分器须重拟合独立政策，不能沿用另一评分分布的阈值。

| 配置或接口参数 | 定义与选择规则 |
| --- | --- |
| `quality.profile` | 本轮采用的评分策略身份；当前配置为 `nemotron_cc`，可研究的另一条路线为 `climb_fasttext`。先使用适合目标语种／类型且已验证的策略。 |
| `quality.alternative_profile` | 备选评分路线的配置说明，当前为 `climb_fasttext`；不是发生错误后自动切换模型的开关。 |
| `quality.scoring_model_revisions` | 本评分策略各模型的固定版本；影响可复现性和分数分布。真实模型适配时必须填写并校验。 |
| `quality.bucket_method` | 从分数映射到桶的规则身份，当前固定 `percentile`，不采用 Marin 绝对分桶。 |
| `quality.percentiles` | 位于 `(0,100)`、严格递增的百分位切点列表；默认 5、10、…、95，共 19 个切点。 |
| `quality.reference_pool_artifact_id` | 用于估计切点的固定参考数据产物身份；新来源复用已发布切点，不自行重估。 |
| `quality.tokenizer_id` | 用于实际 token 计数的 Qwen tokenizer 身份；示例配置为 `Qwen/Qwen3.5-0.8B-Base`，运行时需核实真实资产。 |
| `quality.tokenizer_revision` | 该 tokenizer 的固定资产版本；不得仅记录一个会变化的模型别名。 |
| `fit_percentiles(scores, qwen_token_counts, percentiles)` | `scores` 为每条记录的有限原始分数；`qwen_token_counts` 为与其逐条对齐的正整数 Qwen token 数；`percentiles` 为切点列表。 |
| `PercentilePolicy.thresholds` | 已拟合并冻结的原始分数阈值，顺序非降；与 `percentiles` 等长。 |
| `PercentilePolicy.reference_artifact_id` | 本策略参考 Pool 的固定产物身份。 |
| `PercentilePolicy.scoring_profile_sha256` | 评分模型、输入视图和融合配置所对应策略内容的 SHA-256；将阈值绑定到明确评分定义。 |
| `PercentilePolicy.tie_policy` | 分数恰好等于切点时的归桶规则，当前固定 `upper`，进入较高侧。 |
| `assign_buckets(scores, policy)` | `scores` 为待分桶分数向量；`policy` 为带固定阈值、参考与版本的 PercentilePolicy，输出整数桶号。 |
| `ensemble_max_buckets(buckets)` | `buckets` 为按同一记录顺序对齐的多路整数桶号；逐条取最大桶号。分数方向、各路阈值和融合定义须先固定。 |

令第 i 条文档分数为 s_i，真实 Qwen token 数为 t_i，且统一定义“分数越高质量越高”。token 加权经验分布为 `F(x)=Σ[t_i·1(s_i≤x)]/Σt_i`；x 为任意分数位置，求和覆盖固定参考 Pool，`1(...)` 为条件成立取 1、否则取 0 的指示函数。百分位 p 的阈值是使 F(x) 至少为 p/100 的最小参考分数。

给定 m 个已排序阈值 θ_1…θ_m，对待分桶原始分数 s，当前 `upper` 规则的桶号为 `B(s)=Σ 1(s≥θ_j)`，j 从 1 到 m，因此桶号范围为 0 到 m。默认 19 个切点产生至多 20 个桶号；并列分数可能产生空桶及不等 token 容量。

这 20 个质量桶号与 20 个语义 domain 是不同维度。当前分桶计算内核已存在，实际模型推理、真实 Qwen 计数与主流程接线仍待完成。

模型适配器还需定义输入窗口，即一次评分覆盖的正文范围；截断长度，即该范围允许进入模型的最大内部 token 数；以及推理 batch size，即一次模型推理合批的样本数量。采用 token 总量限制的后端须另行定义其 token 上限，不能与样本数混用。上述长度使用模型配套 tokenizer，训练库存计数仍用固定 Qwen tokenizer。这些尚不是当前统一配置字段，也没有跨模型的统一最佳值。`PercentilePolicy` 中的 `tokenizer_id`、`tokenizer_revision` 与本节前述计数资产定义一致。

### 20 域与 CLIMB Data Mix

**用途与调用：** 从冻结质量 Pool 构建 20 个可采样域，再按 CLIMB 的四步搜索配比。当前 `mix.py` 提供 `DomainInventory`、`initial_mixtures` 和 `check_weights`；完整域训练/分词/训练评测入口尚未接入。当前内核输出候选权重与计划曝光；未来各逻辑操作分别保存 Parquet 域分配、token 表、候选、评测结果及训练包引用。库存缺失、权重不合法或曝光超限须报错；未实际训练的预测配方不能标为已验收。

| 配置参数 | 定义与选择规则 |
| --- | --- |
| `domains.method` | 域构建算法身份，当前为 Marin spherical K-means 加余弦 average-linkage 合并。 |
| `domains.fine_clusters` | 合并前的细粒度 cluster 数量，默认配置为 5000；它是域构建的实验起点，不是已接通执行器的保证。 |
| `domains.semantic_domains` | 最终可独立采样的语义域数量，项目当前固定为 20。 |
| `domains.embedding_model_revision` | 文档 embedding 模型的固定版本；其内部 tokenizer 与 checkpoint 配套。 |
| `domains.mapping_artifact_id` | 细簇到最终 20 域映射的版本化产物身份；新增数据分配需引用明确版本。 |
| `mix.structure` | 搜索的执行顺序，固定为 mixture sampling、proxy training、evaluation、predictor/selection。 |
| `mix.initialization` | Proxy 模型的初始化方式；当前配置为 `fixed_base_cpt`，即从固定 Base checkpoint 继续训练。 |
| `mix.base_checkpoint` | 实际初始化 checkpoint 的身份或地址，不是未核实的占位名称。 |
| `mix.base_checkpoint_revision` | 初始化模型权重与配置的固定版本。 |
| `mix.effective_token_budget` | 每个可比较 Proxy 实际参与训练 loss 的 token 预算，正整数；尚未确定时保持 `null` 并等待实验配置。 |
| `mix.seed` | 候选采样／实验随机状态的种子，当前配置为 42；具体训练种子也需完整记录。 |
| `mix.maximum_exposure` | 每个域允许的计划等效遍历次数上限，正有限实数，当前起点为 4.0；需审查实际重复曝光。 |

球面 K-means 在 L2 范数归一化向量上形成细簇，余弦距离定义为 `1-(u·v)/(||u||·||v||)`，其中 u、v 为非零 embedding，`·` 表示点积，`|| ||` 表示欧氏范数。average-linkage 使用两组之间成对距离的平均值来决定合并，不等同于 Ward 准则。实际训练子集、迭代次数、初始化和 embedding 窗口需由迁入的执行器显式定义，当前不声称已有项目级最佳值。

`DomainInventory` 的 `domain_ids` 定义固定顺序的 20 个不同域身份；`qwen_tokens` 定义与其逐项对应、均为正整数的实际可用 token 库存；`pool_artifact_id` 固定输入 Pool；`domain_mapping_artifact_id` 固定域映射；`tokenizer_id` 和 `tokenizer_revision` 固定计数所用 Qwen 资产。

`initial_mixtures` 生成初始候选，其函数参数如下。下面的 `count`、`temperature`、`strengths` 是当前库函数参数，尚不是 `main.json` 支持的额外字段。

| 参数 | 定义、默认值与影响 |
| --- | --- |
| `inventory` | 上述固定 DomainInventory，决定候选坐标顺序、先验与曝光约束。 |
| `budget` | 本轮总有效 token 预算，正整数；与库存使用相同 token 定义。 |
| `count` | 需要返回的不同且可行候选数量，正整数；按可负担的训练数确定，没有统一推荐数量。 |
| `seed` | NumPy 候选随机采样种子，默认 42；相同数据及依赖版本下固定以复现。 |
| `temperature` | token 库存构成先验时的指数 τ，正有限实数，默认 0.5；趋近 0 时先验更接近各域均匀，增大时更偏向库存大的域。 |
| `strengths` | Dirichlet 总浓度 λ 的采样区间 `(λ_min, λ_max)`，默认 `(0.1,5.0)`，满足 `0<λ_min≤λ_max`；较小 λ 更倾向集中配方，较大 λ 更靠近先验。 |
| `maximum_exposure` | 每个域的计划等效遍历上限 E，默认 4.0；候选超过即被拒绝。 |

记第 d 个域库存为 T_d，d 取 1 到 20；先验为 `p_d=T_d^τ/ΣT_j^τ`，其中 j 同样遍历 20 域。λ 在给定区间按对数均匀采样，参数向量为 `α_d=λp_d`，候选权重向量 w 从 Dirichlet(α) 采样。

每个 w_d 是域 d 在训练 token 预算中的份额，要求非负且总和为 1。总预算记为 B，则计划曝光 `e_d=B·w_d/T_d`，要求全部 `e_d≤E`。`check_weights(weights, inventory, budget, maximum_exposure)` 检查这些条件，并返回各域曝光；`weights` 的顺序必须与 `domain_ids` 完全一致。

来源、语言、质量桶、长度档与语义域分开记录。比较某一轴的贡献时冻结其他控制量；实际训练采样和 packing 还需记录实际曝光与 token 来源映射。

当前只有库存、约束与初始候选计算接口；正式域构建、Parquet token 数据与 Megatron 读取边界的接线、Proxy、Evaluation、Predictor 和训练包发布仍需完成相应项目适配。token 数据的正式版本保存为 Parquet，训练器必需的 `.bin/.idx` 仅作为可重建读取缓存。

## 向另一位贡献者或 Codex 交接

使用下面的任务记录，使接手者先读本指南和指定入口即可开始，不必扫描完整仓库：

| 交接项 | 填写内容 |
| --- | --- |
| 任务 | 新增来源 / 固定 L1 的新清洗方法 / 新组件，目标与预期变化 |
| 接入 | 允许修改的源码与 slot；短命令或 Python 入口 |
| 固定输入 | ArtifactRef 及 manifest SHA-256、参考 Pool、方法与版本 |
| 参数与标签 | 全部有效参数及定义/单位/依据；level、data_types、language 及依据 |
| 输出 | 主结果、排除、错误、逐条决定、lineage 与产物引用 |
| 验证 | 判定条件、实际执行模式、已完成证据和报告位置 |
| 等待项 | 尚未到位的 eval、执行器、模型、环境或准入门槛 |

接手后先核对输入身份、参数与执行边界。正式 eval 未提供时保留等待状态；发布始终产生新的方法、数据或 Pool 版本，并保留旧结果。
