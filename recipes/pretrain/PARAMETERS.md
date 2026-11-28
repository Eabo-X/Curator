# 主流程参数与 Marin 对齐规则

本文件定义贡献者每一步需要填写或审查的参数。[main.json](configs/main.json) 是运行入口；[marin-profiles.json](configs/marin-profiles.json) 是 normalize、dedup、decontam 的集中语义配置。参考固定为 Marin `e19b29901a8da95c5898d38973448ecf61509fa2`，不是随上游 main 自动变化的默认值。所有有效配置、profile 内容与 SHA-256 进入运行记录和恢复校验。

## 对齐复查结论与明确差异

**核心语义数值已按固定 Marin 源码对齐；尚不能称为整条分布式生产流程完全等价。** 使用的处理层级和标签见 [LAYERS.md](LAYERS.md)；误删/漏检反面案例见 [README](README.md#marin-dedup误删和漏检的反面案例)。

| 范围 | 核对结果 | 使用边界 |
| --- | --- | --- |
| Normalize | 128 字符空白段、UTF-8 replacement/str、XXH3-128、源内 exact 对齐 | source Adapter 仍是 NeMo 的薄适配；源内 exact 的实际 GPU 集成待验证。 |
| Fuzzy 候选 | 字符 5-gram、286 分量、26 band、seed 42、原文前缀 500000 字符对齐 | 使用 pinned dupekit CleanText/签名/band 哈希，不能以 NeMo 默认 MinHash 直接替代。 |
| 最终核验 | word 3-gram、containment 0.75、256 小簇界、32 探针、512 posting、32 候选，文档/簇字符界对齐 | 不同字符/词/token 单位不可混用；生产拆分/分批尚未完整迁入。 |
| 去污特征与阈值 | n=13、stride=0、双换行段、overlap=0.5、普通 min hits=2、短 exact min words=3，对齐 pinned 内核 | 包括单特征/短记录 fallback；不保证语义改写或大小写变体都召回。 |
| Bloom 与 DF 数值 | capacity=50000000、FPR=1e-9；源内样本5000、比例0.005、min DF5；跨源每源样本1000000、min DF50、至少3源，对齐 | **DF 样本次序仍未逐样本对齐**：本项目按内容 ID/业务 ID 固定，Marin 从 normalized shard/row 顺序取样。此处仍是待完成的对齐工作；具体 drop set 和处理结果须对照后验收，不能视为已完全等价。 |
| 生产大簇 | 只复用了边界与核验内核，完整调度未迁入 | 上游采样 `stride=256`（每 256 行取样）、物化 `output_shards=8192`（输出分片数）、`groups_per_shard=8`（每片组数）、`split_ngram_size=5`（拆分签名字符长度）、`split_subdivisions=16`（细分数）目前**不是本项目已接线的可调参数**；触边报错。 |
| 语义域聚类 | 方法采用 Marin spherical K-means/余弦 average-linkage；配置细簇5000 | 最终20域是项目要求；参考默认视图40域，不能说域数与 Marin 相同。聚类执行器尚待迁入。 |
| Quality / Mix | 按项目选择 Nemotron-CC 或 CLIMB、percentile、CLIMB steps5–8 | 不要求匹配 Marin 质量或配比 recipe；模型和训练执行器待接，不把配置视为实验结果。 |

具名来源例外、实验 profile 允许明确偏离默认值，但必须记录原因、全部有效参数和独立验证。工程资源、重分片与并发不能悄悄改变处理语义。CPU 内核/契约检查也不能代替 Linux/Ray/GPU 端到端对照。

## 配置选择与来源差异

| 参数 | 定义、取值与使用规则 |
| --- | --- |
| `processing_profiles` | profile 文件路径；运行配置中为 `null` 时使用本 recipe 随代码发布的文件。复制工作配置到仓库外后，不需要复制默认 profile。要实验新策略时复制并填写新文件的绝对路径。 |
| `schema_version` | 运行配置与 profile 文件各自的结构版本，当前均为字符串 `1.0`；不同于数据层级语义版本 `2.0`。 |
| `reference_commit` | profile 对齐的 Marin 完整提交号；当前固定上述版本。修改参考提交需要迁移实现和重新验证。 |
| `default_profile` | 没有显式选择或来源绑定时使用的具名 profile，当前 `marin_default`。 |
| `defaults` | 一份完整的语义参数树，由 `normalize`、`dedup`、`decontamination` 三部分组成；下文逐项定义。 |
| `profiles.<name>.version` | 该具名策略的版本字符串。正文处理、保留政策或语义参数改变时发布新版本。 |
| `profiles.<name>.description` | 策略目的、适用数据及例外说明，不作为执行条件。 |
| `profiles.<name>.overrides` | 相对 `defaults` 的递归覆盖；未知字段报错，不能以拼错参数得到默认执行。 |
| `source_bindings` | `source_id → profile 名` 的声明式绑定。只用语义来源身份匹配，不匹配文件名、路径或 level。 |
| `sources[].processing_profile` | 当前来源显式选择的 profile；优先于 `source_bindings`，为 `null` 时按绑定、默认策略依次解析。最终选择及有效政策保存在记录和 manifest 中。 |
| `sources[].source_id` | 项目稳定来源身份；不是来源文档原始 ID。原始文档 ID 由 `id_field` 指定。不得通过改名规避政策。 |
| `sources[].text_field / id_field` | 原始 Parquet 中正文列和原始 ID 列的名称，默认分别是 `text`、`id`。新来源通常先修改这两项，不增加算法分支。 |
| `sources[].revision / files` | 来源可核实版本和实际输入分片列表。文件按内容 SHA-256 封存为 L0；不存在的版本不编造，填 `null` 并说明。 |
| `sources[].language / data_types / upstream_level` | 语种、实际内容类型列表和外部自报层级。它们不授予本地 L0–L4；完整定义及例子见 README 的标签表。 |

内置 `marin_default@1` 保留普通元数据并做源内 exact；`marin_bare@1` 只去掉正文视图中的异构附加字段，保留项目追踪列与原始 payload；`marin_no_local_exact@1` 明确关闭 normalize 中的源内 exact，后续全局 exact 仍执行；`marin_keep_fuzzy@1` 保留被标记的 fuzzy 记录，但仍执行检测、exact 和 eval 去污。

Marin 参考中的 16 个 fuzzy 保留来源绑定在 JSON 的 `source_bindings` 中。新增来源通常填写来源配置即可；新增例外要提交新 profile、原因与验证，不在 `dedup.py` 增加来源常量或 `if filename` 分支。异构 schema、页面拼接、专门文本提取属于不同问题：`bare` 不能代替缺失的来源 Adapter。

同一个比较 Pool 的所有来源共享 MinHash、核验和去污特征参数；当前加载器拒绝在一次跨源比较中混用这些规则。源内 normalize 的 `bare`、`drop_fields`、`dedup_mode` 和 fuzzy 保留政策可以逐来源配置。

旧的 `dedup.minhash`、`dedup.verification`、`dedup.max_whitespace_run_chars` 兼容配置若保留，必须与默认 profile 完全一致，否则报错。新工作配置优先删除这些重复值，只保留 `dedup.reference_commit` 与 `dedup.reference_pool_artifact_id`。

## L0 → L1：Normalize

语义配置位于 `defaults.normalize`；来源字段映射仍在 `sources`。

| 参数 | 定义与默认值 | 调整影响 |
| --- | --- | --- |
| `text_conversion` | 固定 `utf8_replace_else_str`：bytes 按 UTF-8、非法字节替换字符解码；其他非空值用 Python `str` 转为正文。 | 与 Marin 相同；不能把所有非字符串值当作错误过滤。缺失、`None` 或转换后纯空白进入完整 `rejected`。 |
| `max_whitespace_run_chars` | 连续 Unicode 空白段最多保留的字符数，正整数，默认 **128**；保留该段前 128 个原空白字符，不统一替换成空格。 | 在 normalize 时执行，随后重新计算内容 ID；不等到 Cleaner 才第一次执行。它不是 Qwen token 长度，也不保证对任意 tokenizer 无损。 |
| `dedup_mode` | `exact` 或 `none`，默认 `exact`；`exact` 在一个来源的全部已声明分片间按归一化内容 ID 去重。 | 不是仅对当前 batch 去重；重复项另存 Parquet。`none` 只关闭此步骤，不能关闭跨来源全局 exact。 |
| `bare` | 布尔值，默认 `false`；`true` 不把原始异构附加列提升到统一正文表。 | 有利于处理不同分片的异构 schema；原始文件与 `source_payload_json` 仍完整保留。 |
| `drop_fields` | 要从提升的辅助字段中去掉的列名列表，默认 `[]`。 | 只影响视图，不删除 L0；规范化 `id/text` 和项目追踪列不能因此丢失。 |

正文内容 ID 是 **XXH3-128(UTF-8 正文)** 的 32 位十六进制字符串，写入 `id` 和 `trace_content_hash`。项目 `trace_record_id` 仍由原始快照与记录定位生成；不同来源的相同正文有相同内容 ID，却有不同业务记录 ID。原始 ID 单独保留，不以内容哈希覆盖来源定位。

NeMo `BaseFileReader/ParquetReaderStage` 负责读入，薄 Adapter 处理映射与定位，`Modify` 压缩空白，`Score` 重算内容 ID，扩展后的原生 `ExactDeduplicationWorkflow` 完成源内全局分组；保留/排除仍用 `Filter` 和追踪 Writer。NeMo 原生 MD5 默认值不等于本项目 XXH3 规则。

## L1 → 去重后 L1：跨来源 Dedup

| 参数位置 | 定义与默认值 | 调整影响 |
| --- | --- | --- |
| `dedup.reference_pool_artifact_id`（运行配置） | 本轮固定原数据集 Pool 的已提交产物 ID，必须明确填写，不能以新来源自己冒充完整参考范围。允许当前语义的未评分 L1/L2。 | 管线对“候选来源＋参考 Pool”的并集产生独立新版本，原 Pool 不覆盖。方法 A/B 的背景 Pool 应排除被测 L1 自身；重叠业务 ID 报错。 |
| `minhash.ngram_size` | CleanText 后参与 MinHash 的连续**字符** shingle 长度，正整数，默认 **5**。 | 不是 word、Qwen BPE 或最终 containment 的单位；改变须重建特征并审计召回。 |
| `minhash.num_perms` | 每条 MinHash 的分量数，默认 **286**。 | 与 band 数联合决定候选概率与开销。 |
| `minhash.num_bands` | LSH band 数，默认 **26**；每 band 为 `286/26=11` 个分量。 | 签名长度须整除 band 数。 |
| `minhash.seed` | 原生特征随机化种子，整数 `[0,2^64)`，默认 **42**。 | 换 seed 就产生新特征版本。 |
| `minhash.text_cap_chars` | 在 CleanText **之前**取原始正文前缀的字符上限，默认 **500000**。 | 只限制签名视图，不截断保存正文；记录覆盖限制。 |
| `verification.rule_version` | 核验规则版本，固定 `containment_ngram3_v2`。 | 新规则使用新版本和验证报告。 |
| `verification.ngram_size` | casefold、空白切词后的连续 **word** n-gram 长度，默认 **3**。 | 不是签名用的字符 5-gram。 |
| `verification.minimum_containment` | 成员 distinct word n-gram 被代表包含的最低比例，范围 `[0,1]`，默认 **0.75**。 | 定向包含率，不是 Jaccard；改变需审计误删、漏检和效果。 |
| `verification.exact_scan_maximum` | 使用小簇精确比较的最大文档数，默认 **256**。 | 超过后使用受限索引，其候选上限会影响覆盖率。 |
| `verification.probe_ngrams` | 大簇中成员最多使用的稀有 word n-gram 探针数，默认 **32**。 | 与开销、召回有关。 |
| `verification.maximum_posting_length` | 优先使用的 posting 最大文档数，默认 **512**。 | 若所有 posting 都过长，参考规则仍保留它们，不是全部跳过。 |
| `verification.maximum_candidates` | 每成员最多代表候选数，默认 **32**。 | 先截候选再排除已移除代表，保持参考顺序。 |
| `limits.maximum_document_chars` | 每文档参与核验的前缀字符数上限，默认 **8388608**。 | 对齐 Marin `ClusterVerificationLimits`；不是其更早物化阶段的 64 MiB 上限。 |
| `limits.maximum_cluster_chars` | 单批核验文档前缀字符数之和上限，默认 **268435456**。 | 当前达到大簇分批边界时报错；不静默改用不同分批结果。 |
| `limits.max_cluster_size` | Marin 大簇拆分边界的文档数，默认 **100000**。 | 当前达到边界即停止等待大簇集成，不假装已复现生产拆分。 |
| `keep_fuzzy_duplicates` | 源级保留被标记 fuzzy 文档的布尔政策，默认 `false`。 | `true` 仍保存检测、核验和代表证据；不豁免 exact 和 decontam。 |

表中 `minhash/verification/limits/keep_fuzzy_duplicates` 位于 profile 的 `dedup` 下。精确代表以来源名、原文件序号、row group、行号及业务 ID 升序确定；核验以内容 ID 排序，相同内容的平局沿用这一来源顺序，防止 exact 与 fuzzy 选不同代表而把整组全部删除。

核验对少于 3 个 whitespace words 的非空文本使用整条 casefold 后文本作为单一 shingle；仅空白切词后为空时返回空集合。短文本/无空白语种的近重复召回须单独审计，不能自行改成字符或 Qwen BPE 核验后仍称同一规则。

候选图与最后删除是两个操作。主线复用 NeMo 原生分布式 exact、MinHash Stage 的 IO/lifecycle、LSH shuffle、bucket-to-edges 和 cuGraph connected components。Marin 的 Rust `dupekit` 实现补齐 CleanText、签名与 band 哈希差异，vendored 的 containment 内核补齐最终核验；不把 NeMo 的原生随机哈希默认值宣称为 Marin 等价。

当前追踪协调器仍有 100000 条记录硬上限，尚未移植 Marin 的生产大簇采样/拆分/分批物化；这些边界直接报错。参数对齐和内核回归不等于整套 Zephyr 与 NeMo 分布式执行已经等价，Linux/Ray/GPU 集成仍须验证。

## 去重后 L1 → L2：Decontam

语义配置位于 `defaults.decontamination`。

| 参数 | 定义与默认值 | 调整影响 |
| --- | --- | --- |
| `mode` | 当前固定 `word_ngram`。 | 不用普通子串或语义 embedding 替代这一去污标准。 |
| `ngram_length` | 空白切词后的 word n-gram 长度，默认 **13**。 | 不是 Qwen 分词。 |
| `stride` | 相邻起点额外跳过的位置数，默认 **0**，实际步长 `stride+1=1`。 | 当前只支持固定连续基线。 |
| `paragraph_delimiter` | 匹配块分隔符，默认 **双换行 `\n\n`**。 | 影响匹配分母和跨单换行的召回，索引与检测两端必须一致。 |
| `overlap_threshold` | 有效特征命中次数与有效特征出现次数之比下限，默认 **0.5**。 | 公共特征同时从分子、分母排除；不是不同特征数之比。 |
| `min_matched_features` | 普通分支所需不同命中特征哈希数，默认 **2**。 | 短记录和单特征例外由完整 Marin 内核处理，不能简化为永远至少两个命中。 |
| `min_short_exact_tokens` | 整条短记录精确兜底的最低 whitespace-token 数，固定 **3**。 | 不是三条命中证据；13-token 以下、至少含字母的完整短记录有保护规则。 |
| `feature_hash` | 固定 `blake2b_64_big_endian`，即 BLAKE2b 8-byte digest 按大端解释。 | 与 exact 的 XXH3、MinHash 的哈希家族独立。 |
| `estimated_feature_count` | 参考生产 Bloom 的容量估计，默认 **50000000** 个特征；对应上游名称 `ESTIMATED_DOC_COUNT`。 | 不是 eval 题目条数。上游辅助函数的 1000000 默认不是参考生产 recipe 的值。 |
| `false_positive_rate` | 未收录单个特征的 Bloom 目标误报概率，默认 **1e-9**。 | 不是整条文档污染判断的误报率；共享片段仍需证据审计。 |
| `common_features.source_sample_docs` | 每来源本地 DF 样本最多规划的行数，默认 **5000**。 | 实际选中的记录 ID 另存，不能每轮随机换样。 |
| `common_features.sample_order` | 项目适配固定为 `content_id_then_record_id`，每来源按归一化内容 ID、业务 ID 升序取样。 | Marin 从固定 normalized 分片顺序取样；本项目显式固定逻辑顺序，避免 NeMo 并行任务完成顺序、重分片或新运行目录改变样本。跨框架样本总体仍需对照。 |
| `common_features.source_common_fraction` | 本地 DF 共同特征比例阈值，默认 **0.005**。 | 本地阈值为 `max(source_common_min_abs, int(比例 × 非空样本文档数))`。 |
| `common_features.source_common_min_abs` | 本地共同特征最低文档数，默认 **5**。 | 与上项取较大值；DF 在一篇文档内只计一次。 |
| `common_features.global_sample_docs` | 每来源跨源 DF 样本最多规划的行数，默认 **1000000**。 | 不小于本地样本数；当前有界运行可取到的真实样本通常更少，须保存实际数。 |
| `common_features.global_common_min_abs` | 跨源累积 DF 最低文档数，默认 **50**。 | 还须满足最少来源数。 |
| `common_features.global_common_min_sources` | 跨源特征至少出现的来源数，默认 **3**。 | 全局 drop set 与每来源 drop set 取并集。 |

只统计命中 eval Bloom 的特征；纯数字/标点且没有 Unicode 字母的 n-gram 不进入特征空间。短整条记录、单特征文档、过滤后仅剩一个可用 n-gram，以及所有段都短时的整条回退都保留 pinned 内核行为。正式污染标记以内核返回的**致因命中集合非空**为准，不单独比较 max overlap。

DF 输入是本轮去全局重复前的固定比较快照；文件清单、样本 ID 与实际范围进入记录。参考 Pool 的数据版本和物理分片不同于 Marin 的源数据时，抽样总体可能不同，不能用相同默认数值声称输出逐字节一致。项目保留全部命中记录、逐条决定及 hash→target/eval ID 的 Parquet 索引，不只留参考 recipe 的每 shard 8 条样例。Bloom 缓存也保存成 Parquet binary 列，索引可从封存 eval 重建。

## Eval 联合清单与材料封存

| 参数/字段 | 定义与规则 |
| --- | --- |
| `eval_catalog` | 联合目录 JSON 路径；`null` 使用随 recipe 发布的 379 项联合目录。它只定义覆盖义务，不包含实际题目。 |
| `eval_manifest` | 实际评测文件封存清单路径；缺失时为 `null`，正式 decontam 不执行。 |
| manifest `schema_version / kind / status` | 当前 `2.0 / decontamination_eval_manifest / sealed`；模板固定为 draft，填写模板不自动成为 sealed。 |
| `eval_suite_id / revision / catalog_sha256` | 实际评测集合身份、版本及被覆盖目录的 SHA-256。更换目录需重新核对完整材料。 |
| `targets[].target_id / scope_sha256` | 目录目标身份及该完整目录项的内容指纹；每个必需目标恰好一项，不能跳过 best-effort 项。 |
| `coverage / expected_records` | 完整范围声明必须为 `complete`，并给出该目标完整实例的正整数记录数。Micro210 的 10 题不能冒充完整 benchmark。 |
| `scope_details` | 非空结构化范围说明：实际 dataset、split、叶任务/题型、语言、长度、生成 seed/版本等，按任务适用字段填写。 |
| `coverage_report.path / sha256` | 人工核对完整范围的 JSON 报告及其 SHA-256，路径相对 manifest 目录。报告须含相同 `target_id/scope_sha256/expected_records`、`scope_details_sha256=digest(scope_details)` 和 `status=scope_reviewed`；这里的 digest 是规范 JSON 的 SHA-256。程序验证声明一致性和计数，完整任务语义仍需人工报告审查。 |
| `files[].target_id / path / sha256` | 文件所属目标、实际 Parquet 相对路径及原始文件 SHA-256，不能越出 manifest 目录或重复计算同目标的一个文件。 |
| `files[].dataset_id / revision / split` | 真实数据集身份、固定版本及 split，必须填写。不能从目录名称猜测。 |
| `files[].extraction_policy_version` | 选择题目、选项、答案、上下文等待匹配字段的提取策略版本。变更提取范围需重建索引。 |
| `files[].text_field / record_id_field / record_count` | 实际正文列、稳定 eval ID 列及 Parquet 真实行数。正文、ID 非空；同一目标内 ID 唯一，各文件总行数须等于完整 expected_records。 |

项目的 34 项具名要求、7 类留出集与 Marin 参考联合为 **379 个必需目标**。`eval-catalog` 查看义务，`eval-template --output ...` 只生成仓库外的 draft，`eval-check --manifest ...` 验证材料完整性。检查通过仍不是模型评测或训练准入通过。实际去污会封存使用的 Parquet 字节，并保留全部证据索引；缺少实际材料时不替换成样例 benchmark。

## L3 正文 → L3 Tokenized：训练分词时机

运行配置的 `tokenization` 独立于评分器和 embedding 模型的内部 tokenizer。

| 参数 | 定义、默认与作用 |
| --- | --- |
| `input_level` | 固定 **L3**：评分和 20 域聚类均已合并完成。L0/L1/L2 不发布训练 tokenized 语料。 |
| `tokenizer_id` | 训练 tokenizer 的 Qwen 仓库身份，模板为 `Qwen/Qwen3.5-0.8B-Base`；使用前验证实际资产。 |
| `tokenizer_revision` | 固定 tokenizer 资产 revision，模板 `null`，实际执行前必须补齐。不能仅用浮动 main。 |
| `tokenizer_assets_sha256` | 完整 tokenizer 文件集合的版本化校验清单指纹，模板 `null`；写入 tokenized 产物。 |
| `add_special_tokens` | 调用 tokenizer 时是否自动加其特定 special tokens，布尔值，默认 `false`。 |
| `append_eod / eod_token_id` | 是否在完整文档末尾加 EOD，默认 `true`；实际 EOD ID 从固定 Qwen 资产读取，模板 `null`，不臆造编号。避免与自动 special tokens 重复。 |
| `truncate` | 当前固定 `false`，保存完整文档 token 序列；截断是新的派生数据方法，不能用库存计算悄悄完成。 |

L3 分两种独立 representation：**`text` 是未训练分词的 Parquet 正文；`tokenized` 是从它派生的 Parquet `input_ids/token_count` 表。** 两者均为 L3，不能因分词升为 L4。Tokenized manifest 必须指向 `text_parent_artifact_id`，继承同一评分、20 域、dedup/eval 证据，并逐文档保留业务 ID、内容 hash、质量结果和域；`token_count` 精确等于 token 列表长度，开启 EOD 时末 token 必须一致。ID 宽度支持完整 Qwen 词表，不能假定 uint16 足够。

评分前后的 Qwen **长度统计**可能需要临时编码，以便构造 token 加权 percentile；它只产生不授予 level 的计数属性，不发布训练 `input_ids`，也不改写原 L2。分类器、encoder 继续使用各自 checkpoint 配套的内部 tokenizer。只有联合 L3 正文发布后，才物化正式 Qwen tokenized 表；packing/sequence sampling 在训练 loader 的独立边界处理。

当前已加表示和提交校验，实际 L3 评分/聚类联合出口、Qwen tokenizer Stage 与 trainer cache 适配仍待接入。`.bin/.idx` 如训练器需要，仅由 L3 tokenized Parquet 重建为缓存；正文版继续保留。

## 执行资源、恢复与效果参数

`execution.backend` 选择 `xenna/ray_data` 用于普通 Stage，`executor_config` 原样传入所选 NeMo 执行器。原生 exact/LSH/CC 使用 NeMo 要求的 `RayActorPoolExecutor`；不能强行塞给普通 map executor。当前 dedup 资源采用该执行器默认配置，资源调优接口需随 Linux 适配补齐，不能伪称已支持未接线选项。

`limits.max_records` 默认为 5000、允许 1–100000 条；`limits.max_input_bytes` 默认为 67108864 bytes。它们是本 recipe 当前协调器上限，不是抽样或语义删减开关；参考 Pool 也计入合流记录上限。`--resume-run-id` 只在代码、依赖、所有有效配置、profile、输入引用完全相同时恢复；改变操作需新运行。`--from-l0` 选择封存原件重新 normalize，`--from-l1` 选择固定统一记录重新 clean；两者不能同时指定。

质量与 Data Mix 的模型参数、percentile、20 域、token inventory、Base checkpoint、有效预算、seed、曝光限制继续见 README 共用参考。CPT 和 from-scratch 分组验证，不能混合拟合 Predictor。所有改变正文、筛选、评分或采样行为的 profile/组件仍须完成算法对照、管线集成、配对 Proxy/CPT 与独立复验，程序可运行不等于已发布的策略。

参考源码：[Normalize](https://github.com/marin-community/marin/blob/e19b29901a8da95c5898d38973448ecf61509fa2/lib/marin/src/marin/datakit/normalize.py)、[生产 recipe](https://github.com/marin-community/marin/blob/e19b29901a8da95c5898d38973448ecf61509fa2/experiments/datakit/reference_pipeline.py)、[Decontam](https://github.com/marin-community/marin/blob/e19b29901a8da95c5898d38973448ecf61509fa2/lib/marin/src/marin/datakit/decon.py)、[DF 配置](https://github.com/marin-community/marin/blob/e19b29901a8da95c5898d38973448ecf61509fa2/experiments/datakit/decontam/config.py)。
