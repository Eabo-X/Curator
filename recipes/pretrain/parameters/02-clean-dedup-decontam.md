# 阶段②：清洗 → 跨源去重 → Eval去污

建议值由 [02-clean-dedup-decontam.json](../configs/stages/02-clean-dedup-decontam.json) 加载。完整定义、单位及误删漏检提醒见[Dedup参数](../PARAMETERS.md#l1--去重后-l1跨来源-dedup)、[Decontam参数](../PARAMETERS.md#去重后-l1--l2decontam)与[源码比较](../MARIN_ALIGNMENT.md)。

| 参数组 | 定义、建议值与修改边界 |
| --- | --- |
| `rules` | 默认null，即不附加启发式过滤。选用`nemo_heuristic_rules@1`时，filters中每项阈值、适用语种/类型、输出分数均需登记，使用[原生规则定义](../PARAMETERS.md#可选-rule-based-过滤原生-nemo-规则)。这些不是Marin默认质量规则。 |
| `dedup.minhash` | 字符5-gram、286签名分量、26个band（每band11分量）、seed42；原文先截前500000字符再CleanText。text_cap_chars=null表示不截签名视图；不改写保存正文。 |
| `dedup.verification` | rule_version=`containment_ngram3_v2`；casefold后word 3-gram；成员集合被代表包含比例至少0.75。exact_scan_maximum=256是小簇文档数界；probe_ngrams=32是稀有特征探针数；maximum_posting_length=512是优先posting长度界，maximum_candidates=32是排除已删代表之前的候选数界。不能改成Jaccard或把Qwen token当word。 |
| `dedup.limits` | maximum_document_chars=8388608是每篇核验正文前缀字符上限；maximum_cluster_chars=268435456是核验批字符预算；max_cluster_size=100000是物化簇文档界。完整生产拆分/分批仍未接通，触界停止，不能当singleton放行。 |
| `dedup.keep_fuzzy_duplicates` | 默认false；Marin登记的来源例外为true，仅允许保留fuzzy标记，exact和eval去污继续执行。按profile选择，禁止按文件名写算法分支。 |
| `decontamination.mode / feature_hash` | 固定word_ngram / blake2b_64_big_endian；特征使用whitespace words，匹配不使用Qwen token。 |
| `ngram_length / stride / paragraph_delimiter` | 默认13词、stride=0（每个位置均取）、双换行分段；单换行仍可处于同一段。 |
| `overlap_threshold / min_matched_features` | 默认0.5/2，即段落有效特征命中比例下限及不同命中特征最少数；整条单特征与短exact fallback按迁入内核处理。 |
| `min_short_exact_tokens` | 最少3个whitespace words才生成短整条exact特征；纯数字/符号特征跳过，不增加语义召回。 |
| `estimated_feature_count / false_positive_rate` | Bloom容量估计50000000个特征、单特征目标FPR=1e-9；不是文档误删率保证。 |
| `common_features` | 每来源固定normalized顺序前5000行作局部DF；阈值max(5,floor(0.005×实际非空样本数))。全局每源前1000000行、DF至少50且至少3来源。sample_order固定normalized_shard_then_row；单文档内同特征只计一次，公共特征在匹配两端同时排除。 |
| `eval_reference.batch_rows` | 将封存参考文件转换为受保护Parquet表时，每批最多行数，默认1024；只控制写批，不改变受保护正文或eval范围。 |

同一参考Pool的MinHash、核验与去污参数必须一致；来源差异通过profile的明确例外表达。修改算法阈值属于新方法实验，不能混用旧结果。详细数值定义由PARAMETERS维护，此页负责阶段入口与建议值位置。

Eval分三份：原始文件保留原字节；参考表固定benchmark、record_id、split、revision、提取版本与protected_text，独立于训练采样池；命中、排除和决定保存Parquet证据。Verifier/提取方式按每个benchmark固定，未完成物化/覆盖验收时等待，清单存在不等于可以开始去污。两项检查完成并验收后才发布无评分、无聚类的L2。
