# 从冻结 Pool 追踪到 Megatron token 区间

分域与分词各自创建一个 `ArtifactStore` application，在对应的 `Snapshot.work` 下写入产物。下面的两个 CPU 函数在调用 `snapshot.commit(metadata)` 之前校验文件、写入映射并更新传入的 metadata。遇到校验异常时，丢弃本次 attempt，修复输入后开启新的 attempt。

| 交接点 | 生成端写入 | 校验后产出 |
| --- | --- | --- |
| 分域、裁剪完成 | `raw/assignments/*.parquet`，每条保留文档一行，含字符串 `trace_record_id`、`domain_id` | `raw/domain_documents.parquet`，记录域、来源、来源快照、可用的来源版本和正文 artifact ID |
| 域索引写完 | 每域的 `<prefix>.bin`、`<prefix>.idx` 和 `<prefix>.documents.parquet`。最后一个文件由写入端按最终索引中的文档顺序记录字符串 `trace_record_id` | `raw/indexed_documents.parquet`，在分域映射上增加域内从零起算的 `document_index`、`token_start`、`token_count` |

1. 分域 application 的 inputs 包含冻结 Pool 的完整 `ArtifactRef`。Pool 的 `metadata.documents` 列出正文 artifact 引用，每份正文的 `data/*.parquet` 提供文档 ID、来源和来源快照。调用 `publish_domain_map(metadata, snapshot, pool_ref)`。metadata 提供 `pool_artifact_id` 和实际 `pruned_documents`（默认零），如需限制域数可传关键字参数 `expected_domains`。
2. 分词 application 的 inputs 包含同一 Pool 与前一步提交的分域 artifact。调用 `publish_index_map(metadata, snapshot, domains_ref)`。metadata 提供 `pool_artifact_id`、`domain_mapping_artifact_id` 和 `domains` 列表，每项形如 `{"domain_id": "math", "prefix": "raw/math", "token_count": 128}`。区间为域内半开 token 区间，起点加长度得到终点。空文档可有零长度，一个索引文档也可包含多个 sequence。

两个函数都在 `curator_pretrain.workflow_mapping` 中。独立检查域库存可调用 `curator_pretrain.workflow_index.read_domain_index(prefix, expected_tokens)`。它支持本仓库 NeMo writer 的 MMIDIDX v1 文本格式（uint16、int32），从索引长度、指针、文档边界和二进制文件大小核对库存。token 值和训练时实际消耗的 token 数需要在训练侧核验；同域内 ID 与正文的对应关系取决于写入端准确记录最终顺序。
