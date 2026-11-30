# L0 → L2 的分片、资源与吞吐

先运行 `python -m curator_pretrain scale-plan --config /absolute/path/main.json`，再运行对应停止点的 `preflight`。前者统计所有原文件的物理字节数；Parquet 额外只读 footer，报告编码未压缩体积、行数和 row group。非 Parquet 不解码，其记录数、解码体积和 row group 指标为 `null`，不能当作零；JSONL 的记录预算由后续 `preflight` 有界扫描。格式适配阻塞项适用于 normalize 及之后，不阻止原格式 L0 封存。规划不启动作业，不授予复用或入池资格。

`--footer-workers` 是并发文件元数据读取线程数，整数 1–32，默认 4。共享盘先从少量并发开始，按元数据延迟调整。待处理 future 最多为 `2 × footer_workers`，不会一次提交所有文件。`--file-details` 是每来源按路径排序保留的文件明细数，范围 0–1000，默认 32；明细省略不影响完整物理字节数或已知 Parquet 指标的汇总。原配置的文件清单仍驻留内存，规划器不替代外部输入 manifest。

**当前主线仍是有总量保护的集成路线。** 默认 `max_records=5000`、硬上限 100000、`max_input_bytes=67108864`；Marin 需要多个 normalized 分区时仍停止。不是把这些上限调大，就已经获得分布式去重、全局排序和验收 join。不要对大语料逐文件运行独立 dedup 后拼接成 L2。

## 三种粒度分别控制什么

| 粒度 | 定义、用途与当前实现 |
| --- | --- |
| Marin 逻辑分区 | 同一来源的 normalize 输出布局。固定版本按原始文件总体积计算 `max(1, total_bytes // target_partition_bytes)`，其中默认 `target_partition_bytes=268435456` 字节；按内容 ID 分组、排序并执行来源内 exact。它影响后续 DF 的 shard/row 前缀采样，不能为了多占 CPU 改变。 |
| 执行任务 | 当前用 NeMo `FilePartitioningStage(files_per_partition=1)` 为每个完整文件建立任务，按实际文件大小 `task_weight` 从大到小提交，大小相同按路径稳定排序。发布仍按预声明 partition ID 验收和排序，原 locator/DF 布局不由完成先后决定。压缩文件大小只是工作量近似；Xenna/Ray Data 不会因此自动采用 RAFT 的加权批分配。文件少于可用 worker 时，多申请 CPU 不会自动拆任务。 |
| 读批与 row group | Parquet row group 是文件内编码单元；读批是迭代器每次交付的行数。NeMo `ParquetReaderStage.iter_file_batches` 支持按原始 row-group 索引逐批读。它减少瞬时副本，**不会**生成独立调度任务、改变原始 locator 或移除整来源的总量上限。 |

L0 是不可变原件。若确需重写文件布局，创建派生版本并保存原文件、row group、row index 的映射，不覆盖已有 L0。已有 L1 的 normalized shard/row 顺序也不能任意重排；Marin 的 common-feature DF 使用冻结布局下的每来源前缀，而不是随机抽样或按内容哈希选样。

Parquet footer 的 `total_uncompressed_size` 是列编码未压缩字节数，不是 Python 对象、Arrow buffers 或 worker 的真实 RSS。高压缩率、长正文、嵌套列、超大单行和单个超大 row group 都要单独检查。每批 1024 行不能保证每批小于某个字节数。

## 已接入的优化

- normalize 的 Parquet 分支通过原生 NeMo Reader 的 Arrow 批接口消费文件，复用同一个已打开的 footer；不再先创建整文件 Pandas、整文件 Arrow 和整文件 Python list。未压缩 JSONL/NDJSON 分支逐物理行读取，保留原文件字节偏移；验收仅缓存被引用行的偏移，不为全部原始行创建索引。最终规范化结果及当前发布检查仍有总量边界。
- 一次 select 只读取输入一次，复用原生 `Filter`、`Modify`、`ParquetWriter` 产生保留、排除及决定记录。三个 channel 继续分别验收；任一缺失、重复或数量不守恒都拒绝发布。
- 内容 XXH3 通过原生 `Score` 计算一次，再用 `Modify` 复制到两个身份字段；不会用其他哈希替代 Marin 的内容 ID。
- 属性 join 在 worker 初始化时推断每列 Arrow 类型，在处理每批时只检查和提取本批 ID。避免每批重新扫描全量属性、重建全量 key set。
- MinHash 输入的字符前缀与 LSH 的 band 十进制键改用 Arrow 原生内核，减少逐文档 Python 字符串和 uint64 列表副本。前缀仍在 CleanText 之前，band 编号、完整 uint64 十进制值和原 cuDF index 保持不变；没有替换 dupekit 哈希、签名、候选与 containment 算法。
- 去污 common-feature 统计消费按原 shard/row 顺序的迭代器，不再把所有正文按来源另存一份。局部/全局 DF、空文档的采样位置、阈值、证据输出顺序保持一致。计数器、采样证据和 Bloom 仍有内存成本。
- 流式追踪读取在开始和结束重新校验产物。完整性校验、排除记录、失败 attempt 及父子关系均保留；不靠关闭这些检查换吞吐。

新增工程参数：

| 参数 | 定义、单位、默认值与影响 |
| --- | --- |
| `execution.parquet_batch_rows` | normalize 原始 Parquet 解码批次最多交付的行数；正整数，默认 **1024 行**。增大可减少 Python/Arrow 交接，通常增加瞬时内存；不改变数据选择规则。 |
| `execution.arrow_use_threads` | 正式主线文件 Reader 是否启用 Arrow 文件解码线程；布尔值，默认 **false**。外层已经并行处理文件时，关闭可避免每个 worker 再展开多核解码；单 worker 的吞吐是否改善须实测。不是全局线程池大小，也不控制 GPU/Rust 内核。 |
| `--file-details` | `scale-plan` 每来源保留的文件明细条数；0–1000，默认 **32**。按路径取前缀，超出时标记截断；全量统计与最大文件/row group 不因明细上限而截断。 |
| `--footer-workers` | `scale-plan` 的并发 footer 读取数；1–32，默认 **4**。仅影响只读规划，不改变正式 recipe。 |

这几个参数不改变 Marin 的算法默认值；进入运行配置或规划报告。改变配置建立新 run，恢复既有 run 时必须使用原配置和代码。

## Normalize 的兼容性修正

0.7.1 的 raw Parquet normalize 按固定 Marin/Zephyr Reader 读取全部物理列，包括 Pandas 元数据标成索引的列。旧路径经过 `pd.concat(ignore_index=True)` 会丢掉这些索引列；这不是应当保留的 Marin 规则。新批读与 pinned `iter_parquet_row_groups` 的实际记录值对照，普通列同时与旧 Reader 对照。`bare/drop_fields` 等 profile 仍决定后续字段映射；原始 L0 不改写。

项目 Stage 与 Parquet 写出的交接还会移除 schema 中的 `pandas` 解释元数据，保留全部物理字段、值与其他 schema metadata。Pandas 2.2 的 `list<...>[pyarrow]` 等 dtype 元数据不能可靠地再次解析；只换读批仍会让 `data_types`、嵌套属性或空批次在后续转换时报错。该适配限定在项目 Stage，不改变 NeMo `DocumentBatch` 的全局接口。

这属于明确的兼容性修正，不能写成所有输入都与旧版本相同。若既有 L1 经旧路径丢失索引列，从同一冻结 L0 用新代码创建新 L1；旧产物保持原件，不把旧结果改标新版本。之后仍按完整的 dedup/decontam、L3 和训练验收边界推进。

## CPU 与 GPU 的执行边界

CPU 承担接入、Parquet 解码、规则处理和 DF 等工作。当前主线复用 NeMo GPU exact/fuzzy 组件；只要来源 profile 的 `normalize.dedup_mode=exact`，即使停止在 normalize/clean，也需要 CUDA exact 环境，`preflight` 会检查。CPU 核数不能替代 GPU 显存、shuffle 或 connected-components 的资源。不能为了让 CPU 检查通过而把来源改成 `marin_no_local_exact`；该 profile 是版本化处理策略，只在来源政策允许时使用。

Arrow 前缀与 band 键只减少 CPU 中间对象；dupekit、主机到 GPU 传输、GPU shuffle 和最终核验仍需分别测量。一个 CPU 算子的加速比不是 GPU 或整条管线的加速比。

## 多核调度与存储

设可分配 CPU 为 `C`，可供本阶段使用的内存为 `M`；单 worker 所需 CPU 为 `c`，实测峰值内存含安全余量为 `m`；共享盘允许的有效并发为 `I`，本阶段可独立执行的任务数为 `N`。worker 数 `W` 应满足 `W ≤ min(floor(C/c), floor(M/m), I, N)`。内存量必须用同一单位；不要用机器总内存替代任务的 cgroup 限额。固定 Marin normalize 的资源参考为 **2 CPU / 32g RAM / 10g disk 每 worker**；当前 NeMo 的 Stage 资源声明并不会自动继承这份 Zephyr 配置。

- Xenna 的 `cpu_allocation_percentage` 是供 pipeline 使用的 CPU 比例，原生默认 **0.95**；`execution_mode` 选择 `streaming/batch`，默认 **streaming**；`autoscale_interval_s` 是 streaming 自动调整资源的间隔，默认 **180 秒**。Stage 用 `num_workers()` 固定总 worker 数，或用 `num_workers_per_node()` 声明每节点数量，二者互斥，默认均为 `None`、由后端分配。当前 NeMo 没有接线 `executor_config.max_workers_per_stage`，项目配置会拒绝这个键，不能把它当并发上限。不要把 Xenna 的键复制进 Ray Data 配置后假设生效。
- Ray Data 的 worker 池由 Stage 的 `num_workers()`、`num_workers_per_node()`、`ray_stage_spec()` 和 `Resources` 控制；当前项目不接受一个通用的“256 workers”键来代替这些接口。NeMo 的 `Resources.cpus` 是调度请求，不是对 Python/Rust/BLAS 子线程的硬限制。
- 在启动进程前按实际内核控制 `OMP_NUM_THREADS`、`MKL_NUM_THREADS`、`OPENBLAS_NUM_THREADS`、`RAYON_NUM_THREADS`；这些分别控制对应 OpenMP、MKL、OpenBLAS、Rayon 线程池，未设置时沿用各库默认。先测每进程单线程，再评估内层并行，避免外层 worker 数乘以内层线程数。
- 监测 cgroup 的 `anon`、`file`、`inactive_file`、OOM 事件及 swap，而不只看 `memory.current`；文件缓存占满 cgroup 不能直接解释为同等数量的不可回收进程内存。
- 共享盘小文件和大量 stat/open/close 可能先于带宽饱和。合并写出的工程优化必须保留 logical shard、文档 locator、所有决定和确定性顺序；不能合并后悄悄改变 DF 采样。限制同时打开的 writer；不让所有 worker 同时扫描整个文件目录。
- 默认数据、代码、缓存、日志、临时文件和恢复状态位于个人 `/mnt/shared/user/<用户名>/`。只有本任务实测存在高频反复热读，才选择具体热读对象放到个人 fastshared，记录依据、原件 SHA 和缓存路径；不默认把所有产物迁过去。
- 团队目录只在明确授权的具体路径和产物范围内写入。本任务的评测下载授权仅覆盖 `/mnt/shared/team/Data/Curator/eval_bench`，不能扩大到 L0–L4。

## 依赖兼容性

对齐 Marin 的方法和超参数，不等于复制其整套 Python 环境。例如 Marin 的 eval 环境固定 Pandas 2.2.2，而 NeMo 使用的 Ray Data 2.57 及以上要求 Pandas ≥ 2.2.3；强行合并会导致依赖解析冲突。执行环境以当前 NeMo 的依赖约束和锁文件解析，外部 eval 提取器使用单独环境并记录版本。不要通过忽略依赖检查混装；CPU 测试也不能替代 cuDF、dupekit 和 GPU 生命周期验证。

Xenna 监控依赖 Ray State API，需要 `ray[default]` 及可用的 dashboard 服务。直接 `ray.init(include_dashboard=False)` 会让 State API 查询失败；NeMo `RayClient(include_dashboard=False)` 只关闭 Prometheus/Grafana 发现，不等于关闭 Ray dashboard。连接现有集群时核对实际服务状态。

## 完成大规模 L0 → L2 前仍需接通

| 环节 | 所需工作与保持的验收边界 |
| --- | --- |
| normalize 多逻辑分区 | 用 NeMo/Ray 的 shuffle、外部排序组合固定 Marin 的内容 ID 分组、排序及代表策略；与 pinned Marin 输出、分区布局和后续 DF 样本对照。不能逐文件独立 exact。 |
| 全局 exact / fuzzy | 把文档及排名映射保持在分片表中，复用 NeMo 的 exact、MinHash/LSH、shuffle、CC 和移除能力；Marin 的哈希内核与 containment 核验不换。当前 driver 仍持有完整有界文档/属性列表。 |
| 极大重复簇 | 按 Marin 上限和候选规则处理，保存 fallback、截断与未决记录；不因 worker 变多就改候选上限、代表顺序或把超限簇当 singleton。 |
| 全局验收与 join | 原始 cohort、保留/排除、exact/fuzzy/decontam 证据需分区反连接、全局唯一键与数量守恒验证；不能用抽样校验或局部去重代替。 |
| 公共 eval 索引 | 冻结相同 eval、提取版本、DF 策略和 Bloom；按阶段/worker 复用只读索引。并行索引构建要保留逐输入完成证据、self-match 和全局 feature 合并。 |
| 文件与索引 I/O | PR #1 的批量列校验与来源更新规划、PR #3 的按来源流式分片/磁盘索引可作为接入基础；它们尚未合入当前主线，必须先适配现有发布契约。 |

完成上述接线并做 Linux/Ray/实际数据验证以前，不能把当前 smoke/reference 结果写成“TB 级 L0 → L2 已验证”。

## 性能验收与 Marin 复核

对于上述明确修正以外的纯性能调整，固定同一 L0、原始参考 Pool、真实 eval manifest、Marin commit、profile、MinHash/LSH seed、代表顺序及 DF 样本。比较 worker 数、读批、文件布局或内核实现时，保留/排除 ID 集、原因、正文内容哈希和去污命中必须一致。配置或逻辑分区变化须记录新版本；参数一致还需要检查实际行为一致。

每阶段记录耗时、输入/输出字节与记录数、吞吐、p50/p95/p99 任务时长、最大 RSS、OOM、读写带宽、元数据操作、spill 字节、打开文件数、重试和尾任务。吞吐明确用 documents/s 或输入字节/s；测试数据、缓存冷热状态、资源和测量范围一并记录。单算子的改善不能当作整条 pipeline 的加速比。

先跑边界样本与失败注入，再跑单节点 1/2/4/8 worker，看到 I/O、内存或尾任务限制后再扩节点。关闭验收、降低去污范围、改变 MinHash 参数、随机替换 DF 样本或丢弃失败分片，都不是性能优化。
