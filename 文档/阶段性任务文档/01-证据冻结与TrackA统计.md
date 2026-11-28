# 阶段 0：证据冻结与 Track A 统计

## 目标

保护已完成的 Track A 正式结果，并把现有窗口级 PPL 证据补成可用于 H0/H2/H4 的样本级统计。

## 输入

- 阶段性总结中列出的正式批次及独立复核文件。
- `ppl_windows.csv`、`resources.csv`、原始 NDJSON 和 environment JSONL。
- Track A manifest、模型/tokenizer 指纹和镜像 digest。

## 具体任务

- [x] 校验正式批次目录存在，计算原始结果、manifest、环境记录和报告的 SHA256。
- [x] 保存镜像 digest、Git revision、运行参数、设备状态和独立复核结果。
- [x] 建立只读的结果索引，记录每个 profile、数据集、样本和重复运行的覆盖情况。
- [x] 从原始记录生成样本级 FullKV/profile 配对表。
- [x] 计算 `joint_score`、EM、Token F1、历史一致性、correct-to-wrong、mean、q95、q99、CVaR 和 violation rate。
- [x] 按 TopiOCQA、QReCC、LongBench 和历史依赖标签分组。
- [x] 单独报告 PPL，明确 8K PPL 失败原因，不填零、不删除失败记录。
- [x] 生成 `track_a_quality_summary` 和缺失字段清单。

## 验收门槛

- 原始文件、manifest hash 和独立复核结果可重算。
- 每个进入主分析的样本都能追溯到 FullKV 与 profile 记录。
- 缺失、失败和未配对样本有明确计数。
- 报告不把 Track A 写成 vLLM 服务压力结果。

## 产物

- `track_a_evidence_index.json`
- `track_a_per_request_metrics.parquet` 或等价 NDJSON
- `track_a_quality_summary.md`
- `track_a_missing_data.md`

## 阻塞处理

若现有记录无法生成样本级质量分数，则保留 PPL 和资源结果，将 H0/H2 标为“部分支持”，不得为了补齐统计而修改原始记录。

## 下一阶段条件

结果索引、质量表和缺失字段清单完成后即可进入资产与压力 trace 冻结；二者可并行执行。

## 2026-11-28 实施结果

工具和统计交付已完成；结论范围受现有数据限制。正式批次 `track-a-small-formal-20261117T1059Z` 的 141 个源文件已建立只读 SHA256 索引，归档校验与独立复核关联正常，复算未发现缺失或篡改。

本地产物位于 `results/stage01/track-a-small-formal-20261117T1059Z/`：`track_a_evidence_index.json`、`track_a_sha256.json`、`track_a_per_request_metrics.ndjson`、`track_a_quality_summary.json/.md`、`track_a_missing_data.md`，以及冻结的 AI 规则、盲评输入、两遍评审、分歧和裁决。完整路径及 SHA256 见根目录 `pressure_trace_freeze.md`。

400 条回答完成第一遍 AI 评审，按数据集/profile 分层抽取 80 条（20%）作第二遍，79 条可作四字段 Boolean 比较，75 条一致（94.94%）；另有一条含未知判断。两遍由同一助手、同一会话完成，存在记忆偏差，不构成独立评审，更不是人工一致率。8 条历史判断保持未知；理由和证据引用保存在逐条记录中。

按冻结规则，FullKV joint_correct 主分析集合为 0，因此主尾部指标为 null，不能声称已证明质量风险。全样本敏感性分析每个 profile 有 78 个可配对检查点，缺失与失败另计。QReCC 30 条来源 hash 全部吻合，实测使用 Question，均与 Rewrite 不同，未重写历史输入。PPL 独立统计；早期 allocator 失败不混入正式质量结论。

后续进入阶段条件：接受 AI 替代人工的偏差与非独立复核限制；若需 QA 稳定性或 H4 结论，应另行设计重复测量与依赖强弱对照。本轮不补跑生成。Track A 是单请求 transformers 证据，不代表 vLLM 服务压力，也不作跨后端绝对排名。

最终审查修订：当前质量汇总和缺失报告位于同目录 `coverage-v2/`，增加由冻结配置与 manifest 驱动的预期/缺失记录计数；本批次每个 profile 预期 80、缺失 0。原报告保留，内容未覆盖。
