# 阶段 0：证据冻结与 Track A 统计

## 目标

保护已完成的 Track A 正式结果，并把现有窗口级 PPL 证据补成可用于 H0/H2/H4 的样本级统计。

## 输入

- 阶段性总结中列出的正式批次及独立复核文件。
- `ppl_windows.csv`、`resources.csv`、原始 NDJSON 和 environment JSONL。
- Track A manifest、模型/tokenizer 指纹和镜像 digest。

## 具体任务

- [ ] 校验正式批次目录存在，计算原始结果、manifest、环境记录和报告的 SHA256。
- [ ] 保存镜像 digest、Git revision、运行参数、设备状态和独立复核结果。
- [ ] 建立只读的结果索引，记录每个 profile、数据集、样本和重复运行的覆盖情况。
- [ ] 从原始记录生成样本级 FullKV/profile 配对表。
- [ ] 计算 `joint_score`、EM、Token F1、历史一致性、correct-to-wrong、mean、q95、q99、CVaR 和 violation rate。
- [ ] 按 TopiOCQA、QReCC、LongBench 和历史依赖标签分组。
- [ ] 单独报告 PPL，明确 8K PPL 失败原因，不填零、不删除失败记录。
- [ ] 生成 `track_a_quality_summary` 和缺失字段清单。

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
