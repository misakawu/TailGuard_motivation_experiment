# 阶段 1：资产与压力 Trace 冻结

## 目标

建立 Track B 可复现的输入资产和 SharedGPT 压力 trace，避免压力实验依赖临时筛选结果。

## 具体任务

- [ ] 核验 Qwen 模型、Tokenizer、chat template、TopiOCQA、QReCC、LongBench 和 SharedGPT 的来源、revision、大小和 SHA256。
- [ ] 为实际使用的每项资产生成 `asset_manifest.json`。
- [ ] 从 SharedGPT 筛选 60 条背景 session 和 20 条人工审核 target session。
- [ ] 校验消息角色严格交替、会话长度覆盖目标档位、无空消息和异常编码。
- [ ] 为每条 session 保存消息 hash、token 数、prompt token ID hash 和筛选参数。
- [ ] 生成 Low/Mid/High 压力候选 trace，保留会话到达顺序和目标请求标记。
- [ ] 冻结输入 manifest，禁止 Track B 运行期间修改样本或顺序。

## 验收门槛

- 60 条背景和 20 条 target 均有稳定 ID 与内容 hash。
- 同一 manifest 重复生成结果完全一致。
- 所有正式输入的 token hash 可在 Track A/Track B runner 中复核。
- SharedGPT target 只用于补充历史一致性，不进入主要 EM/F1 gold 统计。

## 产物

- `data/manifests/sharedgpt_pressure_v1.jsonl`
- `data/manifests/sharedgpt_targets_v1.jsonl`
- `data/asset_manifest.json`
- `docs/asset_inventory.md` 更新记录
- `pressure_trace_freeze.md`

## 阻塞处理

若 SharedGPT 无法稳定筛选，先使用已核验的人工构造压力 trace 进行环境 smoke，并把真实自然会话压力标记为未完成；不得混用未冻结的候选数据。

## 下一阶段条件

资产 manifest 和压力 trace 完成 hash 冻结后，进入 Track B 环境与 smoke。

## 2026-11-28 实施结果：未完全通过

资产盘点已交付：`data/asset_manifest.json` 记录 10 项资产，共 16,437,997,440 bytes，包含文件级 SHA256；模型、tokenizer、模板指纹与正式批次一致。来源或 revision 无法恢复的字段保留 unknown。库存见 `docs/asset_inventory.md`。

SharedGPT 本地文件实际是 NDJSON，包含 79,107 条成对 human/assistant 会话片段。18,700 个来源会话 ID 存在多片段；不假定片段顺序，不拼接，同一来源会话只允许一个独立合格片段。筛选结果为 0：77,894 条不满足轮数/角色/内容/编码，995 条不满足长度及 128 token 预留，216 条代码或重复垃圾，2 条完全重复。没有放宽门槛或补造样本。

`results/stage02-staging/` 保存候选、筛选覆盖和正式 tokenizer 复算元数据。`data/manifests/sharedgpt_pressure_v1.jsonl` 与 `sharedgpt_targets_v1.jsonl` 是空的缺失证据，**不是已验收工作负载**；配套 `sharedgpt_pressure_coverage_v1.json` 标记 complete=false。没有合格 target 可供 AI 审核，没有生成三档正式调度。

调度生成函数已实现：完整 60/20 输入才可生成 seed=42 的共同排列及 target 标记，Low=并发1/1000ms，Mid=4/250ms，High=8/0ms；不完整输入明确拒绝。它们仅是候选档位，需要后续 Track B 测量才能定义真实资源压力。

全部输出 hash 和限制见 `pressure_trace_freeze.md`。相同冻结候选和审核输入重建的空 manifest 字节一致；这不等于完成了 60/20 可复现验收。下一阶段阻断条件：提供可追溯且满足原始门槛的真实本地会话，四档各有至少 20 个独立会话，并完成每档 5 条 target 的冻结 AI 审核，方可重新冻结完整 trace 和调度。AI 审核代替人工是用户指定偏差，不能标为人工验收。
