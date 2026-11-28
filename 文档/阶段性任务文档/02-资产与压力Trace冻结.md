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
