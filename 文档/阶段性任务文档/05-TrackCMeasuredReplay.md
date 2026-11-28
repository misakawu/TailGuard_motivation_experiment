# 阶段 4：Track C Measured Replay

## 目标

用 Track A 的每请求 profile 测量和 Track B 的真实 arrival/resource trace，比较不同 KV 管理策略的尾部质量与资源可行性。

## 输入

- `track_a_per_request_metrics`
- Track B 冻结的 arrival trace、内存预算、KV token 和成本字段
- 统一的 profile 名称、失败标记和质量阈值

## 具体任务

- [ ] 校验 replay 输入只包含实测行，拒绝缺失 profile 或伪造测量值。
- [ ] 运行 `full_only`。
- [ ] 运行 `exact_offload`。
- [ ] 运行 `static_lossy`。
- [ ] 运行 `utility_dynamic`。
- [ ] 运行 `uncalibrated_dynamic`。
- [ ] 运行 `quality_oracle`，仅作为上界，不作为可部署策略。
- [ ] 对每个策略报告选择次数、profile 分布、质量损失、q95/q99、CVaR、violation rate、失败/等待和资源超预算次数。
- [ ] 检查策略只能读取决策时可用信息；只有 oracle 可以读取当前请求真实 loss。
- [ ] 生成策略差异表和典型失败案例。

## 验收门槛

- 所有策略读取同一 trace、同一实测表和同一成本字段。
- 回放时延明确标为 replay 估计，不写成 live vLLM 端到端时延。
- `quality_oracle` 与非 oracle 策略权限边界通过测试。
- 缺失测量、失败请求和超预算行为均有明确处理。

## 产物

- `track_c_replay_results.jsonl`
- `track_c_strategy_summary.md`
- 策略选择与尾部风险表
- 典型请求案例和失败分析

## 下一阶段条件

所有策略完成同一 trace 回放，且结果能回溯到 Track A/B 原始记录后，进入最终分析与发布。
