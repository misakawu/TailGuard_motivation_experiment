# 阶段 3：Track B 真实压力实验

## 目标

在冻结的 SharedGPT trace 上测量 KV/统一内存压力、排队、抢占、重计算、拒绝、OOM 和 exact offload 成本。

## 具体任务

- [ ] 先执行短时校准，确认 Low/Mid/High 三档的并发数、会话长度和内存预算。
- [ ] 固定 nvpmodel、jetson_clocks 决策、温度阈值和设备监控方式。
- [ ] 按冻结 trace 运行 `vllm_full`，记录每请求和每秒系统采样。
- [ ] 按同一 trace 运行 `lmcache_exact_offload`（若 smoke 未通过则记录跳过原因）。
- [ ] 采集活跃 KV token、可用 block 使用率、估算 KV 字节、RSS、MemAvailable、Swap、TTFT、TPOT、吞吐和失败类型。
- [ ] 记录 offload store/load 字节、次数、抢占、重计算、排队、拒绝和 OOM。
- [ ] 对异常温度、降频、监控缺失和设备状态变化标记 `thermal_invalid` 或 `environment_invalid`。
- [ ] 对关键压力档位执行重复运行，检查趋势是否稳定。

## 验收门槛

- 每个压力档位都有完整 arrival trace 和请求窗口记录。
- 至少能判断压力是否随活跃 KV token 和会话长度增长。
- FullKV 与 exact offload 的质量、延迟和资源字段可配对，或明确记录缺失。
- 不把“未达到 OOM”误写为“没有资源压力”。

## 产物

- `track_b_pressure_v1.jsonl`
- `track_b_resources_v1.csv`
- `track_b_pressure_summary.md`
- 压力校准和设备状态记录

## 阻塞处理

若设备在所有档位都未接近预算，保留完整负结果并调整为“观测到资源趋势、未触发服务性故障”；不得擅自修改内存预算或删除低压力结果。

## 下一阶段条件

Track B 原始 trace、资源表和失败事件分类完成后，才能进入 Track C measured replay。
