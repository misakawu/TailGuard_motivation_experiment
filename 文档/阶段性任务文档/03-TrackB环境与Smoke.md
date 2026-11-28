# 阶段 2：Track B 环境与 Smoke

## 目标

在 Orin 上验证 vLLM FullKV 与 LMCache exact offload 的最小可运行性和确定性，建立进入压力实验的门槛。

## 前置任务

- 保存 Track A 结果和镜像 digest。
- 清理无用 Docker 层，确认根盘空间足以构建 Track B。
- 完成阶段 1 的 manifest 冻结。

## 具体任务

- [ ] 构建 ARM64 vLLM V1 镜像，固定 vLLM、LMCache 和基础镜像版本。
- [ ] 配置 `LMCacheConnectorV1`，记录所有 connector 参数。
- [ ] 运行 `vllm_full` 2K/8K smoke。
- [ ] 运行 `lmcache_exact_offload` 2K/8K smoke。
- [ ] 检查输入 token hash、输出 token hash、解码参数和 chat template 一致性。
- [ ] 记录 TTFT、生成时延、内存、KV token、offload 字节和失败事件。
- [ ] 保存镜像 digest、环境 JSONL 和原始服务日志。

## 验收门槛

- 两个 profile 都能完成预定 smoke，或失败原因可复现且已分类。
- FullKV 与 exact offload 在相同输入下输出差异已解释；未解释前不得接受 Track B。
- 没有把未运行的 LMCache 结果写成通过。
- 任何 OOM、拒绝、抢占或重计算均保留记录。

## 降级路径

若 LMCache 在 ARM64/Jetson 上构建或运行失败：保留 vLLM FullKV 压力实验，H3 标记为未验证，最终结论使用 Conditional Go。`quantized_cache_4bit` 的编译问题不阻塞本阶段。

## 产物

- Track B 镜像 digest
- `track_b_smoke_vllm_full.jsonl`
- `track_b_smoke_lmcache_exact.jsonl`
- 服务日志和环境记录
- `track_b_support_matrix.md`

## 下一阶段条件

至少 vLLM FullKV smoke 通过且输入、输出和监控字段完整后，才能进行真实压力实验；exact offload 若未通过，必须携带降级记录继续。
