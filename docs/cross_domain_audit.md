# 跨域数据离线审计

`workspace/experiment/prepare/cross_domain_audit.py` 只读取候选 JSONL，不下载数据、不运行模型推理，也不修改冻结输入。

候选记录至少需要 `dataset`、`source_id`、`context`、`input` 和 `reference_answer`。审计会按完整 `context` 的 SHA256 全局去重，使用正式 tokenizer 将 `context.strip() + "\n\n" + input.strip()` 作为单条 user 消息计数，保留 128 个生成 token 余量，并按 8K–12K、12K–16K、16K–24K、24K–32K 四档以 7/7/7/3 配额稳定抽样。

示例：

```bash
PYTHONPATH=workspace python -m experiment.prepare.cross_domain_audit \
  --data-root /data \
  --tokenizer /models/qwen2.5-7b-instruct \
  --input /data/candidates.jsonl \
  --output results/cross_domain_audit.json \
  --manifest-output results/cross_domain_manifest.jsonl
```

审计报告保存来源记录数、接受数、拒绝原因、Python/`transformers`/`tokenizers` 版本、计数规则和完整 manifest。QReCC 历史列表可通过 `audit_history` 检查奇数长度、缺失轮次和重复轮次；回答结果可通过 `diagnose_answer_rows` 分离答案匹配、历史判断失败和未知情况。

## 2026-11-28 执行状态

正式 tokenizer 审计得到 450 个全局去重后的合格长文档，按 7/7/7/3 生成 24 条独立跨域对照。24 条均通过内容 hash、prompt token hash 和 128 token 生成余量校验。

TopiOCQA 与 QReCC 的降低要求候选数仅表示格式和轮数初筛结果：共 26,640 条请求、5,916 个来源会话。它们尚未完成跨 split 内容去重、严格角色连续性和历史依赖审核，不能作为最终 target 数量。

LongBench 只用于跨域对照，不替代主实验的多轮历史依赖。主实验 60/20 配额、target 审核和 Track B 压力验收仍保持阻断。
