# 阶段 01/02 冻结记录（2026-11-28）

阶段 02 未完全通过：SharedGPT 严格筛选后候选为 0，不能进入正式 Track B 压力实验。空 trace 仅保留缺失证据，禁止作为工作负载使用。

- 本地来源：79,107 条记录，18,700 个来源会话 ID；重复 ID 是会话片段，不拼接。
- 过滤拒绝：轮数/角色/内容/编码 77,894；长度/预留 995；代码/重复垃圾 216；完全重复记录 2。
- 没有合格 target，故无 target AI 审核，未生成 Low/Mid/High 调度。
- 调度工具已实现并拒绝不完整输入；候选参数 Low=1/1000ms、Mid=4/250ms、High=8/0ms，seed=42。候选参数不代表实测压力。
- 正式镜像 tokenizer 复算 80 个正式 prompt，token IDs 全部一致。transformers=4.51.3，tokenizers=0.21.4。
- 未补跑 QA 推理、未下载资产、未新增依赖。原始证据只读。
- 完整输出哈希索引：`results/stage01-02_output_sha256.json`（本地，不上传大型资产/实验结果）。

## SHA256

| 路径 | SHA256 |
| --- | --- |
| `results/stage01/track-a-small-formal-20261117T1059Z/ai_review_adjudications.ndjson` | `3ad9a1c0224c10d0f2c6f400bf88b7b69cf54f73f8b567efe82752a8213b0103` |
| `results/stage01/track-a-small-formal-20261117T1059Z/ai_review_disagreements.json` | `84cb452e2099e2de6b5cdcc90023e798117f2369279dcacdf678d91998e53e3d` |
| `results/stage01/track-a-small-formal-20261117T1059Z/ai_review_private_mapping.json` | `17ecb05919c46cf48ca0dde13507e41fcc956d784b62360758e5c3931887f337` |
| `results/stage01/track-a-small-formal-20261117T1059Z/ai_review_rules.json` | `6d3aff9312632be927c7d56b6351a84f43461ecd351640d65bd86281e26c9bd2` |
| `results/stage01/track-a-small-formal-20261117T1059Z/ai_review_second_sample.json` | `182588a00588f236b1fb1661a0ef63c51a27afd3c878af8095212e86a1f818fc` |
| `results/stage01/track-a-small-formal-20261117T1059Z/ai_review_second_tasks.ndjson` | `781a014bb5a06729657a00ea9bd608079bb4d447d4a7c4f9b77a312c5f49e327` |
| `results/stage01/track-a-small-formal-20261117T1059Z/ai_review_tasks.ndjson` | `86e47637bc28f4c1ffe95db9cff865978ef1bcf3c05ce49975e00beccacf132c` |
| `results/stage01/track-a-small-formal-20261117T1059Z/ai_reviews_pass1.ndjson` | `bc18b54b7ae2d04abb983495642a93b3bcc0a127970d95558b9dc3a3c16662b3` |
| `results/stage01/track-a-small-formal-20261117T1059Z/ai_reviews_pass2.ndjson` | `73e20a917f127e1fc1474e2a330df22b1d9973a12883bb765cf3264561dabbc4` |
| `results/stage01/track-a-small-formal-20261117T1059Z/qrecc_source_audit.json` | `bfa3c26f2942560fd7726511d36f04ac2f99769f6809e82188b30d62687ce9f0` |
| `results/stage01/track-a-small-formal-20261117T1059Z/track_a_evidence_index.json` | `be7ef4dfaccf93fd8c826237c90cba525e50927246a766b34d16e7c83857fdb9` |
| `results/stage01/track-a-small-formal-20261117T1059Z/track_a_missing_data.md` | `9310f4df4a1cd93b2a7d51b081c6434f77479a2b34d1e62218a98e7f28558312` |
| `results/stage01/track-a-small-formal-20261117T1059Z/track_a_per_request_metrics.ndjson` | `a17a41e1a111174a667b55fdbd8447006d76018b52540a5145b6cb7a89e3fbda` |
| `results/stage01/track-a-small-formal-20261117T1059Z/track_a_quality_summary.json` | `078a09a860510fcf570e687ddaffa9f21199c67d358742723c44aca15e28dc88` |
| `results/stage01/track-a-small-formal-20261117T1059Z/track_a_quality_summary.md` | `0b6144c3c3473813b4d3d1f9be2f5b21f659b81ba46122494290c14f8874ac8f` |
| `results/stage01/track-a-small-formal-20261117T1059Z/track_a_sha256.json` | `6a05feb87dd733ca0fba3c7b1834d06861afa89c8ca50ee3a367a9e0fcc6f616` |
| `results/stage02-staging/asset_manifest.json` | `a98aa7fc3ed6ed8bae94589beac1187deea49cf34b8f03f97956903e2a52e375` |
| `results/stage02-staging/sharedgpt_build_metadata.json` | `fe59561478d7c61eb01bacd6992fbc9b54c851ecac1d4be58510a43c53c015d8` |
| `results/stage02-staging/sharedgpt_candidate_coverage.json` | `f21f36823e9f76fe321a111d5fd8f964ac063e7346048f98e6525c425e862aa9` |
| `results/stage02-staging/sharedgpt_candidates_v1.jsonl` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `results/stage02-staging/sharedgpt_pressure_v1.jsonl` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `results/stage02-staging/sharedgpt_selection_coverage.json` | `6a130a4622ba89461382cdbe1b64432ac61981733bf709e024fd077dbdb5444f` |
| `results/stage02-staging/sharedgpt_target_reviews_v1.jsonl` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `results/stage02-staging/sharedgpt_targets_v1.jsonl` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `data/asset_manifest.json` | `a98aa7fc3ed6ed8bae94589beac1187deea49cf34b8f03f97956903e2a52e375` |
| `data/manifests/sharedgpt_pressure_coverage_v1.json` | `8e7f43c8ea9acf197767014b6055844dea54073c56fea206b1230f1a014b2814` |
| `data/manifests/sharedgpt_pressure_v1.jsonl` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `data/manifests/sharedgpt_targets_v1.jsonl` | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |

## 审查修订的统计报告

新增预期覆盖计数，期望 profile 来自冻结配置、输入来自正式 manifest。正式批次没有整体缺失的 profile 或输入，原结论不变；原报告保留，当前报告位于 `coverage-v2/`。新增输出索引为 `results/stage01-02_output_sha256_v2.json`。

| 路径 | SHA256 |
| --- | --- |
| `results/stage01/track-a-small-formal-20261117T1059Z/coverage-v2/qrecc_source_audit.json` | `bfa3c26f2942560fd7726511d36f04ac2f99769f6809e82188b30d62687ce9f0` |
| `results/stage01/track-a-small-formal-20261117T1059Z/coverage-v2/track_a_missing_data.md` | `9310f4df4a1cd93b2a7d51b081c6434f77479a2b34d1e62218a98e7f28558312` |
| `results/stage01/track-a-small-formal-20261117T1059Z/coverage-v2/track_a_per_request_metrics.ndjson` | `a17a41e1a111174a667b55fdbd8447006d76018b52540a5145b6cb7a89e3fbda` |
| `results/stage01/track-a-small-formal-20261117T1059Z/coverage-v2/track_a_quality_summary.json` | `34131f51e24977dd09fecbed180f90f9a18b6e1c7946d0c5c6c471ffb537f864` |
| `results/stage01/track-a-small-formal-20261117T1059Z/coverage-v2/track_a_quality_summary.md` | `33eb37de449c0898bb59f6a7957453be44d2a3c935d170357623765e08ff044a` |
