# Track A 小规模实测与完整评测能力 Implementation Plan

> **For agentic workers:** 执行时使用 `executing-plans` 技能逐任务实施；若用户另行选择代理执行，再使用 `subagent-driven-development`。复选框表示待执行事项，不表示已经完成。本文件只交付计划。

**Goal:** 在两周内优先取得 Qwen2.5-7B-Instruct 五个 Track A profile 的有效小规模真实测量，交付可复核的 PPL、生成效率、内存和下游准确率及环境归档，并具备后续独立运行完整规模的能力。

**Architecture:** 固定输入和 profile 语义，通过同一个原生 Transformers adapter 分别执行自由生成与强制真实 token 的 PPL。无 CUDA 的控制进程维护任务账本、超时和恢复；长驻 GPU 子进程执行请求；离线分析只消费带指纹的原始记录。准备、校准、规模冻结、主测量、分析和归档设独立关卡。

**Tech Stack:** Jetson AGX Orin / aarch64、Jetson Linux R36.5.2、CUDA 12.6、Docker Compose、Python 3、现有锁定的 PyTorch/Transformers/KVPress/optimum-quanto、NumPy、pytest；新增 zstandard 0.23.0、Matplotlib 3.9.4。运行时版本以实际 image、pip freeze 和宿主库指纹为准。

**Spec:** [指标文档.md](./指标文档.md)、[PPL评估参考方案.md](./PPL评估参考方案.md)、[动机实验参考方案.md](./动机实验参考方案.md)、[当前困难与解阻顺序.md](./当前困难与解阻顺序.md)、[交接文档.md](./交接文档.md)、[AGENTS.md](./AGENTS.md)。发生冲突时采用用户最新决策和本文件第 1 节的阶段补充，实施 Task 1 时同步指标文档，不能各用一套口径。

## Global Constraints

- 只做 Track A；不构建或运行 Track B/C，不清理镜像、容器环境、缓存、数据和旧结果。请求级释放 cache、停止本批 worker 属正常运行生命周期。
- 本次修改仅为计划落盘；实施任务、工作树、构建、提交及实验均为后续工作。
- 模型固定 Qwen2.5-7B-Instruct 原始 FP16 权重；禁止量化权重、CPU offload、换小模型或删必选 profile。
- 五个 profile 固定为 `full_transformers`、`quantized_cache_4bit`、`snapkv_keep_50`、`snapkv_keep_20`、`streamingllm_keep_20`；所有主比较共用模型、输入、最终镜像和 attention backend。
- PPL 是主质量指标；生成吞吐、内存、TTFT/TPOT、下游零样本 EM/F1 同报。历史一致性、Judge、joint tail 不作为本版必选验收指标。
- 结果根目录 `/home/misakawu/work/results/track_a/<batch_id>/`；大下载和编译缓存 `/mnt/ssd/tailguard-track-a-cache/`；源码和实验入口在挂载的 `workspace/`。
- seed=42；PPL context=8192、target block=128；生成 greedy、batch size=1、max_new_tokens=128；输入 token 上限 16384；bootstrap=10000 次、95% 配对区间。
- 使用当前 30W nvpmodel 模式并冻结实际时钟设置。监控开销绝对相对变化上限 3%；不得看结果后放宽预算、换输入或改变主样本集合。
- 真实资产缺失、量化未生效或 NLL 不正确时记录 blocked；不得用 fixture、合成数据或成功重跑覆盖真实失败。
- 现有 v1/v2 schema 和旧 smoke CLI 保持兼容；本批新增 v3，不能悄悄改变旧字段意义。
- 当前工作区有大量既有未提交修改。实施时隔离并保留其基线；不 reset、stash、覆盖原目录或使用 `git add .`。

## Review Focus

1. 官方源不可达或镜像超时：允许可追溯的离线导入；不允许空集、未固定 revision 或伪造语料通过。Task 2 的来源/截断/失败测试覆盖。
2. 模型默认 EOS、logits processor 和 KVPress 首 token 语义：强制目标必须完整且 NLL 来自未改写 logits。Task 5 覆盖 EOS、尾块及原生等价测试。
3. 中断发生在写入半行或结果与 checkpoint 之间：原记录保留、身份去重、失败不洗白。Task 7 覆盖四个中断点和指纹变化。
4. QA 的 rewritten question、未来证据、别名答案及检查点排序：不泄漏、不因短题优先而换分布。Task 3、8 覆盖。
5. 统一内存、量化对象隐藏 storage、温度异常和监控降级：内存不重复加总，降级不冒充峰值，设备异常按组处理。Task 4、6、7、9 覆盖。

---

## 1. 完整性判断与本版决策

上一版覆盖了主要实施模块，但缺少可执行的阶段转换、最终规模冻结时点、超时/补跑上限、采样降级的结论边界和归档闭环。本版补齐这些内容。这里的“完整”指执行者可据此实施、遇阻可判定并留证，不保证资产网络、量化扩展或工程预算必然通过。

### 1.1 小规模优先补充规范

用户已选择保留完整指标与五个 profile，允许先缩小样本量，两周内优先取得真实小规模结果。完整 10M 属后续独立 batch，不是本阶段交付条件。指标文档目前仍包含完整规模及“建议预算”的旧措辞，Task 1 必须增加阶段表并将下列预算记录为已选工程判据。

| 阶段 | PPL 语料 | QA | 用途 |
|---|---|---|---|
| calibration | 固定 SlimPajama 16 个窗口/profile，另有固定 2K/8K 输入 | 不纳入主质量统计 | 核验、计时及规模选择 |
| small 默认 | 两个语料各 131072 token | TopiOCQA 10 会话×4；QReCC 10×3；LongBench 5 任务×2，共 80 输入 | 本次主交付 |
| small 降档 | 两个语料各 65536 或各 32768 token | 同上，不继续缩 QA | 只依运行时间在冻结前选择 |
| full 后续 | SlimPajama 10000000 token；WikiText-103 固定 test 全部 | TopiOCQA 40×4；QReCC 30×3；LongBench 5×6，共 280 输入 | 独立 batch；不能由 small 推断已完成 |

LongBench 五任务：NarrativeQA、Qasper、HotpotQA、2WikiMultihopQA、MuSiQue。Wikipedia 对照明确为 Wikipedia 来源的 WikiText-103 `wikitext-103-raw-v1/test`，报告它与论文 Wikipedia 原始清洗集的区别，不能声称逐数据复现论文。

| 单语料总 token N | 有效目标 N−8192 | 每 profile 窗口数 | 两语料×五 profile 总窗口数 |
|---:|---:|---:|---:|
| 131072 | 122880 | 960 | 9600 |
| 65536 | 57344 | 448 | 4480 |
| 32768 | 24576 | 192 | 1920 |

完整 SlimPajama 单 profile 为 78061 窗、9991808 个目标 token，五 profile 为 390305 窗；WikiText 另计。小规模 QA 主矩阵为 80×5=400 次生成；固定性能输入为 2 长度×5 profile×5 轮=50 次生成，均不含预热、overhead 和补充重跑。

### 1.2 三层判定

1. **测量有效性**：输入/环境一致、profile 生效、NLL 正确、设备与监控合格。
2. **实验完成度**：所选阶段的计划矩阵及原始终态、环境和复核产物齐全；负面结果也可完整。
3. **工程可接受性**：逐 profile 判断，不能要求四个有损策略全部“效果好”才能结束实验。

| 工程指标 | 冻结阈值 | 口径 |
|---|---:|---|
| PPL/profile ÷ FullKV | ≤1.05 | 两个语料分别判定 |
| 端到端 EM 差值 | ≥−2 个百分点 | TopiOCQA、QReCC 会话等权分别判定；LongBench 单列 |
| prefill 实际 KV storage 节省率 | ≥10% | 固定 2K、8K 各自配对；FullKV 自比较不适用 |
| 生成吞吐比 | ≥0.90 | 固定性能输入各长度分别判定，并列实际输出长度/goodput |
| TTFT 比、TPOT 比 | 各≤1.10 | 固定性能输入各长度分别判定 |

上界型指标：CI 上界≤阈值为 pass，下界>阈值为 fail，其余 inconclusive。下界型指标：CI 下界≥阈值为 pass，上界<阈值为 fail，其余 inconclusive。缺数或测量无效是 unavailable，不强行归入这三类；某个必须预算 unavailable/inconclusive 时不能称该 profile 已工程通过。

## 2. 当前证据、依赖与目录

### 2.1 规划时已知状态（不是本计划执行结果）

- 既有四个非量化 profile 有 2K/8K smoke；量化必须重新实证，安装成功不等于扩展或 KV 量化生效。
- 既有 8K PPL 出现过 allocator 内部错误；主测前必须在真实 8K 路径复核。
- 上轮基线测试记录为 98 passed；实施时重跑，不能沿用成新验证。
- 先前观测根盘约余 2.5GB、SSD 约余 1.8TB；旧 Track A 镜像约 7.81GB。实施时重新检查，不依这些快照做容量保证。
- 先前 SlimPajama/WikiText 官方源连接不可达，镜像探测超时。数据获取是明确外部阻塞；准备失败可以归档 blocked，不得宣称实测成功。
- 既有编译工具和宿主 CUDA 挂载已存在，但仍需真实 Quanto 编译/加载/运行证明。

### 2.2 文件职责与依赖顺序

`Task 0 基线 → Task 1 合同 → Task 2/3 输入 → Task 4 adapter → Task 5/6 计量 → Task 7 调度 → Task 8 分析 → Task 9 部署归档 → runbook`。

Task 9 的工具镜像/挂载子步骤在 Task 4 的硬件测试前完成；Task 9 的归档子步骤在 Task 8 后完成。纯 Python 单测不依赖 torch，硬件测试放 `workspace/tests/runtime/`，显式执行。

| 文件 | 职责 |
|---|---|
| `workspace/experiment/track_a_config.py` | 配置、共享数据类、窗口偏移、规模选择 |
| `workspace/experiment/configs/track_a_{small,full}.json` | 阶段默认值，运行前转为冻结快照 |
| `workspace/experiment/prepare/build_corpus.py` | 来源到选中文本/token/窗口索引 |
| `workspace/experiment/prepare/build_candidates.py`, `build_manifest.py`, `render_prompt.py` | QA 筛选、无泄漏渲染、输入冻结 |
| `workspace/experiment/profile_adapter.py` | 五 profile 原生执行与缓存观测 |
| `workspace/experiment/ppl.py` | 原始 logits NLL 与强制 token |
| `workspace/experiment/generation_metrics.py`, `monitor.py`, `environment.py` | 计时、内存、环境证据 |
| `workspace/experiment/track_a_state.py`, `track_a_batch.py` | 任务账本、CLI、worker/超时/恢复 |
| `workspace/experiment/quality_metrics.py`, `analyze_track_a.py` | EM/F1、配对分析、验收报告 |
| `workspace/experiment/archive_track_a.py` | 归档清单、完整性校验 |
| `scripts/track_a.sh`, `scripts/build_track_a.sh` | 只操作 Track A 的构建/运行入口 |

### 2.3 batch 产物布局

```text
/results/track_a/<batch_id>/
  batch.json                  # stage、created_at、固定 deadline、状态
  config.draft.json            # freeze 前允许变更，有变更日志
  config.frozen.json          # 主测唯一配置及 fingerprint
  inputs/                     # source/asset manifests、选中文本、token.bin、窗口索引、QA
  calibration/                # 与 main 分离的原始核验、16窗校准、规模估计
  environment/                # 构建日志、image、pip、宿主依赖、设备、source 快照
  tasks/                      # 计划任务及原子 checkpoint、调度种子
  raw/<phase>/segment-*.ndjson # 追加式原始记录；半行段不改写
  logs/                       # worker、编译、设备采样及失败日志
  analysis/v1/                # summary.json、acceptance.json、表、图、report.md
  archive_manifest.json       # 不包含自身的 SHA256 清单
```

下载原始大 shard 保留在 SSD；归档保存 source revision/路径/大小/SHA256、选中原文及 token，确保主测重算不依赖远端可达。模型不重复复制到结果目录，保存完整文件清单与 hash、绝对路径及镜像恢复信息。记录该依赖仍保留在本机，不将仅有 image ID 误称为可搬迁镜像备份。

## 3. 共享合同、冻结与状态机

### 3.1 数据类型（在 Task 1 定义）

以下为实现接口；`Path` 用 pathlib，序列化 JSON 字段用 snake_case；所有时间戳单位在字段名中明确。新增字段必须同步 schema 和测试。

| 类型 | 必需字段 |
|---|---|
| `BatchConfig` | `stage:str`, `seed:int`, `profiles:tuple[str,...]`, `context_tokens:int`, `target_tokens:int`, `corpus_token_limit:int|None`, `max_new_tokens:int`, `prompt_max_tokens:int`, `bootstrap_draws:int`, `ppl_block_windows:int`, `qa_counts:dict`, `budgets:dict`, `timeouts:dict`, `device_policy:dict`, `monitor_mode:str`, `attention_backend:str`, `deadline_utc:str`, `source_fingerprint:str` |
| `CorpusManifest` | `dataset_id:str`, `split:str`, `revision:str`, `token_file:Path`, `token_sha256:str`, `token_count:int`, `selected_text_file:Path`, `source_manifest:Path`, `documents:list[dict]`, `tokenizer_fingerprint:str`, `fingerprint:str` |
| `CorpusWindow` | `dataset_id:str`, `window_id:str`, `context_start:int`, `target_start:int`, `target_end:int`, `context_ids:list[int]`, `target_ids:list[int]` |
| `CacheSnapshot` | `layers:list[dict]`, `cpu_storage_bytes:int|None`, `cuda_storage_bytes:int|None`, `complete:bool`, `missing_components:list[str]`；layer 记录 K/V 长度、dtype、量化/residual/scale、storage 标识 |
| `GenerationObservation` | `output_ids:list[int]`, `started_ns:int`, `first_token_ns:int|None`, `last_token_ns:int|None`, `ended_ns:int`, `stop_reason:str`, `cache_prefill:CacheSnapshot`, `cache_final:CacheSnapshot`, `diagnostics:dict` |
| `TaskKey` | `tuple[str,str,str,str,int]`，顺序 `phase,dataset,input_id,profile,repeat` |

每条 v3 原始记录还需：`batch_id`、TaskKey 各字段、`execution_id`、`attempt`、`role`（primary/device_replacement/supplementary）、`measurement_kind`（real/simulated）、`status`、`error_type`、`config/input/source/environment_fingerprint`、起止时间、输入输出 hash、指标、`device_valid`、`supersedes_execution_ids`、`log_paths`。status 至少覆盖 success、error、timeout、oom、interrupted、device_invalid；终态不因字段缺失被当作成功，真实验收拒绝 simulated。

### 3.2 prepare → calibrate → freeze

1. `init` 建立唯一新目录，按真实项目起点固定 14 天 deadline（第6节）；freeze 不重新计时。
2. `prepare` 只准备最大候选前缀（small 各 131072 token）、QA 候选及来源指纹；这里还不是主测 manifest。
3. `verify_profiles` 核验两种长度、全部 profile、NLL/缓存/环境以及监控开销。
4. `calibrate` 在单独 calibration manifest 上每 profile 测固定 16 个 Slim 窗口，含必要冷却；各 profile 另测每个 QA 数据集中最长的两个候选及固定 2K/8K 自由生成输入。各类时间用样本 nearest-rank p95（排序第 ceil(0.95×样本数) 项）预测，对 QA 按各数据集冻结数量乘对应 p95；性能/重复/有限补跑分别按任务数估算。仅用耗时与资源判断规模，不按质量挑规模。
5. `freeze` 从最大候选派生精确 prefix token 文件、窗口表及最终 QA manifest；选完规模才生成主任务表和 `config.frozen.json`。哈希覆盖所有输入与配置；冻结后不原地缩量。

规模选择接口：

```python
choose_small_token_limit(
    profile_p95_s: dict[str, float],
    remaining_s: float,
    non_ppl_s: float,
) -> int
```

`remaining_s = deadline - now - 48h`。对候选 N，`ppl_s = 2 * ceil((N-8192)/128) * sum(profile_p95_s.values())`；`estimate_s = 1.5 * (ppl_s + non_ppl_s)`。non_ppl_s 包含全部 400 QA、50 性能请求、预计 20×5×3 个 PPL 稳定性请求、预热及冷却、有限补跑预算；已完成校准时间不重复计。两语料计时采用 Slim p95 的保守预测，实际慢于预测只报警，不改冻结样本。按 131072、65536、32768 取最大可满足者，最低档也不满足则 budget_blocked。

### 3.3 状态、前置条件与退出码

| 命令 | 前置条件 | 成功后状态 |
|---|---|---|
| init | 目标目录不存在 | draft |
| build / preflight | draft 或恢复中的非 archived batch | 状态不前进，写证据/门禁结果 |
| prepare | preflight 通过 | prepared |
| verify_profiles | prepared，工具镜像和数据可用 | verified |
| calibrate | verified | calibrated |
| freeze | calibrated，时限与来源校验通过 | frozen |
| run | frozen 或 running；phase 前置产物齐全 | running；全部任务终态后进入 completed 或 partial |
| analyze | frozen 后；允许 partial/blocked 的现有证据 | 不改变原测量结论，写版本化分析 |
| archive | analyze 已写 acceptance，或 blocked 诊断报告齐全 | archived，保留 `outcome` 原状态 |

`blocked` 表示下一阶段缺外部资源/硬门禁；`partial` 表示已运行但有技术失败或缺失主测；`invalid` 表示配置/输入被篡改或不能支持有效测量。可以在冻结前修复 blocked 后重检；冻结后任何模型、代码、语义配置变化都必须新建 batch。只恢复同指纹的未开始任务。completed 仅表示第 9 节的小阶段验收通过，与工程预算正负无关。

CLI 退出码：0 操作成功（预算 fail/inconclusive 仍可为 0）；2 配置/指纹/前置条件错误；3 外部门禁或资源 blocked；4 主测 partial/invalid；5 内部未处理错误。每次写 machine-readable command result，不依赖 shell exit code推断实验通过。

## 4. 可实施任务清单

以下提交只在后续隔离实施工作树中执行。各 Task 都先写所列失败测试，运行确认因目标行为缺失失败，再实现并通过；不把依赖未装或拼写错误当成有效红灯。未列出的既有文件不纳入任务提交。测试默认命令前缀 `PYTHONPATH=workspace python3 -m pytest`；runtime 测试在最终 Track A 容器的 `/workspace` 中运行 `PYTHONPATH=/workspace python3 -m pytest`。

### Task 0：建立可回退基线与隔离工作树

**Files:** 基线源文件及清单写入未来结果目录 `environment/baseline/`；原工作目录只读。实现工作树建议 `/home/misakawu/work/baseline_experiment-track-a-small`，分支 `track-a-ppl-small`，冲突时加唯一后缀。

**Interfaces:** 输出基线 git revision/status、被转移文件列表和 SHA256、既有环境/结果的只读索引；后续所有任务从该基线开始。

- [ ] 按 `using-git-worktrees` 建立隔离目录。先清点 tracked 修改及 untracked 源码；以显式清单复制当前源码状态，排除 `.env`、credentials、data、results、cache、二进制资产及 `.git`。
- [ ] 在新旧目录计算清单 hash 并逐项比对；确认新树包含当前未提交实现而非只有 HEAD。保留原目录的状态快照。
- [ ] 在新树运行 `PYTHONPATH=workspace python3 -m pytest workspace/tests -q`、`docker compose config --quiet`；失败逐项记录，不把原问题当新回归掩盖。
- [ ] 保存既有镜像 inspect、旧结果路径和源码基线；在隔离树将明确转移的源文件单独提交 `Preserve Track A working baseline`，不混入后续实现。

### Task 1：冻结配置、共享类型与 v3 schema

**Files:** Create `workspace/experiment/track_a_config.py`、`workspace/experiment/configs/track_a_small.json`、`workspace/experiment/configs/track_a_full.json`、`workspace/tests/test_track_a_contracts.py`；Modify `workspace/experiment/schema.py`、`指标文档.md`。

**Interfaces:** 定义第 3.1 节全部类型；输出 `load_batch_config(path: Path) -> BatchConfig`、`window_offsets(token_count: int, context_tokens: int, target_tokens: int) -> list[tuple[int,int,int]]`、第 3.2 节规模选择函数。offset tuple 为 `(context_start,target_start,target_end)`。

- [ ] 写 `test_offsets_cover_targets_once`：`window_offsets(21,8,4)==[(0,8,12),(4,12,16),(8,16,20),(12,20,21)]`，目标合计 13。写 `test_stage_cannot_drop_required_profile`、`test_lowest_scale_budget_blocked`、`test_v2_swap_semantics_unchanged`、`test_small_never_marks_full_complete`。
- [ ] 运行 `PYTHONPATH=workspace python3 -m pytest workspace/tests/test_track_a_contracts.py -q`，确认目标功能尚缺。
- [ ] 实现配置校验：N≤C 拒绝，NaN/负耗时拒绝，五 profile 缺任一拒绝；完整阶段 `None` 只允许 WikiText 全量。写预算、模式、时间限制、热边界、重复次数和 QA 数量默认值；同步指标文档阶段与已选预算。
- [ ] 运行上述测试及 `workspace/tests/test_schema.py`，均应通过；核对旧记录仍可解析、v3 缺关键 fingerprint 被拒绝。
- [ ] 定向提交以上文件：`Add stage-aware Track A contracts`。

### Task 2：真实语料下载、选文和 token 冻结

**Files:** Create `workspace/experiment/prepare/build_corpus.py`、`workspace/tests/test_corpus_manifest.py`；Modify `workspace/experiment/prepare/download_assets.py`、`workspace/experiment/prepare/sources.yaml`、`workspace/tests/test_download_assets.py`。

**Interfaces:** 消费 BatchConfig；输出 `freeze_corpus(source_manifest: Path, tokenizer: Any, output_dir: Path, token_limit: int|None) -> CorpusManifest`、`iter_corpus_windows(corpus: CorpusManifest, context_tokens: int, target_tokens: int) -> Iterator[CorpusWindow]`。

- [ ] 写 `test_corpus_freeze_is_reproducible`（同来源/seed 输出 hash 相同）、`test_final_document_prefix_is_recorded`、`test_eos_only_between_documents`、`test_missing_revision_or_sha_blocks`、`test_download_size_error_keeps_original_reason`、`test_wikitext_retains_subheadings`。fixture 只验证算法，不当主测数据。
- [ ] 运行 `PYTHONPATH=workspace python3 -m pytest workspace/tests/test_corpus_manifest.py workspace/tests/test_download_assets.py -q`，确认新增断言先失败。
- [ ] 固定 SlimPajama validation、WikiText-103 raw test 的 repo/config/split、不可变 commit、实际 shard 列表和 SHA256。先按路径排序 shard，再 seed42 固定文档顺序（逐 shard 的文档索引固定，禁止依网络到达顺序）。只下载满足候选量所需的 shard 到 SSD，记录停止边界；准备配置记录这是一种固定 shard 前缀抽样。
- [ ] WikiText 按单等号顶级文章标题分组，保留子标题、正文与换行，过滤空文章。每文档 `tokenizer.encode(text, add_special_tokens=False)`，文档间插入固定 EOS；最终截断文档的原文、token 起止和截断位置均留档。不得加 chat template。
- [ ] token 存 little-endian uint32；索引保存偏移，不为每窗重复存 8K。保存 tokenizer 文件 hash、EOS ID、选中原文与源位置。冻结精确 N；全量 WikiText 则 N 为固定 test 实际 token 数。
- [ ] 下载失败允许导入同来源且有 revision、大小、SHA256 的离线资产；无 provenance 阻塞。修复下载 size mismatch 路径中先 unlink 后 stat 导致错误被掩盖的问题。
- [ ] 上述测试全过；真实准备门禁验证两个语料非空、数量足够、hash 可重建。网络失败输出 blocked 与原始错误，不运行后续主测。
- [ ] 定向提交：`Freeze reproducible Track A corpus inputs`。

### Task 3：无泄漏 QA 与 LongBench manifest

**Files:** Modify `workspace/experiment/prepare/build_candidates.py`、`workspace/experiment/prepare/build_manifest.py`、`workspace/experiment/prepare/render_prompt.py`、`workspace/tests/test_candidates.py`、`workspace/tests/test_manifest.py`。

**Interfaces:** 输出 `build_track_a_quality_manifest(data_root: Path, tokenizer: Any, config: BatchConfig) -> list[dict[str,Any]]`；记录 `dataset,input_id,conversation_id,turn_id,question,reference_answers,prompt_ids,prompt_hash,prompt_tokens,evidence_mode,source_ref`。`reference_answer` 仅兼容旧接口，分析优先 aliases 列表。

- [ ] 写 `test_qrecc_uses_original_question`（Question 而非 Rewrite）、`test_latest_checkpoints_selected_numerically`（2/10 不按字符串序）、`test_prompt_length_computed_before_ranking`、`test_no_future_gold_passage_or_current_answer`、`test_aliases_survive_manifest`、`test_longbench_is_single_document_question`、`test_insufficient_eligible_sessions_blocks`。
- [ ] 运行 `PYTHONPATH=workspace python3 -m pytest workspace/tests/test_candidates.py workspace/tests/test_manifest.py -q`，确认新要求失败；旧“选最短/最早”的断言按本规范改成最新检查点。
- [ ] TopiOCQA valid、QReCC test；先渲染并计 token、过滤>16384 输入，再选至少有 4/3 个合格检查点的会话。按会话内最大渲染长度降序、session_id 升序选择；取该会话最后 4/3 个合格 turn 并按数字时间排序。
- [ ] 历史仅使用当前问题之前的轮次；TopiOCQA Gold_passage 来源 turn≤当前 turn，不能拼入当前 Answer/Rationale。QReCC 只有 URL 没正文时不能当证据，使用 closed_book 并单独标明；禁止隐式在线检索。
- [ ] 模型固定官方 chat template、固定 system prompt、无示例答案；渲染器版本及完整 prompt IDs 冻结。LongBench context+question 放一个 user 消息，不能伪装 assistant 历史。small 每任务取最接近 8192、16384 token 的两个不同合格样本，距离相同按 input_id；full 用 2048/4096/8192/12288/14336/16384 六目标。
- [ ] manifest 保存排除原因，数量不足阻塞，不能静默截断或减少配额。运行全部新增/旧 manifest 测试，检查 small=80/full=280，输入 hash 重建一致。
- [ ] 定向提交：`Freeze leakage-free Track A quality manifests`。

### Task 4：原生 profile adapter 与实际 KV 核验

**Files:** Create `workspace/experiment/profile_adapter.py`、`workspace/tests/test_profile_adapter.py`、`workspace/tests/runtime/test_profile_semantics.py`；Modify `workspace/experiment/track_a.py`。

**Interfaces:** 消费 BatchConfig、CacheSnapshot、GenerationObservation；输出：

```python
class TransformersProfileAdapter:
    def generate(self, prompt_ids: list[int], *, max_new_tokens: int,
                 generation_mode: str, logits_processors: Sequence[Any] = (),
                 token_observer: Callable | None = None) -> GenerationObservation: ...
    def snapshot_cache(self, cache: Any) -> CacheSnapshot: ...
```

构造器接收已加载 model、tokenizer、profile 名及 BatchConfig；`generation_mode` 仅 `free`/`forced`。一次请求完整配置和 cache/hook 生命周期由 adapter 管理，不能让上一次 profile 污染下一次。

- [ ] 写 `test_storage_views_count_once`、`test_quantized_storage_includes_residual_and_scales`、`test_unknown_cache_component_is_unavailable`、`test_request_resets_hooks_and_positions`；runtime 写 `test_all_profiles_native_2k_8k`，对五 profile 各长度重复两次，验证确定性输出 hash。
- [ ] 运行 `PYTHONPATH=workspace python3 -m pytest workspace/tests/test_profile_adapter.py -q`，确认失败。
- [ ] 使用现有锁定库实现；权重全 CUDA，禁止 `device_map=auto` 隐式 offload。初始统一 SDPA；若不可用，只能冻结前切统一 eager 并重验全部五 profile，不能按 profile 混 backend。量化固定 backend=quanto、nbits=4；其 residual_length、q_group_size、axis_key/value 以及 KVPress 的 observation/window/sink 等沿用当前锁定版本构造默认值，在 verify 前解析为完整显式 kwargs 写入配置，不留运行时浮动默认值。SnapKV/StreamingLLM 压缩率分别为 0.5/0.8/0.8。
- [ ] 在 prefill 压缩/量化操作完成点、decode 结束点快照真实 cache。量化必须枚举量化包、未量化 residual、scale/zero；按 `(device,storage_pointer,storage_capacity)` 去重，CPU/GPU 分列；枚举不全 `complete=false` 而非 FP16 估算补齐。
- [ ] 固定 2K/8K 原生 smoke 留下每层 shape/dtype/实际保留长度、position/cache_position 轨迹、扩展路径和输出 hash。验证 SnapKV/StreamingLLM 动作、Quanto 真正调用与 residual 配置；写清首 token 由原 prefill logits 产生的原生语义。
- [ ] 纯单测通过后，在 Task 9 工具镜像中运行 `PYTHONPATH=/workspace python3 -m pytest tests/runtime/test_profile_semantics.py -q`，全部必选硬件测试通过、不得用 skip 充数；失败保持 verified 门禁关闭。
- [ ] 定向提交：`Verify native Track A profile semantics`。

### Task 5：可靠的 corpus PPL

**Files:** Modify `workspace/experiment/ppl.py`、`workspace/tests/test_ppl.py`；Create `workspace/tests/runtime/test_profile_ppl.py`。

**Interfaces:** 消费 adapter 与 CorpusWindow；输出 `ReferenceTokenProcessor(target_ids: list[int], context_tokens: int)`，可调用 `__call__(input_ids, scores) -> scores`，`result() -> tuple[float,int]` 返回 sum_nll/target_count；`score_profile_window(adapter: TransformersProfileAdapter, context_ids: list[int], target_ids: list[int]) -> dict`。

- [ ] 写 `test_ppl_is_token_weighted`：NLL=2/1 token 和 6/3 token 合并 `exp(8/4)`，不平均窗口 PPL；写 `test_target_eos_does_not_stop`、`test_raw_logits_scored_before_forcing`、`test_short_tail_scored_once`、`test_nonfinite_nll_is_failure`。
- [ ] 运行 `PYTHONPATH=workspace python3 -m pytest workspace/tests/test_ppl.py -q`，确认新增目标失败。
- [ ] 对 `s=C+jH`，每窗 cache 置空，prefill `x[s-C:s]`，逐步强制生成 `x[s:min(s+H,N)]`。第一个目标取最后 prefill logits，其后经原生 decode/cache；每个原始 scores 在强制屏蔽前以 FP32 log_softmax/gather 累计 NLL，再仅允许对应真实 token。
- [ ] 显式构造干净 GenerationConfig：do_sample=false，去掉 repetition/temperature/forced token 等默认变换，禁用 EOS/default EOS 停止及其他会截断的停止条件；运行时断言实际输出精确等于目标且计数相同。只保存必要标量，不累积全词表 logits；离线 float64 合计。
- [ ] runtime 验证：FullKV forced 原生 greedy 输出回喂结果与自由 greedy 相符；FullKV NLL 与直接 causal CE 的逐 token 差异 mean≤1e−3 nat/token、max≤1e−2。至少含 EOS 位于目标内部、末尾不足128、2K/8K以及五 profile 8K 完整128目标。比较上下文一致的 CE，不能用不同滑窗结果做等价证明。
- [ ] 在最终镜像运行 `PYTHONPATH=/workspace python3 -m pytest tests/runtime/test_profile_ppl.py -q`；8K allocator 问题必须复测通过。NaN、Inf、overflow、少目标或异常均为失败；NLL 保留可诊断数据但不填零。
- [ ] 定向提交：`Measure native teacher-forced corpus perplexity`。

### Task 6：自由生成计时、内存监控与环境证据

**Files:** Create `workspace/experiment/generation_metrics.py`、`workspace/tests/test_generation_metrics.py`；Modify `workspace/experiment/monitor.py`、`workspace/experiment/environment.py`、`workspace/tests/test_monitor.py`。

**Interfaces:** 输出 `compute_generation_metrics(started_ns: int, first_token_ns: int|None, last_token_ns: int|None, ended_ns: int, output_tokens: int) -> dict`、`capture_request_memory(pid: int, execution_id: str, config: BatchConfig) -> ContextManager`；环境采集入口沿用既有接口并扩展字段。时间与资源统计独立于最终分析模块，校准可直接调用。

- [ ] 写 `test_one_token_has_null_tpot`：start=0，first=last=10000000，end=12000000，n=1，则 TTFT=10ms、end_to_end=12ms、TPOT=null。写 `test_prompt_stream_event_ignored`、`test_eos_counted_but_padding_excluded`、`test_empty_samples_are_null`、`test_swap_used_delta_sign`、`test_boundary_ram_not_labeled_peak`、`test_pid_reuse_cannot_attach_samples`。
- [ ] 运行 `PYTHONPATH=workspace python3 -m pytest workspace/tests/test_generation_metrics.py workspace/tests/test_monitor.py -q`，确认新增失败。
- [ ] 用 monotonic_ns/perf_counter_ns；请求开始、prefill 后、首末 token 和结束使用明确 CUDA 同步/事件规则。忽略 streamer 首个 prompt 回调，以 token 真正可用为计时点。TTFT 包括 prefill 与压缩量化；TPOT=(last−first)/(n−1)，n<2 为 null；同时保留 service wall time。
- [ ] 生成 token 含模型实际产生的 EOS，不含 prompt/padding；记录 stop_reason 和实际长度。空白/EOS-only QA 作为失败并按零分，长度截断本身不自动判错，由 EM/F1 评答案。
- [ ] 各请求同步后重置 CUDA peak；记录 before/prefill/final 及 peak allocated/reserved。RSS/RAM、MemAvailable、SwapUsed 独立记录；Jetson 统一内存不能把 RAM+CUDA 数相加。`swap_used_delta_kib=SwapUsed_after−SwapUsed_before`；旧 v2 `swap_delta_kib` 保持原 SwapFree 差值并明确旧语义。
- [ ] 采样绑定同 namespace 中 worker PID+进程启动身份+execution_id，边界采样始终保留。1Hz→0.5Hz→仅边界/必要事件依序校准，off/on 各5次配对8K（每 profile 分别核验），wall/TTFT/decode token/s 任一绝对变化>3%则降档重测。此处 decode token/s=(n−1)/((last−first)/1e9)，n<2或零分母不可用；它与包含prefill的生成吞吐分别命名。使用各配对的on/off比值中位数减1计算开销；接近零分母时不可用，不算通过。
- [ ] 边界模式仍可交付 CUDA allocator peak 和真实 KV 快照；RAM/RSS 只能称 observed boundary max，不能声称系统峰值。必要温度/模式事件若无法观测，不满足设备有效性；最后档仍>3%则 blocked，不能放宽阈值。冻结所有 profile 均通过的共同监控模式。
- [ ] 扩展环境记录：argv、pip freeze、model/tokenizer hash、KVPress commit、镜像 ID/RepoDigests、Quanto 配置/扩展二进制 hash、nvcc/compiler、宿主挂载 CUDA/CUPTI/cuSPARSELt/其他实际动态依赖。编译/加载失败也保存原始日志。
- [ ] 单测通过，监控实测证据写 calibration；定向提交 `Capture generation timing and disjoint memory metrics`。

### Task 7：批次 CLI、可恢复控制器与有限补跑

**Files:** Create `workspace/experiment/track_a_batch.py`、`workspace/experiment/track_a_state.py`、`workspace/tests/test_track_a_resume.py`；Modify `workspace/experiment/track_a.py`。

**Interfaces:** CLI `python3 -m experiment.track_a_batch <command> --batch PATH`；command 集合为 `init/preflight/prepare/verify_profiles/calibrate/freeze/run/analyze/archive`；run 接受 `--phase generation|performance|corpus_ppl|ppl_repeat --resume`。状态模块输出 `build_task_plan(config: BatchConfig, manifests: dict) -> list[dict]`、`reconcile_batch(batch_dir: Path) -> dict`、`resume_tasks(batch_dir: Path) -> list[dict]`。

- [ ] 写 `test_resume_never_repeats_completed_primary`、`test_failure_not_replaced_by_successful_supplement`、`test_fingerprint_change_refuses_resume`、`test_freeze_does_not_reset_deadline`；在写 starts 后、写结果前、写结果后 checkpoint 前、写 checkpoint 后四处故障注入，验证最多一个计入分析的主终态。写 `test_device_replacement_is_whole_group_and_bounded`、`test_half_json_line_preserved`。
- [ ] 运行 `PYTHONPATH=workspace python3 -m pytest workspace/tests/test_track_a_resume.py -q`，确认新增失败。
- [ ] 控制器不初始化 CUDA；spawn 长驻 GPU worker，模型只加载一次，请求间切换 adapter 状态。异常/OOM/超时后结束该 worker，重启后预热再继续未开始任务。控制器掌握起止和退出状态，不能依赖已崩溃 worker 自报失败。
- [ ] 默认 timeout：模型加载1800s，首次 Quanto 编译7200s，单请求600s，降温等待1800s。预热每 profile×长度2次，失败不能进入主测；预热、加载、编译耗时不算生成服务时间但计入日程和环境记录。
- [ ] seed42 生成 profile 排列，按 input_index+repeat 轮转；同一 input/repeat 的五 profile 构成一组，原始顺序冻结。性能2K/8K各5轮，QA 主跑一次，PPL每窗各一次；避免连续按整 profile 跑完全部数据。每组前检查热状态，每请求留设备状态。
- [ ] 原始日志追加写入；任务 starts/terminal 和 checkpoint 原子替换+fsync。半行日志原封保留在旧 segment，新 segment 写 interrupted 事件及恢复映射。fingerprint 覆盖冻结输入、配置、源码和环境；允许设备温度的正常波动但不允许模型/依赖变更。
- [ ] **技术失败**（OOM、NLL错误、timeout、interrupted）保留主失败，不自动重跑洗白；允许每组至多1轮五 profile 配对 supplementary，单列。QA 主失败以0分进入端到端质量；PPL主失败导致严格完成度 partial，即使补跑成功也不补成主成功；修复代码/配置后另起 batch。
- [ ] **设备无效**（冻结温度上限、确认热降频、功耗模式变动或其他 GPU 干扰）使整组无效；原组保留，最多2轮整组 device_replacement，取最早完整有效组，并记录 supersedes。替换组任一技术失败按技术失败规则处理；2轮仍无有效组则 partial/blocked。不得只重测较差 profile。
- [ ] `--resume` 仅运行未开始的主任务及账本预先创建的有限替换任务；中断中的未知结果记 interrupted，不静默回到 pending。所有任务达到终态后停止 worker。旧 smoke CLI 保留；旧 QA 条件 PPL 禁止混进主 corpus PPL。
- [ ] 通过单测和小 fixture 端到端控制器演练，fixture 输出标明 simulated、不得进入真实 acceptance；定向提交 `Add resumable Track A batch execution`。

### Task 8：指标汇总、CI、工程判定与阶段验收

**Files:** Create `workspace/experiment/quality_metrics.py`、`workspace/experiment/analyze_track_a.py`、`workspace/tests/test_track_a_analysis.py`；既有 `workspace/experiment/analyze_quality.py` 接口保留，必要时只委托公共答案评分逻辑。

**Interfaces:** `score_answers(prediction: str, references: list[str]) -> dict[str,float]`、`classify_budget(ci_low: float, ci_high: float, threshold: float, direction: str) -> str`、`analyze_batch(batch_dir: Path) -> dict`、`acceptance_report(batch_dir: Path, summary: dict) -> dict`；后两者位于 analyze_track_a.py，返回值分别落盘 summary.json、acceptance.json。

- [ ] 写 `test_ratio_budget_three_way_ci`：上界预算1.05时CI[1.00,1.04] pass，[1.06,1.08] fail，[1.02,1.08] inconclusive。写 `test_failed_qa_is_zero_not_missing`、`test_conversations_equal_weight`、`test_alias_max_score`、`test_partial_ppl_never_strict_passes`、`test_duplicate_target_fails_acceptance`、`test_small_cannot_claim_full`、`test_device_invalid_group_not_cherry_picked`。
- [ ] 运行 `PYTHONPATH=workspace python3 -m pytest workspace/tests/test_track_a_analysis.py -q`，确认新增失败。
- [ ] PPL=exp(sum_nll/sum_target_tokens)，先用 float64 合计；逐语料验证冻结目标覆盖100%、重复计分0、有限值100%。缺任一强制组合输出 partial，无完整主 PPL；可另列共同成功子集 exploratory，不能冒充主结果。显示首窗上下文不计分及原生首 token 语义。
- [ ] PPL按语料连续32窗口成block（最后短block保留），seed42做10000次配对 block bootstrap，每次对五 profile 抽同一组 block、重新合计NLL/token求比值。QA按会话配对bootstrap，LongBench按题并按任务分别报告；性能按同一轮配对重复bootstrap。CI 是有限子样本不确定性，不外推全集。
- [ ] 答案归一化为 NFKC→lower→Unicode P* 标点替空格→合并空白；aliases各算EM/token F1取最大，空参考排除于冻结前，不把空预测算正确。会话内检查点平均后跨会话等权，附micro分；失败输入计0；成功条件分数另列。LongBench只EM/F1，不算历史一致性。
- [ ] 生成吞吐=`成功配对组生成token总数/成功配对组service秒总数`；goodput 分子为该 profile 全部成功主请求的生成 token，分母为其全部主请求已消耗时间（含失败），不能只给成功配对子集加失败时间。无成功输出时 goodput=0（总时间>0），空任务集为null。同时报告各 profile 失败率、EOS比例及长度。TTFT/TPOT主摘要用有效配对请求中位数及profile/FullKV比，n<2不计算TPOT并报告可用覆盖；`classify_budget.direction` 只接受 `upper`/`lower`。
- [ ] CUDA allocated/reserved、RAM/RSS、实际KV各列；prefill KV savings=`1−profile_bytes/full_bytes`；对2K/8K五轮配对统计和CI，complete=false则该预算unavailable。峰值字段标注来源/采样模式，不以系统边界max冒充峰值。
- [ ] 选全局20个高影响唯一窗口：按各窗口 `max_profile(mean_nll_profile−mean_nll_full)` 降序、dataset/window_id打破平局；仅从五profile完整有效主配对中选。每窗全部五profile额外重复3次，保存选择依据和与主跑分离的稳定性表；不足20或主测不全注明partial，不填补虚构窗口。不改变主样本或主CI。
- [ ] 第一遍 corpus 完成后 analyze 可写 provisional summary 和冻结 top20清单供 ppl_repeat；最后一遍分析纳入 repeats，但不把provisional当final验收。Matplotlib 使用Agg，产出 CSV/JSON、PPL/资源/性能图、失败清单和 report.md；图对应的原始表保留。
- [ ] acceptance 分别输出 measurement_valid、experiment_complete_small、experiment_complete_full、profile_budgets；small batch 的 full永远false；工程负结果不自动令测量invalid。单测通过后定向提交 `Analyze paired Track A measurements and acceptance`。

### Task 9：最小工具镜像、运行包装与可复核归档

**Files:** Modify `docker/Dockerfile.track_a`、`compose.yaml`、`scripts/build_track_a.sh`、`README.md`；新增依赖若触及通用说明同步 `docker/requirements.txt`，实际 Track A 版本锁定写 Create `docker/requirements.track_a_tools.txt`；Create `scripts/track_a.sh`、`workspace/experiment/archive_track_a.py`、`workspace/tests/test_track_a_archive.py`；相关既有布局/挂载测试按新合同更新。

**Interfaces:** wrapper `./scripts/track_a.sh <command> --batch-id ID [args]` 映射到容器 `/results/track_a/ID`；build 分派到只构建 Track A 的脚本，其余分派 Task 7 CLI。归档输出 `archive_batch(batch_dir: Path) -> Path`、`verify_archive(batch_dir: Path) -> dict`，后者返回完整性检查结果。

- [ ] 写 `test_archive_requires_environment_and_source`、`test_archive_detects_tampering`、`test_archive_excludes_credentials`、`test_archive_has_small_true_full_false`、`test_data_mount_is_writable_only_for_prepare`、`test_wrapper_never_starts_track_b`。运行新增文件和既有 `test_results_mount.py`/`test_repository_layout.py`，确认目标变更先失败。
- [ ] 工具镜像固定 `tailguard-experiment:track-a-small-v1`，保留旧 `tailguard-experiment:track-a`。Dockerfile为原依赖内容命名 base 阶段，在其后追加工具层只装 zstandard==0.23.0、matplotlib==3.9.4，不改动前面 torch安装层；构建前检查缓存可复用。不因cache miss自动重装全部大依赖，先返回容量/构建blocked并留日志。
- [ ] build脚本增加可选镜像tag/target配置，只构建profile-eval，保留构建锁。现有“存在B镜像则要求删除”改为本任务不要求删除任何镜像；若磁盘不足直接blocked。所有五profile使用同一最终工具镜像，记录新旧inspect，构建后重跑真实编译链检查。
- [ ] Compose仅Track A服务增加 `EXPERIMENT_DATA_ROOT`、`EXPERIMENT_MODEL_ROOT`、`RESULTS_ROOT`、`TRACK_A_CACHE_ROOT` 绝对挂载变量和 `TRACK_A_IMAGE`。默认评估 /data、/models只读，prepare由wrapper显式单次将/data改可写，其他阶段拒绝隐式下载。保留现有CUDA/宿主库挂载并验证源路径存在。
- [ ] cache挂载至容器 `/cache`，设置 `TORCH_EXTENSIONS_DIR=/cache/torch_extensions`、MAX_JOBS=2、HF缓存路径；Quanto实际build目录若不读取该变量，额外显式绑定其既有扩展build路径到SSD并记录。不得仅设置变量便宣称缓存迁移成功。
- [ ] preflight核验根盘空闲≥1GiB、SSD空闲≥5GiB，且各实际落盘分区都满足预计新增量×2+该保留量；Docker layer默认仍在root，不能把SSD空闲当作root构建容量。检查结果/数据权限、挂载实际路径、nvcc/g++、宿主依赖、型号/模型位置长度及tokenizer。缺失则blocked，不清理空间求通过。
- [ ] 设备默认策略：当前30W模式及实际时钟冻结；可读 `tj-thermal` 起始≤55°C，任一请求期间≥80°C无效，30min无法降至起始温度则blocked。记录所有可读CPU/SoC/Tj热区、频率、功率、模式及其他GPU进程；GPU热区不存在时明确标注。硬件预实验若证明默认不可用，只能冻结前改配置并重做校准，主测不得动态放宽。
- [ ] source快照包含本批实际运行源文件与哈希、git revision/status及明确补丁；环境含image inspect/ID/RepoDigests、Dockerfile/依赖锁、构建及编译日志、pip freeze、宿主库/扩展二进制hash、设备配置、全部实际argv。`.env`不归档，仅导出白名单非敏感参数；日志也需避免凭据。
- [ ] archive调用acceptance_report：成功、partial和blocked均可形成诚实归档。清单覆盖选中文本/token、原始日志、环境、分析；自身不入自身hash。完成后不修改v1；重新分析写v2并保存新的版本化清单，不覆盖旧验收/原始数据。保存SSD源shard引用及模型依赖说明，保留镜像与环境，不执行prune/down删除。
- [ ] 运行 `PYTHONPATH=workspace python3 -m pytest workspace/tests -q`、`docker compose config --quiet`、`bash -n scripts/track_a.sh scripts/build_track_a.sh`、`git diff --check`。最终容器显式运行两个runtime测试文件，报告不能将未跑/skip算作通过；归档测试重新计算hash通过。
- [ ] 定向提交以上文件及实际更新测试：`Package and archive reproducible Track A batches`。

## 5. 指标落地：实测变量、计算和来源

此表为执行时速查，详细语义以指标文档及Task 5/6/8为准。

| 指标 | 实测变量与获取位置 | 算式/条件 |
|---|---|---|
| PPL | processor读取原始logits；每窗sum_nll、target_count；window offsets来自冻结token | `exp(ΣNLL/Σtargets)`；首8192仅上下文，各后续目标恰计一次 |
| PPL比/变化 | 同语料同目标五profile NLL | `exp(meanNLL_profile−meanNLL_full)`；绝对PPL并列 |
| EM/F1 | 原始输出文本、aliases、conversation/turn ID、终态 | normalization后评分；失败0；会话等权；aliases取max |
| 吞吐/goodput | output_ids数量、start/end_ns、status | 先加tokens/时间再相除；失败时间仅进入goodput；不可平均请求tokens/s冒充总体 |
| TTFT | start_ns、first_token_ns；原生事件+CUDA同步 | `(first−start)/1e6` ms |
| TPOT | first/last_token_ns、n_output | `(last−first)/(n−1)/1e6` ms；n<2=null |
| end-to-end | start/end_ns | `(end−start)/1e6` ms；与PPL时间分列 |
| KV收益 | cache hook在prefill后/最终获取实际storage | CPU/GPU分开、底层storage去重；savings=1−profile/full |
| CUDA峰值 | 每请求reset后的torch.cuda peak allocated/reserved | 两列分别报，非整机RAM |
| 系统内存/swap | worker身份绑定的proc/sysfs/tegrastats采样与边界 | RSS、RAM、MemAvailable、SwapUsed分别报；降级边界不能叫峰值 |
| 监控开销 | 8K同profile固定输入off/on各5次配对 | wall、TTFT、decode tokens/s任一绝对相对变化≤3% |
| 有效覆盖/失败率 | 冻结task表和追加式终态账本 | 目标/终态/成功覆盖分开；无记录不等于0失败 |

服务时间从请求开始至同步完成结束，不含模型加载/首次编译/组间冷却；日程预算包含这些费用。监控开销与首末token观测的基础instrumentation边界在报告明确，不能声称测到了所有潜在观测开销。

### 5.1 当前实测基础与缺口（2026-11-02）

目标是交付本节全部指标。当前已完成的真实 GPU pilot 和 supplementary run 只作为前期证据，不计入尚未冻结的 Small 主测：

- `track-a-small-pilot-20261102-204951`：两个真实 QA 输入，五个 profile，每输入重复两次，共 20 次生成成功。
- `track-a-small-supplementary-20261102-01`：另外两个真实 QA 输入，同样完成 20 次生成，五个 profile 内各样本的两次输出一致。
- 现有记录包含原始输出、请求耗时、CUDA peak allocated，可用于探索性 EM/F1 和耗时分析。pilot 的 reference-answer continuation PPL 不属于 profile-specific corpus PPL；supplementary 已显式禁用该评分。
- 当前缺少有效首末 token 时间、完整实际 KV storage、CUDA peak reserved、请求内系统监控、监控开销校准和冻结主任务覆盖率。仅有输出文本及输出 token hash，不能靠重新 tokenize 文本可靠恢复实际生成 token 数。
- 本机已有五个目标 LongBench 任务的原始文件，但正式 QA manifest 尚需按本计划生成并验证；SlimPajama、WikiText-103 的真实语料输入尚未准备齐全。

代码核查发现，`profile_adapter.py` 的自由生成路径在生成结束后才填首末 token 时间，prefill/final cache 快照仍为占位结果，强制 token 路径尚未接入各 profile 的实际策略；`track_a_batch.py` 的主要阶段仍只修改状态。这些缺口必须先修复。现有 129 项纯 Python 测试通过不能证明上述 GPU 计量链路已实现或正确。

运行日志中的 SDPA sliding-window 警告需结合模型实际配置与执行路径查明来源；缺少 attention mask 的问题需修正。不得仅隐藏警告来通过门禁。此前两个批次继续保留 `partial`，不修改旧原始记录或将 supplementary 转为 primary。

### 5.2 后续工作顺序与逐步验收

实现继续在隔离工作树 `/home/misakawu/work/baseline_experiment-track-a-small` 中进行。数据下载可与前面几步并行推进；正式运行必须等待策略、计量、输入和调度门禁全部通过。

| 顺序 | 工作内容 | 完成门槛与指标产物 |
|---|---|---|
| 1 | 修复统一的五 profile adapter（Task 4） | 自由生成与强制 token PPL 均实际应用对应策略；统一并显式冻结 attention backend、Quanto/KVPress 参数；权重全部在 CUDA。修正 attention mask，查清 SDPA 警告。用真实来源的 2K/8K 输入验证策略动作、确定性输出与 cache 生命周期，不以短对话循环补长代替正式输入。 |
| 2 | 接通逐 token 计时与资源观测（Task 6） | 保存实际 `output_ids`、首末 token 时间、同步后的请求起止时间；获取 prefill/final 实际 cache storage、CUDA allocated/reserved、RSS/RAM/MemAvailable/SwapUsed。首末 token 时间来自实际生成事件，不能在返回后补填。 |
| 3 | 验证 PPL 正确性并校准监控（Task 5/6） | FullKV 强制 token NLL 与相同上下文的直接 causal CE 对照；覆盖目标内部 EOS、短尾、原始 logits 和五 profile 8K/128 targets。每 profile 对固定 8K 输入 off/on 各 5 次配对，选出所有 profile 共同满足 ≤3% 开销的监控模式。硬件测试未执行或 skip 不算通过。 |
| 4 | 补齐可追溯输入（Task 2/3） | 准备带不可变 revision、实际文件 SHA256 的 SlimPajama validation 和 WikiText-103 raw test；生成并验证 80 个 QA 输入：TopiOCQA 40、QReCC 30、LongBench 五任务共 10。LongBench context 与 question 放入同一 user 消息；缺来源或配额不足返回 blocked。 |
| 5 | 实现真实 batch 调度、校准与冻结（Task 7、§3.2） | 用真实 worker、任务账本、超时与恢复逻辑替换状态占位入口；单测验证指纹拒绝、半行保留和失败不被补跑洗白。执行独立校准，按耗时选择每语料 131072/65536/32768 token 档位，冻结配置、输入、源码与环境指纹，建立新 Small batch。 |
| 6 | 执行正式 Small 主测（§6） | QA 80×5=400 个主组合；性能 2K/8K×5 profile×5 轮=50 个请求；两语料每个冻结窗口各执行五 profile PPL。按冻结顺序配对轮转，逐请求保留设备有效性、原始指标、日志和终态；预热、编译与冷却单独记账。 |
| 7 | 初步分析与 PPL 稳定性重复（Task 8） | 主 corpus PPL 后写 provisional 分析，冻结 top20 高影响唯一窗口，五 profile 各额外重复 3 次。重复结果单列，不改变主样本、主 CI 或覆盖结论；不足配额记 partial。 |
| 8 | 最终分析、验收与归档（Task 8/9） | 交付本节全部指标、FullKV 比值、配对 95% CI、有效样本数及失败率，输出 CSV、图表、summary、acceptance 和报告；归档输入、原始记录、环境、源码与哈希，并独立重算。缺失指标标 unavailable，主测缺项标 partial。 |

每项代码修复先补能够暴露缺陷的测试，再实现并运行对应测试；五 profile 策略、逐 token 时间、缓存布局和 PPL 等语义必须在最终镜像内通过真实 GPU 测试。正式冻结后变更代码、模型、依赖或语义配置，应建立新 batch。

### 5.3 全指标交付清单

以下清单用于核对最终报告是否取得第 5 节每一项指标。所有比较限定于同一冻结 Small 输入，不外推为 Full 结果。

| 指标 | 最终必须交付的内容 |
|---|---|
| PPL | 两语料分别报告五 profile 的总 NLL、总 target count、绝对 PPL、窗口覆盖及错误清单；目标重复计分为 0，完整主目标覆盖为 100%。 |
| PPL 比/变化 | 各 profile 相对 FullKV 的 PPL 比、相对变化和配对 block-bootstrap 95% CI；同时保留绝对 PPL，不平均窗口 PPL。 |
| EM/F1 | 原始输出与答案 aliases；TopiOCQA/QReCC 会话等权 EM/F1、micro 分和配对 CI；LongBench 按任务单列；主失败计 0，成功条件分数另列。 |
| 吞吐/goodput | 实际输出 token 数、成功配对服务时间与全部主请求耗时；分别报告含 prefill 的生成吞吐、包含失败时间的 goodput，以及 decode tokens/s。不得平均请求速率代替总体速率。 |
| TTFT | 实际首 token 事件时间、每请求 TTFT、有效配对中位数、profile/FullKV 比和配对 CI。 |
| TPOT | 实际首末 token 时间和输出数；逐请求 TPOT、中位数、profile/FullKV 比、配对 CI 及可用覆盖率；输出不足 2 token 为 null。 |
| end-to-end | 逐请求同步服务时间及有效配对摘要，与 PPL、模型加载、首次编译和冷却耗时分列。 |
| KV 收益 | prefill 与 final 的实际 CPU/GPU cache storage，量化 residual、scale/zero 等组件、每层 shape/dtype/长度及去重依据；报告 prefill savings 与配对 CI。枚举不全则 unavailable，不以 FP16 理论估算补齐。 |
| CUDA 峰值 | 每请求 peak allocated、peak reserved，以及 before/prefill/final 边界值；说明 reset 与同步规则，分别报告，不能替代整机 RAM。 |
| 系统内存/swap | 请求身份绑定的 RSS、RAM、MemAvailable、SwapUsed 及变化量；附采样频率、设备状态和原始日志。仅边界采样时明确标为 observed boundary max。Jetson RAM 与 CUDA 数值不相加。 |
| 监控开销 | 五 profile 各自 off/on 五次配对的原始值；wall、TTFT、decode tokens/s 的配对相对变化和共同冻结监控模式，阈值为绝对相对变化 ≤3%。 |
| 有效覆盖/失败率 | 从冻结任务表计算目标、终态和成功覆盖；按 phase/dataset/profile 报告失败类型与设备有效率。区分 primary、device replacement、supplementary 和 calibration，保留全部失败证据。 |

最终产物位置为 `/home/misakawu/work/results/track_a/<new_batch_id>/analysis/v1/`，包含 `summary.json`、`acceptance.json`、原始汇总 CSV、图表和 `report.md`；批次根目录生成不包含自身的 `archive_manifest.json`。工程预算 pass/fail/inconclusive 与测量有效性、Small 完成度分别报告。

## 6. 未来实际执行 runbook

下面命令是**待实现接口**，本计划保存时不能直接假定已可运行。到Task 9完成后，在隔离实现工作树执行；batch_id必须唯一，已有目录init报错。wrapper负责读取白名单配置、传入实际source/image指纹、选择正确Compose entrypoint，不继承旧track_a入口误运行。

```bash
export RESULTS_ROOT=/home/misakawu/work/results
export EXPERIMENT_DATA_ROOT=/home/misakawu/work/baseline_experiment/data
export EXPERIMENT_MODEL_ROOT=/home/misakawu/work/baseline_experiment/data/models
export TRACK_A_CACHE_ROOT=/mnt/ssd/tailguard-track-a-cache
export TRACK_A_IMAGE=tailguard-experiment:track-a-small-v1
export TRACK_A_BATCH_ID=track-a-small-20261027-01
export TRACK_A_PROJECT_STARTED_AT=2026-10-27T00:00:00Z

./scripts/track_a.sh init --batch-id "$TRACK_A_BATCH_ID" --stage small --project-started-at "$TRACK_A_PROJECT_STARTED_AT"
./scripts/track_a.sh build --batch-id "$TRACK_A_BATCH_ID"
./scripts/track_a.sh preflight --batch-id "$TRACK_A_BATCH_ID"
./scripts/track_a.sh prepare --batch-id "$TRACK_A_BATCH_ID"
./scripts/track_a.sh verify_profiles --batch-id "$TRACK_A_BATCH_ID"
./scripts/track_a.sh calibrate --batch-id "$TRACK_A_BATCH_ID"
./scripts/track_a.sh freeze --batch-id "$TRACK_A_BATCH_ID"
./scripts/track_a.sh run --batch-id "$TRACK_A_BATCH_ID" --phase generation --resume
./scripts/track_a.sh run --batch-id "$TRACK_A_BATCH_ID" --phase performance --resume
./scripts/track_a.sh run --batch-id "$TRACK_A_BATCH_ID" --phase corpus_ppl --resume
./scripts/track_a.sh analyze --batch-id "$TRACK_A_BATCH_ID" --provisional
./scripts/track_a.sh run --batch-id "$TRACK_A_BATCH_ID" --phase ppl_repeat --resume
./scripts/track_a.sh analyze --batch-id "$TRACK_A_BATCH_ID"
./scripts/track_a.sh archive --batch-id "$TRACK_A_BATCH_ID"
```

init/build需要在容器尚不可用时运行：wrapper在宿主执行不依赖torch的init和构建；其余通过最终工具镜像。build开始前做宿主磁盘快速门禁，完整preflight在build后。示例日期需替换为真实实施起点，不能照抄日期：init记录 created_at 和 project_started_at，deadline=project_started_at+14天；未传项目起点时默认本次init时间。已有实施开发时间必须计入项目起点，不能靠晚init掩盖总体延期。

日常中断恢复示例：对当前未完成phase再次使用同一条 `run ... --resume`。不删除旧segment，不更换batch中的代码，不用补跑覆盖primary。若改代码解决失败，则新ID、新输入/配置指纹，旧batch先分析归档为partial。

## 7. 两周安排与停止规则

| 时间 | 交付物/门禁 |
|---|---|
| D1–D2 | Task0/1；镜像最小工具层、真实来源/编译链核验。尽早暴露资产网络阻塞 |
| D3–D4 | Task2/3/4/5；真实语料/QA候选、五profile原生路径与8K NLL |
| D5–D6 | Task6/7；计时监控、worker、恢复故障注入及设备规则 |
| D7 | 校准、时间预算；选择最大可完成small档；冻结输入/配置/任务表 |
| D8–D11 | QA、性能、两语料主PPL；每日查看覆盖/失败/剩余时间 |
| D12 | 预定稳定性重复与有限补跑；失败分析，不改变主口径 |
| D13–D14 | 最终CI、分层验收、独立重算、归档及环境记录 |

两周从实际开始执行计划计，不从某次成功freeze重新开始；init应记录该项目起点。按剩余时限保留48小时分析归档。来源长期不可得、量化不能核验、最低规模也不适合、热/采样门禁不能通过时，停止下一阶段，归档blocked和已取得的真实证据；这不等于有效小规模实验已经交付。到期未跑完则如实partial，不删未完成任务来凑“完成”。

## 8. 失败分类与可恢复边界

| 情况 | 行为 | 对严格完成度的影响 |
|---|---|---|
| 下载超时/缺revision/hash | 保存source错误，离线可追溯导入后冻结前重检 | 门禁blocked，不生成虚假PPL |
| Quanto编译/加载/量化动作失败 | 保存编译日志与宿主依赖；修复后重新verify全部profile | 必选profile未过，blocked |
| 8K NLL/allocator异常 | 留错误，定位；不能把8K改2K替代 | verified前blocked；主测发生则partial |
| QA技术失败 | 保留primary，端到端0分；附有限配对supplementary | 按数据集成功率≥90%门禁判断；不能去掉失败 |
| PPL主技术失败 | 不将success补跑覆盖；共同成功集仅exploratory | 本batch严格主PPL不完整，partial |
| 明确设备无效 | 整组保留但不纳入有效性能/质量样本，最多2轮成组替换 | 有完整有效替代组才能恢复有效覆盖 |
| 指纹变化 | 拒绝resume，记录invalid；另起batch | 旧批不声称可比 |
| 写入中断 | 半行segment保留，未知inflight记interrupted，新段继续 | 技术失败按原规则计；未开始任务可续跑 |
| CI宽/结果负面 | 报inconclusive/fail及样本量 | 不自动影响测量有效性或实验完整性 |

## 9. 最终验收与归档检查单

### 9.1 small严格完成标准

- [ ] 五必选profile在2K/8K原生语义与PPL校验全部通过，真实cache/量化证据齐全。
- [ ] 两套真实语料、选定阶段N、模型/tokenizer/source不可变版本、全部输入hash齐全；freeze后未改样本。
- [ ] 每个语料每profile主PPL目标覆盖100%，重复计分0，NLL有限；不存在用supplementary填掉技术失败。
- [ ] 80个QA输入×5profile共400个主组合终态覆盖100%；TopiOCQA、QReCC、LongBench各数据集每profile成功率≥90%；失败进入端到端零分。
- [ ] 固定2K/8K各5轮有效配对性能组完成，时间戳和实际KV/CUDA内存可用；TPOT不足2token的请求明确不可用，若某组长度无足够有效配对样本则该延迟预算unavailable，不宣布工程通过。
- [ ] top20窗口全部五profile额外3次稳定性运行完成；不足或存在失败如实列明，严格完整度标partial。
- [ ] 监控≤3%且模式冻结，设备有效；RAM峰值若因边界采样不可测，报告显式降级，此项不阻碍其余有效指标交付。
- [ ] 结果可从原始NDJSON/token/manifest离线重算；summary、acceptance和报告一致；archive清单重新校验通过。
- [ ] small/full完成标志分开；报告不写完整10M、Track B/C或总体Go结论。

### 9.2 工程预算验收

按第1.2节对每个非FullKV profile逐指标写点估计、配对95%CI、pass/fail/inconclusive/unavailable、有效样本数和失败率。FullKV自比较无KV收益预算；LongBench独立报告，不用于合并掩盖核心会话质量下降。任何“优于/不劣于”结论须受相应CI与有效性支持；五轮性能或十会话CI宽是允许的证据不足。

### 9.3 交付内容

- `analysis/v1/report.md`：阶段/样本量、设备与环境、PPL、EM/F1、吞吐/TTFT/TPOT、实际KV/CUDA/系统内存、CI、失败及限制、各profile预算判定。
- `summary.json`、`acceptance.json`、CSV和图表；原始主跑、校准、失败、设备替换、补充重复严格区分。
- 可重建的选中文本/token/QA输入、模型与资产hash、源代码快照、冻结配置及全部实际命令。
- 完整环境信息、镜像身份及恢复说明、Quanto扩展/宿主动态库证据、build与运行日志。
- `archive_manifest.json`及校验结果；环境和缓存保留，至此不做清理或Track B操作。

## 10. 计划自查记录

- 规范覆盖：PPL/生成/内存/延迟/零样本质量分别落在Task5/6/8；环境和量化阻塞在Task4/9；来源、检查点和泄漏在Task2/3；预算、CI、完成度在Task1/8。
- 接口一致：共享类型只在Task1定义；校准依赖计量模块而非最终分析；acceptance_report明确定义在analyze_track_a.py；archive消费其结果；prepare不是freeze，deadline不因freeze重置。
- 恢复闭环：primary技术失败、设备无效替换和supplementary三类分开；补跑有限；半行保留；冻结后改代码必须新批次。
- 阶段闭环：small三档均有精确窗口/目标数量；时间预测包括五profile两语料与非PPL费用；严格验收不会把small当full。
- 审查重点：来源失败、EOS/原始logits、中断/指纹、QA未来泄漏、统一内存/热/监控降级均有对应测试。
- 本文状态：待实施计划。文档检查通过不代表代码、硬件测试、语料获取或实验已通过。

## 11. Docker 环境需求

Track A 使用 Jetson 原生 ARM64 容器。实验所需的 PyTorch 安装在容器内，宿主机无需另装 Torch。环境是否可用，应在实际实验镜像和挂载配置下检查。

### 11.1 宿主机与 GPU

| 项目 | 要求 |
|---|---|
| 硬件与架构 | Jetson AGX Orin，aarch64 |
| 系统 | 使用当前 Jetson Linux R36.5.2，记录实际版本 |
| Docker GPU 支持 | 安装 NVIDIA Container Toolkit，Docker 注册 `nvidia` runtime |
| CUDA | 使用与当前 NVIDIA PyTorch 匹配的 CUDA 12.6 |
| 功耗与时钟 | 冻结当前 30W 模式和实际时钟设置，归档设备状态 |
| 内存 | 能同时容纳完整 FP16 7B 权重、输入和 KV cache；按 8K/16K 实际请求核验，禁止 CPU offload |

2026-10-27 已在现有 `tailguard-experiment:track-a` 容器中确认：`torch.cuda.is_available()` 为 true，识别到一个 Orin GPU，CUDA 张量计算成功，`nvcc` 和 `g++` 均可找到。该检查证明基础 GPU 环境可用，尚不能证明五个 profile、Quanto 扩展或 8K PPL 已通过验收。

### 11.2 镜像与依赖版本

基础镜像沿用 `nvcr.io/nvidia/l4t-cuda:12.6.11-runtime`。最终工具镜像使用 `tailguard-experiment:track-a-small-v1`，保留旧 `tailguard-experiment:track-a`。五个 profile 必须使用同一个最终镜像，记录 image ID、RepoDigests 和 `pip freeze`。

| 依赖 | 固定版本或要求 |
|---|---|
| Python | 3.10 |
| PyTorch | `2.5.0a0+872d972e41.nv24.08`，使用 NVIDIA aarch64 CUDA wheel |
| Transformers | `4.51.3` |
| optimum-quanto | `0.2.7` |
| KVPress | 固定完整 40 位 commit；当前安装包版本为 `0.2.10`，包版本不能代替源码 commit |
| NumPy | `1.26.4` |
| pytest | `8.3.5` |
| zstandard | `0.23.0` |
| Matplotlib | `3.9.4` |

其余依赖沿用 `docker/requirements.track_a.txt`；新增工具包锁定在 `docker/requirements.track_a_tools.txt`。工具层放在原有大依赖层之后，构建前检查缓存，避免因新增工具文件使 Torch 安装层失效。不得因缓存未命中自动重装全部大依赖。

### 11.3 Quanto 编译工具与动态库

容器必须能访问 CUDA 12.6 的 `nvcc`、头文件和开发库，以及 `g++`、`make`、`ninja`。构建环境保留 `build-essential`、`cmake`；现有镜像构建所用的 `rustc`、`cargo` 也予以保留。

保留当前已验证可用的 NVTX、CUPTI、cuSPARSELt、OpenBLAS 和 Jetson 驱动库挂载及搜索路径。记录实际加载的库路径和 hash，不能仅凭目录存在判断依赖完整。

编译与缓存环境变量至少包括：

```bash
CUDA_HOME=/usr/local/cuda
TORCH_EXTENSIONS_DIR=/cache/torch_extensions
MAX_JOBS=2
HF_HOME=/cache/huggingface
```

Quanto 若使用包内固定的 `extensions/cuda/build` 目录，需要将实际 build 目录额外挂载到 SSD，并检查真实产物的落盘位置。仅设置 `TORCH_EXTENSIONS_DIR` 不能证明缓存已迁移。验收时必须实际编译、加载并执行 4bit KV 操作，保存编译日志、扩展二进制 hash 和缓存观测；安装或 import 成功均不足以通过。

### 11.4 挂载与权限

| 宿主机路径 | 容器路径 | 权限与用途 |
|---|---|---|
| 本批实际执行源码的 `workspace/` | `/workspace` | 源码和实验入口，归档实际使用的快照 |
| `/home/misakawu/work/baseline_experiment/data` | `/data` | 评测阶段只读；prepare 显式单次改为可写 |
| `/home/misakawu/work/baseline_experiment/data/models` | `/models` | 只读，保存完整 FP16 权重与 tokenizer |
| `/home/misakawu/work/results` | `/results` | 可写，批次结果写入 `/results/track_a/<batch_id>/` |
| `/mnt/ssd/tailguard-track-a-cache` | `/cache` | 可写，保存下载和编译缓存 |
| `/usr/local/cuda` | `/usr/local/cuda` | 只读，提供宿主 CUDA toolkit |
| `/usr/bin/tegrastats` | `/usr/bin/tegrastats` | 只读，设备采样工具 |

保留现有宿主动态库挂载，启动前逐项确认源路径存在。容器 UID/GID 应与结果和缓存目录权限匹配，保证这些目录可写。数据和模型路径变量必须用于实际 volume 配置，不能只传入同名环境变量。

沿用以下运行配置；`shm_size` 是共享内存配置，不代表模型可用显存或整机内存：

```yaml
runtime: nvidia
ipc: host
shm_size: 2g
working_dir: /workspace
environment:
  NVIDIA_VISIBLE_DEVICES: all
  NVIDIA_DRIVER_CAPABILITIES: all
```

### 11.5 存储与执行入口

根盘至少保留 1GiB，SSD 至少保留 5GiB；各实际落盘分区还须满足“预计新增量×2＋保留空间”。Docker layer 默认仍写根盘，不能用 SSD 空闲量代替根盘构建容量。2026-10-27 检查时根盘约余 2.5GB、SSD 约余 1.8TB，这只是当时的快照，构建前需要重查。

`init` 和 `build` 在宿主执行，其余阶段通过 Compose 进入最终工具镜像。wrapper 必须显式分派构建和容器命令，并使用 `python3 -m experiment.track_a_batch` 作为批次入口，覆盖旧的 `experiment.track_a` smoke entrypoint。宿主机直接调用批次 Python 模块不能代替容器运行。

### 11.6 当前缺项与验收条件

2026-10-27 检查时，旧 Track A 镜像中的 CUDA/PyTorch 可用，模型四个权重分片和 tokenizer 文件存在；尚未构建 `tailguard-experiment:track-a-small-v1`，旧镜像缺少 `zstandard`、`matplotlib`，计划中的 SSD 缓存目录尚不存在。wrapper 仍直接调用宿主 Python，尚未按上述要求进入 Docker。

环境验收还需完成以下检查并保存原始证据：

- [ ] 在最终镜像中执行 CUDA 张量计算，加载完整 FP16 模型，确认全部权重位于 CUDA。
- [ ] 五个 profile 分别完成 2K/8K 双重复，核验输出确定性、实际 cache 和压缩/量化动作。
- [ ] Quanto 扩展实际编译、加载和执行成功，编译缓存确实落在 SSD。
- [ ] 8K 强制 token PPL 通过 NLL 等价检查，复测历史 allocator 错误；不得用 2K 结果替代。
- [ ] 验证数据只读、prepare 单次可写、结果与缓存可写，以及监控所需设备信息可读。
- [ ] 保存最终镜像身份、依赖版本、宿主动态库与扩展 hash、实际 argv 和设备状态。

上述检查通过后才能进入后续实验阶段。CLI 状态更新或 Python 单测通过均不能代替真实容器验收。
