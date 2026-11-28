# Track A 正式 Small 实验执行计划

> 执行时按任务顺序推进；所有复选框初始均为未完成。本文件只描述工作，不代表实验已开始或通过。

**目标：** 停止加速优化，将指定临时文件和修改备份归档到 SSD，在修复后的隔离工作树中启动无项目截止时间的新 Track A Small 批次，并完成测量、复核和归档。

**实施方法：** 复用现有隔离工作树、镜像、模型、真实输入及实验框架。为无期限批次增加显式配置路径，提供可恢复的串行执行入口；正式任务继续使用既有 worker、账本和分析实现。

**依据：** `/home/misakawu/work/baseline_experiment/交接文档.md`、`trace A执行plan.md`、`指标文档.md`及本轮用户决定。

## 固定约束

- 执行目录：`/home/misakawu/work/baseline_experiment-track-a-small`；原工作树保留为文档和历史工作区。
- 保留两处工作树的既有修改，不 reset、stash、批量覆盖或执行 `git add .`。
- 停止加速优化；不修改 profile、模型、量化参数、输入或评价阈值来改善结果。
- 五个 profile 固定为 `full_transformers`、`quantized_cache_4bit`、`snapkv_keep_50`、`snapkv_keep_20`、`streamingllm_keep_20`。
- 模型为 Qwen2.5-7B-Instruct 原始 FP16，attention backend 为 `sdpa`；seed=42，batch size=1，greedy，max_new_tokens=128。
- 两语料各 131072 token；PPL context=8192、target block=128。共 9600 条主 PPL、400 条 QA、50 条性能请求；稳定性目标为 300 条。
- 不设置项目 deadline；请求、冷却和设备门禁仍有各自的超时限制，有限替换和技术补跑上限保持不变。
- 旧批次的项目起点、deadline、逾期、中断及失败证据保持原样。
- 同一时间只运行一个 GPU 实验。不得运行 Track B/C，不删除镜像、模型、数据、缓存或历史结果。
- 内存控制通过流式文件操作、单 worker 和阶段间结束 worker 实现；不改 swap、不做 CPU offload、不主动清空系统 page cache。

## Task 1：盘点并归档临时材料

**范围：** 两个工作树；归档位置 `/mnt/ssd/tailguard-track-a-archives/<UTC时间戳>/`。

- [ ] 记录两个工作树的 HEAD、分支、`git status --porcelain=v1 -z`、tracked diff、未跟踪文件清单及符号链接信息。
- [ ] 检查 Docker 容器、实验 worker、磁盘、RAM 和 swap；目标归档分区需满足预计新增数据两倍加 5 GiB 余量。
- [ ] 将两个工作树的二进制 diff 和未提交源码、测试、文档备份至 SSD。排除 `.git`、模型、数据、结果、缓存、`.env`、密钥和凭据；符号链接只记录链接本身，不跟随目标。
- [ ] 逐个检查三个临时探针无正式依赖后，归档并核对 SHA256，再从执行工作树移除：
  - `workspace/benchmark_ppl_repair.py`
  - `workspace/legacy_ppl_processor_repair.py`
  - `workspace/probe_quantized_repair.py`
- [ ] 保留 `verify_track_a_repair.py`、其测试、修复报告及 `.superpowers` 历史日志。
- [ ] 仅删除执行工作树 `workspace/` 内的 `__pycache__`、`.pyc` 和根目录 `.pytest_cache`。
- [ ] 生成清理清单，记录源路径、归档路径、大小、SHA256、删除项及前后磁盘/RAM 状态；验证所有副本哈希。
- [ ] 保存旧批次 `archive_manifest.v2.json` 哈希及状态，后续确认未变。

**完成条件：** 只有清单内临时文件被移出；所有移出的非再生文件可从 SSD 恢复，工作树其他既有修改和旧实验未变。

## Task 2：添加无 deadline 支持

**修改文件：** `workspace/experiment/track_a_batch.py`、`workspace/experiment/runtime_calibration.py`、相应测试及 `scripts/track_a.sh` 参数转发。

**接口：**

```python
init_batch(
    batch_dir: Path,
    stage: str,
    project_started_at: str | None = None,
    *,
    no_deadline: bool = False,
) -> dict
```

```python
summarize_runtime_calibration(
    rows,
    config,
    qa_counts,
    *,
    remaining_s: float | None,
    startup_s: float,
)
```

CLI 增加 `init --no-deadline`。现有 `BatchConfig.deadline_utc: str` 保持兼容，空字符串代表无期限。

- [ ] 为 `init_batch(..., no_deadline=True)` 添加测试：写入空 `deadline_utc`，保留 `created_at` 和传入的项目起点；默认调用仍为项目起点加 14 天。
- [ ] 测试已有非空 batch 目录仍拒绝初始化，CLI wrapper 会转发 `--no-deadline`。
- [ ] 为校准添加测试：无期限时 `remaining_s is None`、选中 131072、严格 JSON 序列化成功；缺样本、非有限时长、设备无效和监控未达标仍失败。
- [ ] 有期限模式保持当前逻辑及降档行为；禁止空 deadline 搭配数字剩余时间或有期限搭配 `None`。
- [ ] 实现 deadline 分支：只有非空值才解析日期并扣除 48 小时；无期限固定选取 131072，不以估算耗时降档。
- [ ] 校准摘要增加所选规模的预计耗时，沿用当前保守预测公式；估计只用于报告，不用于无期限阻断。
- [ ] 测试 freeze 和 resume 保留空 deadline，并确认请求超时、设备冷却和替换上限不变。
- [ ] 运行针对性单测和 `git diff --check`；本任务验证命令：

  ```bash
  PYTHONPATH=workspace python -m pytest \
    workspace/tests/test_track_a_resume.py \
    workspace/tests/test_runtime_calibration.py \
    workspace/tests/test_track_a_tooling.py -q
  ```

**完成条件：** 空 deadline 是正式支持的配置状态，不借助远未来日期、Infinity 或虚构剩余时间模拟无期限。

## Task 3：正式门禁和可恢复串行流程

**新增文件：** `workspace/experiment/track_a_formal.py`、`scripts/track_a_formal.sh`、`workspace/tests/test_track_a_formal.py`。

**修改文件：** `workspace/experiment/track_a_batch.py`、`workspace/experiment/source_snapshot.py`。

**新增接口：**

```python
verify_measurement_gates(batch_dir: Path, *, model_path: Path) -> dict
run_formal_workflow(batch_id: str, workflow_dir: Path, *, resume: bool) -> int
```

**命令：**

```text
scripts/track_a.sh verify_measurement_gates --batch-id ID
scripts/track_a_formal.sh start --batch-id ID
scripts/track_a_formal.sh resume --batch-id ID
scripts/track_a_formal.sh status --batch-id ID
```

流程状态、PID 和日志存放于 `/home/misakawu/work/track-a-completion/formal/<batch_id>/`，与批次目录分离。

- [ ] 先用假的执行器编写流程测试，覆盖锁冲突、重复启动、门禁失败、phase 退出码 4、有无未终态任务、其他非零退出、指纹变化、只读 status、已归档 resume 和预算失败。
- [ ] 新增本批 GPU 门禁命令，在最终容器中运行 `tests/runtime/test_profile_ppl.py` 与 `tests/runtime/test_monitor_overhead.py`；profile 语义复用 `verify_profiles`。
- [ ] 显式把监控输出写入本批 `calibration/monitor_overhead_1hz.jsonl`；不得从共享目录选择“最新结果”。保存 stdout、stderr、退出码、摘要及原始文件 SHA256。
- [ ] 门禁验证监控数据恰有 50 条，覆盖五 profile × 五 repeat × off/on，无重复，设备有效，并由 `validate_monitor_summary` 验证 3% 阈值。
- [ ] 控制器持有 `/mnt/ssd/tailguard-track-a-cache/track-a-experiment.lock`；发现其他 GPU 容器或 worker 时拒绝启动，不接管未知进程。
- [ ] `start` 创建独立会话，保存 PID、进程启动身份和退出码；`status` 验证进程身份，不修改任务账本。
- [ ] `resume` 仅在本批 worker 确认退出后执行对账；已冻结批次不得重复 prepare、校准、快照或 freeze。恢复前校验源码和冻结指纹。
- [ ] 阶段无 pending 任务时依据账本判定状态，不再次调用会以错误码退出的空 phase。phase 返回 4 且所有目标终态时记 partial 并继续后续可执行阶段；仍有未终态时停下等待 resume；其他非零退出停止。
- [ ] 固定阶段顺序：

  ```text
  init → build复用 → preflight → prepare
  → verify_profiles → verify_measurement_gates
  → calibrate → freeze
  → generation → performance → corpus_ppl
  → analyze → ppl_repeat → analyze
  → independent_verify → archive → verify_archive
  ```

- [ ] 普通 `analyze` 自动判断 provisional，不传不存在的 `--provisional`。主失败保留；补跑和设备替换沿用现有账本规则，不覆盖 primary。
- [ ] 将 `scripts/track_a_formal.sh` 加入 `source_snapshot.SOURCE_PATHS`。
- [ ] 单测、shell 语法和差异检查通过：

  ```bash
  PYTHONPATH=workspace python -m pytest workspace/tests/test_track_a_formal.py -q
  bash -n scripts/track_a.sh scripts/track_a_formal.sh
  git diff --check
  ```

**流程退出码：** 0=流程完成且归档有效（工程预算仍可能失败）；3=门禁或环境阻塞；4=结果已复核归档但实验 partial；其他非零=执行错误并停止。

**完成条件：** 长时间运行不依赖交互会话；状态查询只读，恢复不重复终态任务，归档后无进程继续写批次。

## Task 4：独立结果复核和代码验证

**新增文件：** `workspace/experiment/verify_track_a_formal.py`、`workspace/tests/test_verify_track_a_formal.py`。

**接口：**

```python
verify_formal_results(batch_dir: Path) -> dict
```

CLI：`python -m experiment.verify_track_a_formal --batch PATH --output PATH`。

- [ ] 用 fixture 测试重复/缺失 PPL 目标、错误 NLL 汇总、遗漏失败 QA、性能配对缺失、稳定性覆盖不足及正确负面结果。
- [ ] 复核模块只从原始输入、任务计划及记录重算：PPL 按 `exp(ΣNLL / Σtargets)`；QA 失败计零并按会话等权；性能核对实际 token、吞吐和 TTFT/TPOT；稳定性核对窗口/profile/repeat 完整性。
- [ ] 将重算结果与最新 analysis 对比。`valid` 只表示证据和分析相符，不表示实验完整或工程预算通过；partial 结果也可以一致有效。
- [ ] 更新两份交接文档，追加本轮决策和流程入口，保留旧历史与原 deadline 描述。
- [ ] 停止代码编辑，保存本轮源码和 dirty 状态，执行全量宿主测试：

  ```bash
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=workspace \
    python -m pytest workspace/tests -q \
    -o cache_dir=/mnt/ssd/tailguard-track-a-cache/pytest-formal
  bash -n scripts/track_a.sh scripts/track_a_formal.sh scripts/build_track_a.sh
  git diff --check
  ```

  GPU 测试跳过项单独报告，不视为硬件通过。不要在本步骤执行 GPU 实验。

**完成条件：** 新增代码及全量宿主测试通过；所有正式运行代码已定版。若提交，只精确暂存本轮改动，不夹带同文件既有修改。

## Task 5：创建批次、GPU 门禁并冻结

- [ ] 设置以下路径；检查 `.env` 对变量的覆盖及最终 Compose 配置：

  ```bash
  cd /home/misakawu/work/baseline_experiment-track-a-small
  export RESULTS_ROOT=/home/misakawu/work/results
  export EXPERIMENT_DATA_ROOT=/mnt/ssd/misakawu/baseline_experiment/data
  export EXPERIMENT_MODEL_ROOT=/mnt/ssd/misakawu/baseline_experiment/data/models
  export TRACK_A_CACHE_ROOT=/mnt/ssd/tailguard-track-a-cache
  export TRACK_A_IMAGE=tailguard-experiment:track-a-small-v1
  export TRACK_A_BATCH_ID="track-a-small-formal-$(date -u +%Y%m%dT%H%M%SZ)"
  ```

- [ ] 调用正式流程 `start`。初始化命令必须带：

  ```bash
  ./scripts/track_a.sh init --batch-id "$TRACK_A_BATCH_ID" --stage small \
    --project-started-at 2026-11-02T00:00:00Z --no-deadline
  ```

- [ ] 确认 batch ID 唯一；复用并核验保留镜像实际 ID，不自动重建、拉取或升级依赖。
- [ ] 运行 preflight，记录模型和 tokenizer、真实输入来源、CUDA/扩展、镜像、挂载、SSD 余量、30W 模式及实际时钟。
- [ ] prepare 建立本批独立输入快照；来源 revision/hash 不匹配时停止。主测时数据和模型只读。
- [ ] 运行五 profile 语义、2K/8K、NLL 和监控门禁；将报告指向本批证据。
- [ ] 校准只按实测报告耗时，固定选档 131072。freeze 后核对空 deadline、两语料各 131072 token、9600/400/50 矩阵、五 profile、1Hz 监控和所有指纹。
- [ ] freeze 完成后不修改快照范围内代码、配置、输入和环境；若必须修复，当前批次保留为 partial/blocked，修复后另建 batch。

**完成条件：** 新 batch 已真实冻结，所有门禁证据与唯一输入、代码和环境指纹对应。

## Task 6：正式主测、稳定性和归档

- [ ] 控制器串行运行 generation、performance、corpus_ppl；每阶段结束检查退出码、checkpoint、终态数和 worker 退出状态。
- [ ] 如中断，只通过 `resume` 运行尚未终态任务；技术失败、设备替换、supplementary 各自保留原身份和失败证据。
- [ ] 主任务结束后运行 provisional analysis；依据修复后的选择逻辑生成 top20 有效完整配对窗口，执行 `ppl_repeat`。完整稳定性目标 300 条；不足或失败时保留缺口并报告 partial。
- [ ] 生成最终 analysis；以独立复核模块从原始数据重算，不信任 summary 聚合值。核对任务覆盖、PPL/NLL、QA 计分、配对性能、稳定性、有效性和各 profile 预算。
- [ ] 报告分开列出：测量有效性、Small 完成度、工程预算 pass/fail/inconclusive/unavailable。流程成功不代表预算全通过；4bit 等负面结果如实保留。
- [ ] 关闭批次内所有 worker、采样器和日志句柄。归档前将必要流程事件快照写入批次；之后状态、退出码和日志仅写外部流程目录。
- [ ] 运行 archive，依最新数值版本 `analysis/vN/acceptance.json` 选择对应 manifest；用 `verify_archive` 要求 `valid=true`。
- [ ] 运行 `experiment.track_a_completion`，将结果写入外部流程目录。partial 的退出码 4 是可交付结果，不自动清除失败或无限重试。
- [ ] 外部流程结束后再次验证同一 manifest；比较旧批次和 Task 1 基线哈希，确认历史证据未变。
- [ ] 在原工作树交接文档追加新 batch ID、报告及流程状态路径、最终分层结论和主要限制；不修改新批次归档内容。

**完成条件：** 原始记录、环境和源码快照、独立重算、最终报告、acceptance、manifest、二次校验及清理清单均可追溯。

## 风险处置与默认决策

- 网络资产缺失、镜像不匹配、profile/量化未生效、NLL 错误、时钟/温度异常或磁盘门禁失败：保留日志和状态为 blocked，不生成虚假结果。
- 主请求技术失败：保留 primary 失败；有限补跑单列，不能覆盖原记录。截止时间未设置不等于可无限重试。
- 性能或质量预算失败：继续交付其余有效证据，报告实际 fail；不调参、不删 profile。
- 代码错误发生在冻结后：结束当前批次并保留 partial/blocked；新代码使用新 batch。
- 默认由主代理依次执行各任务，不并行启动 GPU 工作。
- 计划外工作：继续加速、改量化参数、完整 10M Full、清理旧批次、删除镜像或缓存。
