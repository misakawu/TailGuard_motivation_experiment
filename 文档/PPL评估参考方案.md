下面我基于 Sim-LLM 论文，把其中涉及的 PPL 评估整理成一套**可操作的评估方案**。每一部分都会标注论文原文出处，方便你回溯。

---

## 一、评估目标

论文用 PPL 来回答三个问题：

1. **复用相似任务的 KV cache 后，语言建模质量是否下降？**  
   出处：第 4.2 节  
   > “To validate the generation quality of Sim-LLM, we evaluate its PPL on various downstream benchmarks.”

2. **不同缓存大小下，PPL 如何变化？**  
   出处：图 8 标题  
   > “PPL on Wikipedia dataset [45] under different cache sizes”

3. **选择哪一层的 KV 作为复用来源最合理？相似比例和阈值如何影响 PPL？**  
   出处：第 4.3、4.4、4.5 节及图 10、11、12。

---

## 二、数据集

论文使用两个数据集做 PPL 评估：

| 数据集 | 用途 | 原文 |
|---|---|---|
| **SlimPajama 开发集 10M 子集** | 主要 PPL 评估、源层影响、阈值影响 | 第 4.1 节：“All experiments related to the PPL evaluation are conducted on a 10M subset of the development set from SlimPajama [44] and the Wikipedia dataset [45].” |
| **Wikipedia 清洗文章** | 图 8 的 PPL 对比 | 图 8 标题：“PPL on Wikipedia dataset [45] under different cache sizes” |

**操作建议**：

- 选一个大规模、清洗过的通用语料（如 SlimPajama）作为主评估集；
- 选一个领域明确、干净的语料（如 Wikipedia）作为辅助评估集；
- 固定子集大小（论文用 10M token 子集），保证不同方法可比。

---

## 三、模型

论文评估了四个模型：

| 模型 | 参数量 | 原文 |
|---|---|---|
| TinyLlama-1.1B | 1.1B | 第 4.1 节：“TinyLlama-1.1B [18]” |
| Llama2-7B | 7B | 第 4.1 节：“Llama2-7B and 13B [29]” |
| Llama2-13B | 13B | 同上 |
| InternLM2-7B | 7B | 第 4.1 节：“a bilingual LLM, i.e., InternLM2-7B [30]” |

论文特别说明：

> “For the experiments, we utilize the chat versions of Llama2-7B, InternLM2-7B, and Llama2-13B.”

**操作建议**：

- 至少覆盖一个小模型（1B 级）和一个中等模型（7B 级）；
- 如果方法依赖层结构（如顶层 KV），最好再选一个不同层数的模型验证泛化性；
- 使用 chat/instruct 版本时，要统一 prompt 模板。

---

## 四、基线方法

论文对比了五类方法：

| 基线 | 类型 | 原文 |
|---|---|---|
| **Standard Transformer** | 标准全量 KV cache | 第 4.2 节：“The baselines include the standard Transformer models...” |
| **StreamingLLM [46]** | 保留最近窗口 + Attention Sinks | 同上 |
| **H2O [47]** | 基于注意力分数的 Heavy Hitter 驱逐 | 同上 |
| **ZipCache [48]** | 基于量化的 KV cache 压缩 | 同上 |
| **ArkVale [49]** | 可召回的关键值页面驱逐 | 同上 |

**操作建议**：

- 至少包含一个**无压缩标准模型**作为上界参考；
- 包含一个**驱逐类**方法（如 H2O、StreamingLLM）；
- 包含一个**压缩/量化类**方法（如 ZipCache）；
- 包含一个**可召回/页面级**方法（如 ArkVale）。

---

## 五、核心评估变量

论文的 PPL 实验围绕四个变量展开：

### 1. 缓存大小（Cache Size）

出处：图 8、图 9

> “Figure 8: PPL on Wikipedia dataset [45] under different cache sizes”

- 图 8 横轴：256、512、1024、2048；
- 图 9 还测到 4096。

**操作建议**：

- 设置至少 4 个缓存大小档位；
- 记录每个档位下的 PPL、内存、每 token 延迟；
- 观察 PPL 随缓存增大的收敛趋势。

### 2. 源层位置（Source Layer）

出处：第 4.3 节

> “We select several layers from these positions respectively, e.g., layer 3 to 5 for bottom, 14 to 16 for middle, and 30 to 32 for top. The cache size is set to 512.”

- Llama-7B 共 32 层；
- 底层：3–5；中层：14–16；顶层：30–32；
- 缓存大小固定 512。

**操作建议**：

- 在模型总层数的前 10%、中间、后 10% 各选若干层；
- 比较不同源层下的 PPL 和下游准确率；
- 验证“顶层 KV 信息量最大”的假设是否成立。

### 3. 相似任务比例（Similarity Proportion）

出处：第 4.4 节

> “We select tasks from REDDIT [12], MMChat [13], LCCC [14], WIKI [45], GLUE [50], SICK [51] and SNLI [52] to create tasks with varying proportions of similarity, where two tasks are considered similar if their cosine similarity exceeds 0.8. Evaluations are conducted on Llama-7B using the specified task sets, with a fixed prompt length of 512 and a generation length of 4,096.”

- 相似定义：余弦相似度 > 0.8；
- 比例从 0 到 0.99；
- prompt 长度 512，生成长度 4096。

**操作建议**：

- 构造相似比例梯度：0、0.14、0.35、0.53、0.65、0.74、0.89、0.99；
- 每个比例下测 PPL、吞吐量；
- 观察“相似比例越高，PPL 是否略升、吞吐是否明显升”。

### 4. 余弦相似度阈值（Threshold）

出处：第 4.5 节

> “In Figure 12a, the prompt length and the generation length are set to 512 and 4,096, respectively. ... a threshold of 0.8 is preferred.”

- 阈值从 0.1 到 0.9；
- 评估吞吐量、PPL、下游准确率。

**操作建议**：

- 阈值梯度：0.1、0.2、…、0.9；
- 同时记录吞吐、PPL、准确率；
- 找“吞吐—PPL—准确率”的折中点。

---

## 六、评估指标

论文的 PPL 评估不是孤立的，而是和以下指标一起报告：

| 指标 | 含义 | 原文出处 |
|---|---|---|
| **PPL** | 困惑度，越低越好 | 图 8、10、11、12 |
| **吞吐量（Throughput）** | tokens/s 或 requests/s | 图 7a、11a、12a |
| **内存消耗（Memory）** | GPU 内存使用量 | 图 7b、9 |
| **每 token 延迟（Latency per token）** | 推理延迟 | 图 9 |
| **下游零样本准确率** | OpenCompass + lm-eval-harness | 第 4.1 节、表 2 |

**操作建议**：

- PPL 作为**质量主指标**；
- 吞吐、内存、延迟作为**效率指标**；
- 下游准确率作为**任务有效性指标**；
- 三者结合，避免“PPL 低但任务差”或“吞吐高但质量崩”。

---

## 七、评测框架与模式

出处：第 4.1 节

> “The experiment is conducted in the OpenCompass evaluation framework contributors [31] and the lm-eval-harness framework [32].”

> “Two evaluation modes are utilized: perplexity (PPL) and generation (GEN). The GEN mode is used for the CHID and XSum benchmarks, while both PPL (WSCp) and GEN (WSCG) modes are used for the WSC benchmark. The remaining benchmarks are evaluated in the PPL mode.”

**操作建议**：

- 用 **OpenCompass** 做标准化下游评测；
- 用 **lm-eval-harness** 做零样本准确率补充；
- 对选择题/固定答案任务用 **PPL 模式**；
- 对生成任务用 **GEN 模式**；
- 对代词消歧类任务（如 WSC）同时报 PPL 和 GEN。

---

## 八、实验硬件

出处：第 4.1 节

> “The performance of Sim-LLM under single-node scenarios is evaluated on a server with a single Nvidia A100 80GB GPU. Four physical machines, each equipped with four Nvidia A40 40GB GPUs, are used as edge servers to evaluate the performance across edge nodes.”

**操作建议**：

- 单节点 PPL 实验用大显存 GPU（如 A100 80GB）；
- 多节点/边缘场景用中等显存 GPU（如 A40 40GB）；
- 记录 GPU 型号、显存、批量大小，保证可复现。

---

## 九、完整评估流程（可操作版）

综合论文，我整理出如下流程：

### 步骤 1：准备数据

- 主评估集：SlimPajama 10M 子集；
- 辅助评估集：Wikipedia 清洗文章；
- 固定 token 数、prompt 长度、生成长度。

### 步骤 2：选择模型

- TinyLlama-1.1B；
- Llama2-7B；
- Llama2-13B；
- 可选：InternLM2-7B。

### 步骤 3：设置基线

- Standard Transformer；
- StreamingLLM；
- H2O；
- ZipCache；
- ArkVale。

### 步骤 4：控制变量

- 缓存大小：256、512、1024、2048、4096；
- 源层位置：底层、中层、顶层；
- 相似比例：0 到 0.99；
- 余弦阈值：0.1 到 0.9。

### 步骤 5：运行评测

- 用 OpenCompass 官方脚本；
- PPL 模式为主，GEN 模式用于生成任务；
- 零样本，不额外训练。

### 步骤 6：记录指标

- PPL；
- 吞吐量；
- 内存消耗；
- 每 token 延迟；
- 下游零样本准确率。

### 步骤 7：分析

- PPL 随缓存大小的收敛曲线；
- 顶层 vs 中层 vs 底层的 PPL 对比；
- 相似比例 vs PPL/吞吐的权衡；
- 阈值 vs PPL/吞吐/准确率的折中；
- 与基线的 PPL 差距。

---

## 十、论文中的关键结论（可作为预期）

1. **缓存越大，PPL 越好**  
   出处：第 4.2 节  
   > “The PPL achieved by Sim-LLM is better when the cache size is larger.”

2. **顶层 KV 优于中层和底层**  
   出处：第 4.3 节  
   > “top layer outperforms bottom and middle layer in both PPL and downstream task accuracy when performing KV sharing.”

3. **相似比例越高，吞吐越高，但 PPL 可能略升**  
   出处：第 4.4 节  
   > “with the similarity proportion in the task set increasing, Sim-LLM can more effectively leverage the reuse of KVs from similar tasks, thereby accelerating inference and improving throughput, although this may result in a slight degradation in accuracy.”

4. **阈值 0.8 是吞吐与 PPL/准确率的折中**  
   出处：第 4.5 节  
   > “as a trade-off between generation speed and model accuracy, a threshold of 0.8 is preferred.”

5. **驱逐类方法 PPL 更高，量化类方法 PPL 更好**  
   出处：第 4.2 节  
   > “Eviction-based methods, H2O and StreamingLLM, exhibit higher PPL compared to ZipCache, primarily due to their information loss upon token eviction. In contrast, the quantization-based method ZipCache preserves full data integrity, thereby achieving better performance.”

---

## 十一、注意事项

1. **论文未报告误差条**  
   出处：NeurIPS Checklist 第 7 题  
   > “Answer: [No] Justification: Error bars are not reported because of limited computing resources.”  
   因此，复现时应至少报告多次运行的均值，最好加标准差。

2. **PPL 不是唯一指标**  
   论文同时看下游准确率、吞吐、内存、延迟。PPL 低但任务准确率崩，不能算成功。

3. **阈值和相似比例依赖数据分布**  
   0.8 是论文在特定数据集上的折中，跨领域需重新校准。

4. **模型必须一致**  
   论文局限中明确：  
   > “the models deployed across edge servers must be identical.”  
   做跨节点 PPL 评估时，所有节点模型版本要一致。

---

## 十二、一句话总结

**这套 PPL 评估方案的核心是：在 SlimPajama/Wikipedia 上，用 TinyLlama/Llama2/InternLM2 系列模型，以 OpenCompass + lm-eval-harness 为标准框架，在缓存大小、源层位置、相似比例、余弦阈值四个变量下，同时报告 PPL、吞吐、内存、延迟和下游零样本准确率，并与 Standard Transformer、StreamingLLM、H2O、ZipCache、ArkVale 对比，从而判断 KV 复用是否在保持语言建模质量的同时带来效率收益。**