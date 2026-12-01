# Inkling-2-Mini 新采样 / 思考预算快速验证方案（Quick Probe v1）

> 目标：在重新编译的 `sandbox/inkling-2-mini-deployment` 上，用最小样本量验证
> `temp=0.6 + reasoning_effort=low + reasoning_budget=4096 + max_tokens=8192`
> 是否仍出现**显著重复、思考过长、截断**，并量化与旧配置的差异。

---

## 0. 背景与待验证假设

旧配置（历史 run，均未启用 reasoning budget）：

| Run | 请求 temperature | 严格截断 | Thinking Ratio | 平均 Thinking Tokens |
| :--- | ---: | ---: | ---: | ---: |
| `q-64k-np1-b16` | 0.0 | 13/60 (21.7%) | 0.9626 | 5191.5 |
| `q-64k-np1-b32` | 0.0 | 12/60 (20.0%) | 0.9679 | 6726.9 |

事实：把 Coding 预算从 16k 提到 32k，Coding 仍有 5/20 被 `max_tokens` 截断；
说明“只加客户端预算”不能解决思考不收敛的问题。

新配置的关键变化：

- `temperature=0.6`（旧 run 实际请求为 0.0，属于被明确劝退的贪心解码）。
- `top_p=1.0 / top_k=0 / min_p=0.0`（避免小 top_k 诱发循环）。
- `reasoning_effort=low`（模板映射 0.2）。
- `reasoning_budget=4096` + 预算耗尽提示，强制从 thinking 转入 final。
- `max_tokens=8192`（4096 思考 + 4096 正文余量）。

待验证假设：

1. 4096 思考预算能在 8192 总预算内强制收尾，严格截断降到 0。
2. temp 0.6 + 大 top_p 不产生新的重复/循环。
3. 强制收尾的代价是困难题分数下降；需要量化，不能只看截断率。

---

## 1. 验收标准

| 维度 | 指标 | 通过线 |
| :--- | :--- | :--- |
| 截断 | 严格截断 `truncated_count` | **0 / 13** |
| 截断 | `stop_reason in {max_tokens, model_length}` | **0** |
| 截断 | 空 final answer | **0** |
| 思考长度 | `thinking_tokens` 最大值 | **≤ 预算 + 5% + 64** |
| 思考长度 | Coding/Writing `thinking_ratio` 中位数 | **≤ 0.85**（Reasoning 短答案天然偏高，不设该门槛） |
| 重复 | thinking 的 unique 8-gram 比例 | **≥ 0.75**（旧截断样本低至 0.04，正常代码可低至 0.66） |
| 重复 | final 的 unique 8-gram 比例 | **≥ 0.65**（代码结构天然重复，0.74 仍可能是正确实现） |
| 重复 | 最长重复 token 片段 | **≤ 128 tokens**（旧截断样本为 512 上限） |
| 重复 | 重复行比例 | **≤ 50%**（正常代码题可到 49%，截断样本可到 96%） |
| 重复 | Agent 重复工具调用签名 | **0**（2 个场景） |
| 质量 | Coding pass 数 | 不低于旧基线同题 − 1 |
| 质量 | Reasoning pass 数 | 不低于旧基线同题 − 1 |
| 预算 | 预算耗尽后样本未失败（score ≥ 0.5） | **0 个** |
| 质量 | Writing | 仅确定性评分（未配 Judge），只报告不设硬门槛 |

> 判定原则：**截断/重复是硬门槛，分数是回归护栏**。若截断为 0 但困难题分数明显下降，
> 结论应写成“预算有效但 4096 偏紧”，而不是“验证通过”。

---

## 2. 样本集（13 个，全部来自现有数据集的高信号题）

选择依据：优先覆盖旧 run 中在 16k/32k 仍被截断、或思考量异常的题；Agent 选多轮场景。

| Suite | ID | 选择理由 |
| :--- | :--- | :--- |
| Coding | `coding_09` | b16 16k、b32 32k 均 100% 截断 |
| Coding | `coding_12` | b16 16k、b32 32k 均 100% 截断 |
| Coding | `coding_17` | b16 16k、b32 32k 均 100% 截断 |
| Coding | `coding_18` | b16 16k、b32 32k 均 100% 截断 |
| Reasoning | `rg_caesar_cipher_01` | b16 16k、b32 16k 截断 |
| Reasoning | `rg_caesar_cipher_02` | b16 16k、b32 16k 截断 |
| Reasoning | `rg_countdown_03` | b16/b32 均截断 |
| Reasoning | `rg_propositional_logic_03` | b32 思考 8721 tokens 才停，典型过度思考 |
| Writing | `writing_en_02` | b16 16k 截断 |
| Writing | `writing_en_03` | b16 16k、b32 16k 截断 |
| Writing | `writing_zh_02` | b16 16k 截断 |
| Agent | `agent_01` | 退款流程，多轮工具调用；检查重复调用 |
| Agent | `agent_05` | 另一类多轮状态场景；检查重复编辑/调用 |

合计：Coding 4 + Reasoning 4 + Writing 3 + Agent 2 = **13**。

---

## 3. 测试矩阵

### 3.1 主实验（必跑）

**Arm A（新生产配置）**

- Server：`--jinja --temp 0.6 --top-p 1.0 --top-k 0 --min-p 0.0`
  `--reasoning-effort low --reasoning-budget 4096 --reasoning-budget-message "..."`
- Client：`max_tokens=8192`、`max_connections=1`、`timeout=300s`
- 样本：上述 13 题
- 预计：13 请求，平均 3–5k 输出，约 10–15 分钟（含模型加载与 Docker 测试）

**参照基线（不重跑）**

- `runs/20261201_012115_q-64k-np1-b16`
- `runs/20261201_025120_q-64k-np1-b32`
- 按相同 sample id 抽取，比较截断、thinking tokens、score；注明旧 run 为 temp 0.0、
  无预算、且 max_tokens 更大，因此“新配置更小预算却更少截断”是有利结论。

### 3.2 对照实验（可选，A 结果不明确时再跑）

**Arm B（旧采样 + 无预算，同样 8192 预算）**

- `--temp 0.0`、`--reasoning-effort default`、`--reasoning-budget -1`
- 同样 13 题、同样 max_tokens=8192
- 目的：把“预算收尾”和“采样参数”拆开；预计 B 在 8192 下大量截断。
- 代价：多一次服务器重启 + 约 10–15 分钟。

> 不建议首轮就跑 2×2 全矩阵；先确认 Arm A 是否达标，再决定是否需要归因。

---

## 4. 执行步骤

### Phase 0：预检（约 3 分钟，不产生评测数据）

1. 确认 8080 无残留 `llama-server`。
2. 用生产脚本 / `run_eval.py` 启动新引擎，检查：
   - `/health` 返回 ok；
   - `/props` 的 `chat_template_caps.supports_reasoning_effort=true`，
     且 `reasoning_effort_levels` 包含 `low`；
   - `/tokenize` 可用（`{"content":"hello","add_special":false}`）；
   - server log 的启动命令行包含 `--reasoning-effort low --reasoning-budget 4096 --temp 0.6`。
3. 发一个 `max_tokens=256` 的冒烟请求，确认返回 `finish_reason`、`reasoning_content`、
   timings 正常。
4. 任一项失败即停止，不进入评测（fail-closed）。

### Phase 1：Arm A 主实验（约 10–15 分钟）

1. 用新 profile 跑 13 题。
2. 产出 `runs/<ts>_quick-new/summary.json`、`inspect_logs/*.eval`、`server.log`。
3. 先用现有 `summarize_eval_log` 核对：严格截断、`stop_reason`、thinking tokens、
   token 来源是否为 `exact`。

### Phase 2：重复度分析（本地离线，约 1 分钟）

1. 从 `.eval` 日志读取每个样本的 thinking / final / 多轮 messages。
2. 计算第 5 节的重复指标。
3. 输出 `eval/inkling2/quick_probe_report.md` 与 `quick_probe_metrics.json`。
4. 人工抽查重复度最高的 3 个样本，确认不是指标误报（代码里重复括号/样板行常见）。

### Phase 3：可选 Arm B + 归因（约 10–15 分钟）

1. 用旧采样/无预算重启，跑同一 13 题。
2. 生成 A vs B 对照表。
3. 若 A 仍出现截断，按以下顺序定位：
   - 服务端预算是否真正生效（日志/请求回显）；
   - 是否 `max_tokens` 被客户端提前截断；
   - 是否 4096 对某类题过低（看 thinking 是否贴着 4096 结束）；
   - 是否重复发生在 final 而非 thinking。

---

## 5. 指标定义与实现

### 5.1 复用现有能力

- `eval_pack.thinking.parse_thinking_output`：拆分 `<think>` / `reasoning_content`，
  检测未闭合 thinking。
- `eval_pack.token_metrics.TokenCounter`：调用 llama-server `/tokenize` 精确计数。
- `eval_pack.runner.summarize_eval_log`：严格截断、stop_reason、token efficiency。
- 编码题仍走 Docker 沙盒评分；Agent 仍走现有 DB 断言；Writing 无 Judge 时走确定性评分。

### 5.2 新增重复度指标（脚本层，不改核心评分）

对 thinking 与 final 分别计算：

| 字段 | 定义 |
| :--- | :--- |
| `unique_8gram_ratio` | `len(set(8-grams)) / len(8-grams)` |
| `unique_16gram_ratio` | 同上，n=16 |
| `longest_repeat_tokens` | 最长重复 token 片段长度（滚动哈希 + 二分，上限 512） |
| `duplicate_line_ratio` | 重复非空行数 / 非空行数 |
| `tail_unique_8gram_ratio` | 最后 256 tokens 的 unique 8-gram 比例 |
| `budget_hit` | thinking 是否在 4096 附近结束，或包含预算提示语 |
| `empty_final` | final 去空白后为空 |

Agent 多轮额外计算：

| 字段 | 定义 |
| :--- | :--- |
| `duplicate_tool_call_rate` | 重复 `(tool_name, canonical_args)` / 总工具调用 |
| `consecutive_assistant_similarity` | 相邻 assistant 消息的 8-gram Jaccard 最大值 |
| `repeated_edit_count` | 对同一文件/同一目标的重复修改次数（按工具参数识别） |

> 实现为 `eval/inkling2/analyze_repetition.py`，只读 `.eval`/`summary.json`，
> 不修改 `src/eval_pack`；离线单测覆盖 n-gram、重复行、长重复片段、空文本。

---

## 6. 需要新增/修改的文件

| 文件 | 类型 | 说明 |
| :--- | :--- | :--- |
| `eval/inkling2/QUICK_PROBE_PLAN.md` | 新增 | 本方案 |
| `eval/inkling2/run_eval.py` | 修改 | server 启动参数改为 env 驱动，默认 `0.6 / low / 4096 / msg`；保留旧值可覆写 |
| `configs/inkling2_quick_probe.yaml` | 新增 | `temperature: 0.6`、全局/suite `max_tokens: 8192`、timeout 300、limit 按样本集 |
| `datasets/quick_probe_coding.jsonl` | 新增（或复用现有 + limit） | 4 道高信号 Coding 题 |
| `datasets/quick_probe_agent.jsonl` | 新增 | 2 个多轮 Agent 场景 |
| `datasets/quick_probe_writing_en.jsonl` / `_zh.jsonl` | 新增 | 3 道 Writing 题 |
| `eval/inkling2/analyze_repetition.py` | 新增 | 重复度分析 + Markdown/JSON 报告 |
| `tests/test_repetition_metrics.py` | 新增 | 离线单测，不依赖模型/网络 |

说明：Reasoning 题由 `tasks/reasoning` 按 seed/参数生成，profile 用
`per_task_limit: 1` + 4 个任务覆盖；若必须固定到 `_01/_02/_03` 具体 ID，
再给 reasoning profile 增加显式 ID 选择，不在首轮引入。

---

## 7. 风险与应对

| 风险 | 影响 | 应对 |
| :--- | :--- | :--- |
| 4096 预算对 Coding 偏紧 | pass 下降，甚至 final 质量变差 | 记录分数；若 Coding pass 下降 > 1，建议 suite 级预算 6144/8192 或请求级 `reasoning_budget_tokens` |
| 服务端默认参数未生效 | 测的是旧行为 | Phase 0 检查 `/props`、启动日志、首个请求的 reasoning 长度 |
| 重复指标误报 | 代码/列表天然重复 | 用旧 b16/b32 同题校准阈值；人工复核 Top 3 |
| 旧基线不同权重/采样 | 对比不公平 | 只作参照；必要时跑 Arm B 同权重同预算对照 |
| Writing 无 Judge | 质量结论不完整 | 明确标注“确定性评分”；不据此判断文采 |
| Docker 沙盒失败 | Coding 误判 | 先跑 `eval-pack doctor --build-sandbox`；失败即停，不用 host 回退 |
| Agent 多轮 token 口径 | thinking 只代表最后一轮 | 报告中注明；重复指标看全量 messages |

---

## 8. 预计耗时与产物

- Phase 0：约 3 分钟（含模型加载约 10 秒）。
- Phase 1（Arm A）：约 10–15 分钟。
- Phase 2：约 1 分钟。
- Phase 3（可选 Arm B）：约 10–15 分钟。
- **总计：约 15–20 分钟（仅 A）；约 30–35 分钟（A+B）。**

产物：

1. `runs/<ts>_quick-new/summary.json` 与 `.eval` 日志。
2. `eval/inkling2/quick_probe_report.md`：13 题逐题表 + 汇总 + 结论。
3. `eval/inkling2/quick_probe_metrics.json`：机器可读指标。
4. 最终一句话结论：**是否仍存在显著重复 / 过度思考 / 截断；4096 预算是否够用。**

---

## 9. 执行前需要确认

1. **部署选择**：
   - 推荐 `NativeFP4-Q8 + 64k_np1`（与历史 b16/b32 同权重，可直接对比）；
   - 或严格按生产脚本 `inkling2-dual-q8-64k.sh`（更贴近量产，但基线不可直接比）。
2. **是否跑 Arm B 对照**：只跑 A 更快；跑 A+B 才能把“预算”和“采样”拆开。
3. **是否允许新增 4 个 quick-probe 子数据集文件**；若不想加文件，可退化为
   “现有数据集前 N 题”，但会失去针对高截断样本的覆盖。
