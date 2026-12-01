# Inkling-2-Mini × EvalSpark 评测调整方案 V2.1

> 背景：2026-11-30 的 8k 预算评测出现大量截断。64k/np1 全量 76 题截断率 19.7%
>（Coding 7/20、Writing 4/12）；128k 的 Coding 截断 10/20。截断样本最终正文为空，
> 直接得 0 分，既低估质量，也无法区分“不会做”和“想太久没写完”。
>
> 本方案目标：
> 1. 扩大生成长度，把截断率压到可接受范围（目标 < 2%，Coding 0 截断）。
> 2. 新增 token 效率 / thinking 效率指标，量化“思考开销”和“每正确题成本”。
> 3. 保持 64k/128k/256k × np=1/2/4 的部署矩阵与硬件遥测口径不变。
>
> **V2.1（2026-12-01）**：固化评审待确认点，包括截断判定、token 计数优先级、
> 预算校准方式、零正确题处理、Agent 多轮拆分、benchmark 可比性等，详见第 7 节。
> 已用现有 `.eval` 日志离线核对：8k 基线的严格截断与旧口径一致（15/76）；
> 128k Coding 旧口径 10/20、严格口径 11/20，证明“thinking 已闭合但正文被截断”
> 确实存在，需要新增 `stop_reason` 信号。

---

## 1. 生成长度调整

### 1.1 从全局预算改为分 suite 预算

当前 `ProfileConfig.max_tokens` 对所有 suite 生效。Coding 需要最长思考，Writing 次之，
Agent 最短，统一 8k 会同时造成 Coding 严重截断和 Agent 浪费。改为：

```yaml
profile: inkling2_eval_v2
description: Inkling-2-Mini quality evaluation with per-suite completion budgets
max_connections: 1
temperature: 0.0
seed: 42
max_tokens: 16384          # 全局兜底；suite 未显式配置时使用
timeout_seconds: 900       # 单次 generate 请求超时，给 32k 预算留足时间
regression_threshold: -0.03
suites:
  coding:    { enabled: true, max_tokens: 32768 }   # 其余字段沿用 inkling2_eval
  reasoning: { enabled: true, max_tokens: 16384 }
  agent:     { enabled: true, max_tokens: 12288 }
  writing:   { enabled: true, max_tokens: 16384 }
```

> 上述 YAML 是**预算相关字段的缩略示例**。`max_tokens` 是 V2 新增的 suite 级字段，
> 需要先按 3.1 扩展 `CodingSuiteConfig` / `ReasoningSuiteConfig` /
> `AgentSuiteConfig` / `WritingSuiteConfig`，否则 Pydantic 校验会拒绝该 profile。
> 各 suite 的 `limit`、数据集路径、`tasks` 等继续沿用 `configs/inkling2_eval.yaml`。

建议初始值：

| Suite | 预算 | 理由 |
| :--- | ---: | :--- |
| Coding | 32768 | 8k 下 7–10/20 截断，代码题思考最长；32k 可覆盖绝大多数 |
| Reasoning | 16384 | 8k 下 4–6/28 截断；16k 预计可清零 |
| Writing | 16384 | 8k 下 3 英 + 1 中截断；16k 可让 judge 覆盖接近 100% |
| Agent | 12288 | 多轮工具调用，单轮输出较短；8k 下 0/16 截断 |

全局 `max_tokens` 只作为**兜底**，不是 suite 预算的上限。某 suite 配置的预算可以高于全局值；
`set_model_info` 注册的 `output_tokens` 取“全局值与所有选中 suite 预算的最大值”。

### 1.2 超时与上下文约束

- `timeout_seconds=900`。按最慢 60 t/s 估算，32k 约 546 s；900 s 留出排队与 judge 余量。
  该值是 Inspect `GenerateConfig.timeout` 的**单请求**超时，不是整个 suite 的墙钟上限。
- `--context-length` 仍按部署上下文注册（64k/128k/256k）。Coding 32k + 提示词仍小于 64k。
- 若某题仍截断，优先把该 suite 预算升到 40960；不默认使用 `--reasoning-budget` 硬砍思考，
  以免改变模型行为。只有在 32k 仍大量截断时，才启用服务端 `--reasoning-budget 24576`
  并保留 8k 输出余量，作为兜底方案。
- 上下文溢出与预算截断分开记录：`stop_reason=model_length` 表示“提示词 + 预算”超过部署上下文，
  属于配置问题，应调大上下文或降低预算，不能与“模型思考太长”混为一谈。

### 1.3 预算校准（避免一上来就全量 32k）

先在 64k/np1 单卡上做预算阶梯，只跑最容易截断的 Coding + Writing + Reasoning：

| 档位 | Coding | Reasoning | Writing | Agent | 目的 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| B8 | 8192 | 8192 | 8192 | 8192 | 已有基线（`q-64k-np1`） |
| B16 | 16384 | 16384 | 16384 | 12288 | 观察截断是否清零 |
| B24 | 24576 | 16384 | 16384 | 12288 | Coding 中间档 |
| B32 | 32768 | 16384 | 16384 | 12288 | 目标档 |

判定：选择“严格截断率 < 2%、Coding 0 截断，且 `tokens_per_correct` 最低”的最小预算。
若 B16 已满足截断与 Coding 要求，则不再为 B24/B32 消耗机时，直接采用 B16；
报告中只比较 B16 与 B8 基线的 `tokens_per_correct`，并把 B24/B32 配置保留为复现入口。

**校准运行方式（V2.1 决策）**：不引入 `ProfileConfig.budget_sweep`。每个档位使用一个独立
profile（`inkling2_budget_b16.yaml` / `_b24` / `_b32`），最终配置为
`inkling2_eval_v2.yaml`。一次 run 只产生一个 `summary.json`，保持现有 `run_all.sh`
的 `run_if_missing` 跳过逻辑与 manifest 语义；避免单次 run 混入多档预算导致
`token_efficiency` 口径不清。

---

## 2. Token 效率 / Thinking 效率指标

### 2.1 数据来源与优先级

每个样本已有：

- `thinking_chars` / `final_chars`（`thinking.py` 解析）
- `truncated_thinking`（thinking 未闭合或 reasoning-only 无 final）
- `score` / `passed`
- `sample.model_usage.output_tokens`（该样本全部生成 token，含多轮）
- `sample.output.stop_reason`（最后一轮生成停止原因，V2.1 新增采集）
- `sample.model_usage.reasoning_tokens`（provider 返回时可用）

token 拆分优先级（**从高到低**）：

1. **provider**：`sample.model_usage.reasoning_tokens` 非空时，
   `thinking_tokens = reasoning_tokens`，
   `final_tokens = max(0, output_tokens - reasoning_tokens)`，
   `token_count_source = provider`，`token_split_scope = all_turns`（单轮 suite 为 `single_turn`）。
2. **exact**：本地 target 通过 `EVAL_TOKENIZER_URL` 调用 llama-server `POST /tokenize`，
   分别统计 thinking / final，`token_count_source = exact`。
3. **estimated**：无上述数据时，按 `thinking_chars : final_chars` 比例拆分
   `sample.model_usage.output_tokens`，`token_count_source = estimated`。

补充约束：

- `completion_tokens` 始终取 `sample.model_usage` 的 `output_tokens` 总和（多模型时求和），
  它是“总生成 token”的权威口径；没有 `model_usage` 时回退到
  `sample.output.usage.output_tokens`，并记录 `usage_source = output_only`，不得静默记为 0。
- 精确计数使用 `POST /tokenize`，请求体 `{"content": text, "add_special": false}`
  （服务端不支持 `add_special` 时忽略该字段），取响应 `tokens` 的长度；
  空文本直接返回 0，不发起请求。
- `/tokenize` 调用带 30 s 超时与 SHA256 文本缓存；失败时返回 `None`，由
  `summarize_eval_log` 回退到比例估计，并在 summary 中记录
  `tokenizer_failures` 计数。
- 本地 target 的一次 run 内共享同一个 `TokenCounter` 实例，缓存跨 suite 复用；
  benchmark 角色不配置本地 tokenizer，直接走 `estimated` / `provider`。
- 保持 `inspect_eval` 默认 `log_samples=True`，不得裁剪 samples 的 `model_usage`，
  否则 per-sample token 统计不可用。

### 2.2 单样本指标

| 字段 | 定义 |
| :--- | :--- |
| `thinking_tokens` | thinking 文本 token 数（provider / exact / estimated） |
| `final_tokens` | final 文本 token 数（provider / exact / estimated） |
| `completion_tokens` | 该样本总生成 token（来自 Inspect `model_usage`） |
| `thinking_ratio` | `thinking_tokens / max(1, thinking_tokens + final_tokens)` |
| `thinking_to_final` | `thinking_tokens / max(1, final_tokens)` |
| `thinking_share_of_output` | `thinking_tokens / max(1, completion_tokens)`，用于看占总输出比例 |
| `truncated_thinking` | 既有口径：thinking 未闭合 / reasoning-only 且无 final |
| `stop_reason` | `sample.output.stop_reason`，取值含 `stop` / `max_tokens` / `model_length` 等 |
| `truncated` | `truncated_thinking` 或 `stop_reason in {"max_tokens", "model_length"}` |
| `truncated_reason` | `unclosed_thinking` / `max_tokens` / `model_length` / `multiple` / `null` |
| `wasted_tokens` | 若 `truncated`，则 `completion_tokens` 全部视为浪费；否则 0 |
| `token_count_source` | `exact` / `estimated` / `provider` |
| `token_split_scope` | `single_turn` / `all_turns` / `last_turn` / `last_turn_estimated` |
| `usage_source` | `model_usage` / `output_only` |

> **V2.1 截断口径**：报告与验收使用严格口径 `truncated`。同时保留
> `truncated_thinking` 字段与旧基线对比，避免 8k 基线的 19.7% 与新口径不可比。
> `model_length` 单列，便于区分“上下文不够”和“预算不够”。
>
> 现有日志离线复算结果（2026-12-01）：
>
> | Run | Suite | 旧 `truncated_thinking` | 严格 `truncated` | 差异原因 |
> | :--- | :--- | ---: | ---: | :--- |
> | `q-64k-np1` (8k) | Coding | 7/20 | 7/20 | 无差异 |
> | `q-64k-np1` (8k) | Reasoning | 4/28 | 4/28 | 无差异 |
> | `q-64k-np1` (8k) | Writing | 4/12 | 4/12 | 无差异 |
> | `q-128k-np1` | Coding | 10/20 | **11/20** | 1 题 thinking 已闭合，但 final 代码被 `max_tokens` 截断 |
> | `q-128k-np1` | Reasoning | 6/28 | 6/28 | 无差异 |
>
> 因此 8k 基线可直接按严格口径对比；128k 部分结果需要按严格口径重新汇总，
> 不能沿用旧的 10/20。旧日志已保留 `sample.model_usage` 与 `sample.output.stop_reason`，
> 可用 3.7 的离线复算工具重新生成 summary，无需重跑。

### 2.3 suite / 全局聚合

| 指标 | 定义 | 方向 |
| :--- | :--- | :--- |
| `total_output_tokens` | 所有样本 `completion_tokens` 之和 | 参考 |
| `total_thinking_tokens` | 所有样本 thinking token 之和 | 越低越好 |
| `total_final_tokens` | 所有样本 final token 之和 | 参考 |
| `thinking_ratio` | `total_thinking_tokens / max(1, total_thinking_tokens + total_final_tokens)` | 越低越好 |
| `thinking_share_of_output` | `total_thinking_tokens / max(1, total_output_tokens)` | 越低越好 |
| `avg_thinking_tokens` | 平均每题思考 token | 越低越好 |
| `truncated_count` | 严格口径 `truncated` 的样本数 | 越低越好 |
| `truncated_wasted_tokens` | 截断样本消耗的 token | 越低越好 |
| `wasted_token_ratio` | `truncated_wasted_tokens / max(1, total_output_tokens)` | 越低越好 |
| `tokens_per_correct` | `total_output_tokens / correct_count`，`correct_count=0` 时为 `null` | 越低越好 |
| `thinking_tokens_per_correct` | `total_thinking_tokens / correct_count`，0 正确时为 `null` | 越低越好 |
| `final_tokens_per_correct` | `total_final_tokens / correct_count`，0 正确时为 `null` | 越低越好 |
| `correct_per_1k_tokens` | `correct_count / (total_output_tokens / 1000)`；无 token 时为 `null` | 越高越好 |
| `token_count_source` | 该 suite 内 `exact` / `estimated` / `provider` 的样本数分布 | 参考 |
| `token_split_scope` | 该 suite 内拆分口径分布 | 参考 |

其中 `correct_count` 使用各 suite 现有 pass 判定：Coding/Reasoning/Agent 为
`score >= 0.999`，Writing 为 `score >= 0.7`。

聚合规则（V2.1 固化）：

- `total_*` 与 `correct_count` 一律**先按样本求和，再算比值**，不能对 per-suite 比率取平均。
- overall `token_efficiency` 由四个 suite 的样本直接汇总，`correct_count` 为四个 suite 之和。
- `thinking_ratio` 的分子分母都使用 thinking/final 拆分值，而不是 `total_output_tokens`；
  若用 `total_output_tokens` 作分母，Agent 的多轮总量会稀释 thinking 占比。
  “思考占全部生成的比例”由 `thinking_share_of_output` 单独表达。
- 除零保护：`correct_count=0` 时三个 `*_per_correct` 指标返回 `null`，报告中显示为 `—`，
  不写成 0，避免被误读为“效率为 0”。`correct_per_1k_tokens` 在无 token 时返回 `null`，
  有 token 但 0 正确时返回 `0.0`。

### 2.4 为什么同时看“总量”和“思考量”

- 只扩大预算会让 `total_output_tokens` 上升；如果正确率不涨，`tokens_per_correct` 会变差。
- `thinking_ratio` 高但 `correct_per_1k_tokens` 也高，说明“多想”是有效的。
- `thinking_ratio` 高且 `wasted_token_ratio` 高，说明预算仍不足或在无效循环。
- 对比 benchmark 时，重点看“同预算、同分下谁更省 token”，而不是单纯比绝对分。

### 2.5 Agent 多轮拆分口径

Agent 是唯一的多轮 suite，`sample.model_usage` 覆盖全部轮次，但 scorer 的
`state.output` 只代表最后一轮。V2.1 规则：

- `completion_tokens` 始终用全部轮次的总量，Agent 的 `tokens_per_correct` 因此是真实成本。
- provider 返回 `reasoning_tokens` 时，视为全部轮次汇总，`token_split_scope=all_turns`。
- 本地 exact 计数只能覆盖最后一轮，`token_split_scope=last_turn`，metadata 明确标记。
- 回退估计按最后一轮 `thinking_chars : final_chars` 拆分总量，
  `token_split_scope=last_turn_estimated`。
- Agent 的 `thinking_ratio` 仅代表最后一轮的思考占比，报告需加脚注；
  overall `thinking_ratio` 包含 Agent，但会同时给出各 suite 明细，避免误读。
- `truncated` 对 Agent 取最后一轮 `stop_reason` 与 `truncated_thinking` 的并集；
  若中间轮被截断但最后一轮正常，现有 Inspect 样本级字段无法完整还原，
  报告中注明这是“样本级近似”。

---

## 3. 代码改动清单

### 3.1 `src/eval_pack/config.py`

- 为 `CodingSuiteConfig`、`ReasoningSuiteConfig`、`AgentSuiteConfig`、`WritingSuiteConfig`
  增加可选 `max_tokens: int | None = Field(default=None, ge=128, le=65536)`。
- `ProfileConfig.timeout_seconds` 上限保持 1800，默认值不变。
- `EnvSettings` 新增 `eval_tokenizer_url: str = ""`（对应 `EVAL_TOKENIZER_URL`），
  并复用 `_strip_trailing_slash` 校验器（该 URL 是完整 `/tokenize` 端点，去掉尾部斜杠即可）。
  同步在 `.env.example` 增加注释示例（`EVAL_TOKENIZER_URL=`），本地运行时填写
  `http://127.0.0.1:8080/tokenize`；不要把内网地址提交到仓库。
- **不新增** `budget_sweep` 配置。预算校准改用独立 profile（见 1.3、Phase 2），
  一次 run 对应一个 `summary.json`。
- `manifest` 中记录 `eval_tokenizer_url_configured: bool`，不持久化完整 URL（避免泄露内网地址）；
  `summary` 中记录 `budget_profile`（profile 名）与各 suite 的 effective `max_tokens`。

### 3.2 `src/eval_pack/runner.py`

- 把单一 `gen_config` 改为按 suite 构造：
  `suite_gen_config = gen_config.model_copy(update={"max_tokens": suite_cfg.max_tokens or profile.max_tokens})`，
  不修改基础 `gen_config`。
- `set_model_info(..., output_tokens=max(profile.max_tokens, max_suite_budget))`。
- `manifest` / `summary` 记录每个 suite 的 `max_tokens` 与 `timeout_seconds`；
  `summary` 增加 `budget_profile` 与 `token_efficiency`（per-suite + overall）。
- `summarize_eval_log` 增加：
  - 从 `sample.model_usage` 汇总 `completion_tokens`（多模型求和）；
    缺失时回退 `sample.output.usage.output_tokens` 并记 `usage_source=output_only`。
  - 从 `sample.output.stop_reason` 取 `stop_reason`，按 2.2 计算 `truncated` / `truncated_reason`。
  - 从 `Score.metadata` 取 `thinking_tokens` / `final_tokens` / `token_count_source` /
    `token_split_scope`；缺失时按 2.1 的 estimated 规则补齐。
  - 计算 2.3 的全部聚合指标，并统计 `token_count_source` 与 `token_split_scope` 分布。
  - 严格口径 `truncated` 与旧口径 `truncated_thinking` 同时输出；
    `truncated_thinking_count/rate` 保留，新增 `truncated_count/rate`。
- 新增 overall `token_efficiency`：跨 suite 先求和再算比值，零正确题返回 `null`。
- `inspect_eval` 保持默认 `log_samples=True`，不得启用裁剪 samples 的选项。

### 3.3 新增 `src/eval_pack/token_metrics.py`

- `TokenCounter`：
  - 构造参数 `url: str | None`（完整 `/tokenize` 端点）；
  - `async count(text: str) -> int | None`：空文本返回 0；调用 `/tokenize`，
    请求 `{"content": text, "add_special": false}`，30 s 超时，SHA256 缓存；
    失败返回 `None` 并累加 `failure_count`。
  - 计数结果只按文本哈希缓存，不按 suite 区分；一个 run 内共享实例。
- `estimate_split(thinking_chars, final_chars, total_tokens)`：按字符比例拆分，
  两者都为 0 时返回 `(0, 0)`；`total_tokens < 0` 时按 0 处理。
- `resolve_token_split(...)`：实现 2.1 的 provider > exact > estimated 优先级。
- `compute_token_efficiency(samples, suite_name)`：纯函数，便于单测；
  `wasted_token_ratio`、`tokens_per_correct`、`correct_per_1k_tokens` 等公式集中在此模块。
- 常量：`TRUNCATING_STOP_REASONS = {"max_tokens", "model_length"}`；
  `TOKEN_SOURCES = {"exact", "estimated", "provider"}`。
- 所有除零路径返回 `None`（而不是 `0.0`），由报告层统一渲染为 `—`。

### 3.4 四个 scorer

- `coding.py` / `reasoning.py` / `writing.py` / `agent.py`：
  - 在已有 `parsed` 之后调用 `await token_counter.count(parsed.thinking_text/final_text)`；
  - 把 `thinking_tokens` / `final_tokens` / `token_count_source` / `token_split_scope`
    写入 `Score.metadata`；
  - `token_counter` 为 `None` 或计数失败时不写 token 字段，由 runner 回退估计；
  - 保留现有 `thinking_chars` / `final_chars` / `truncated_thinking`，不改变旧字段语义。
- token 注入链路（V2.1 固化）：
  `EnvSettings.eval_tokenizer_url → build_tasks_for_profile(tokenizer_url=...) → 各 scorer 构造参数 → TokenCounter`。
  不能只在 `summarize_eval_log` 中做事后统计；scorer 是唯一能拿到 thinking/final 原文的位置。
- benchmark 角色由 CLI 传入 `tokenizer_url=None`，直接走 provider / estimated，
  避免云端 run 误连本地 8080。
- Agent 多轮场景：单轮 thinking/final 只代表最后一轮，
  `token_split_scope=last_turn`（exact）或 `last_turn_estimated`（估计）；
  聚合时以 `model_usage` 总量为准。Coding/Reasoning/Writing 为 `single_turn`。
- Writing：先计数再决定是否调用 judge，保证即使 judge 降级也能留下 token 数据。

### 3.5 `src/eval_pack/report.py` 与 `eval/inkling2/collect.py`

- 单次报告新增 “Token & Thinking Efficiency” 表：
  `Suite | Output Tokens | Thinking Tokens | Thinking Ratio | Thinking Share | Tokens/Correct | Correct/1k | Truncated | Wasted% | Source`。
- 单次报告的质量表增加 `Truncated (strict)` 与 `Truncated Thinking (legacy)` 两列，
  或在一行内同时展示，避免新旧口径混用。
- Benchmark diff 新增：
  `tokens_per_correct` 差值、`thinking_ratio` 差值、`correct_per_1k_tokens` 差值；
  仅当两侧 `budget_profile` 一致时才输出这些差值，否则显示
  `budget_mismatch` 提示并省略效率差值。
- `collect.py` 的质量表增加 `Avg Thinking Tokens`、`Tokens/Correct`、`Thinking Ratio` 三列；
  增加一列 `Budget`（如 `C32/R16/A12/W16`）便于识别预算档位。
- `null` 统一渲染为 `—`；不要用 0 替代缺失值。

### 3.6 测试

- `tests/test_token_metrics.py`：
  - provider `reasoning_tokens` 优先于 exact / estimated；
  - 精确 token 计数可用时优先；
  - tokenizer 不可用或超时时回退估计，并记录 failure；
  - 空文本返回 0 且不发请求；
  - SHA256 缓存命中不重复请求；
  - 截断样本（`stop_reason=max_tokens` 或 `model_length`）全部输出计为 wasted；
  - `truncated_thinking` 与严格 `truncated` 的并集逻辑；
  - 0 正确题时三个 `*_per_correct` 返回 `None`，`correct_per_1k_tokens` 返回 0.0 或 None；
  - 多 suite 聚合先求和再算比值，避免平均比率；
  - Agent `last_turn` / `last_turn_estimated` 标记。
- 更新 runner 测试：分 suite `max_tokens` 正确传入；
  `set_model_info` 使用最大 suite 预算；manifest 记录 effective budget。
- 更新 config 测试：suite `max_tokens` 边界（128 / 65536）与非法值拒绝；
  `EVAL_TOKENIZER_URL` 读取与去尾斜杠。
- 更新 report/collect 测试：效率表渲染、`null` 显示 `—`、预算不一致时不输出效率差值。
- 增加严格截断的单测：构造 `truncated_thinking=False` 但 `stop_reason=max_tokens` 的样本，
  断言 `truncated=True`、`truncated_reason=max_tokens`、`wasted_tokens=completion_tokens`。
- 保持现有 44 个测试全绿。

### 3.7 基线离线复算（新增）

为不重跑 8k/128k 基线就能得到严格截断与估计 token 效率，新增
`eval/inkling2/resummarize.py`：

- 输入 `--runs 'runs/*q-*'` 或单个 run 目录，读取 `inspect_logs/*.eval`；
- 用 `inspect_ai.log.read_eval_log` 载入日志，按 `log.eval.task` / 文件名映射到 suite；
- 复用 `summarize_eval_log(suite, log, elapsed_seconds)`，写入
  `summary.resummarized.json`，**不覆盖**原始 `summary.json`；
- 旧日志没有 scorer 的精确 token metadata，`token_count_source=estimated`；
  `completion_tokens` 仍取 `sample.model_usage`，`stop_reason` 仍可得到严格截断；
- 可选 `--tokenizer-url`：若本地 llama-server 在线，可对旧样本重新做 exact 计数，
  默认不开启，避免复算依赖 GPU 服务；
- 输出附带 `resummarized_from`（原始 run id / 日志路径）与
  `baseline_note`，报告中注明基线数字来源。

该工具同时用于 128k 部分结果的严格口径复核：现有日志显示 Coding 严格截断为 11/20，
旧口径为 10/20，不能沿用旧 summary。

---

## 4. 实验计划

### Phase 0：基线归档（已完成，V2.1 增加离线复算）

- 8k 基线：`q-64k-np1`（完整）、`q-128k-np1`（Coding/Reasoning 部分）。
- 记录截断率、分数、`timings.jsonl`、硬件 CSV。
- 已确认旧 `.eval` 日志保留 `sample.model_usage` 与 `sample.output.stop_reason`；
  用 3.7 的 `resummarize.py` 可离线得到严格截断与估计 token 效率，无需重跑。
- 离线核对结果：8k 严格口径 = 旧口径 = 15/76（Coding 7、Reasoning 4、Writing 4）；
  128k Coding 严格 11/20、旧口径 10/20，Reasoning 6/28。
- 基线 summary 保留旧口径；报告主表使用 `summary.resummarized.json` 的严格口径，
  并同时展示旧口径供追溯。

### Phase 1：实现与单元验证

- 完成第 3 节代码与测试。
- 用 3.7 的 `resummarize.py` 复算 `q-64k-np1` 与 `q-128k-np1`，确认严格截断数字与
  2.2 的核对表一致，并生成基线 `token_efficiency`（`estimated`）。
- 用 `--only coding,writing` 跑 64k/np1 的 16k 快速验证：
  - 确认 judge 覆盖 6/6 或接近；
  - 确认 `summary.json` 每个 suite 与 overall 都出现 `token_efficiency`；
  - 确认 `token_count_source` 为 `exact`（本地 tokenizer 可用时）且缓存生效；
  - 确认报告中 “Token & Thinking Efficiency” 表格渲染正常，`null` 显示为 `—`。

### Phase 2：64k 预算校准

- 使用 `inkling2_budget_b16.yaml`、`_b24`、`_b32` 依次跑
  Coding + Reasoning + Writing；Agent 固定 12k（已有 8k 基线 0 截断）。
- 每个 run 之间冷却 60 s，避免 7900XT 显存温度叠加。
- 产出“预算 vs 严格截断率 vs `tokens_per_correct`”曲线。
- 判定：优先满足“严格截断率 < 2%、Coding 0 截断”，再在这些档位中选
  `tokens_per_correct` 最低的最小预算。预计 Coding 24–32k，其余 16k。
- 若 B16 已满足要求，跳过 B24/B32 的运行，仅保留配置供复现。

### Phase 3：全量重跑

- 64k/np1 单卡、128k/np1 双卡、256k/np1 双卡，使用最终预算；全量 76 题。
- 云端 benchmark 使用**与 target 相同的 `budget_profile`** 全量；
  若成本或限流不可接受，再单独跑 16k 版本，并标记 `budget_profile=16k`，
  不与主结果混在同一效率对比表中。
- 速度/硬件矩阵保持短 profile（17 题），避免长预算影响矩阵时长。
- 256k np2/np4 OOM 复现不变。

### Phase 4：报告

- 质量对比（目标 vs benchmark，含 judge 覆盖、严格截断率、旧口径截断率）。
- Token / thinking 效率对比：
  - 同预算、同分下 `tokens_per_correct` 谁更低；
  - `thinking_ratio` / `thinking_share_of_output` 与正确率的关系；
  - 截断浪费 token 占比；
  - 各 suite 的 `token_count_source` 分布，明确哪些数字是精确值、哪些是估计值。
- 速度（pp/tg/accept）与硬件（温度/功率/利用率/显存）矩阵。
- 结论：最终推荐预算、最优部署配置、仍需注意的热/显存红线。

---

## 5. 时间与风险评估

| 项 | 预估 |
| :--- | :--- |
| 代码实现 + 单测 | 1–2 h |
| 64k 预算校准（B16/B24/B32） | 1.5–2.5 h |
| 64k/128k/256k 全量（最终预算） | 3–4 h |
| Benchmark 全量 | 1–1.5 h |
| 速度/硬件矩阵 | 0.5–1 h |
| 报告整理 | 0.5 h |

风险：

1. **32k 仍截断**：Coding 个别题可能思考更长。兜底升到 40960，或启用
   `--reasoning-budget 24576` + 8k 输出余量。
2. **严格口径与旧口径的差异**：8k 基线两者一致（15/76），可直接对比；
   128k Coding 严格 11/20、旧口径 10/20，差异来自“thinking 已闭合但正文被截断”。
   报告中必须同时给出新旧口径，且 128k 这类部分结果必须用 3.7 离线复算，
   不能沿用旧 summary。
3. **热与功耗**：8k 时 7900XT 显存温度已到 90 °C；32k 长生成会持续更久。
   每个 run 之间冷却 60 s；显存温度 ≥ 95 °C 时暂停 120 s 再继续；
   报告中单独标注显存温度，不只报结温。
4. **云端成本/限流**：benchmark 32k × 76 题 token 量较大。主对比坚持同预算；
   若成本敏感，benchmark 固定 16k，但 `budget_profile` 必须不同，
   报告中不得把两档 `tokens_per_correct` 放进同一张对比表。
5. **Agent 多轮拆分**：最后一轮 thinking/final 不能代表全程；聚合以总 output tokens 为准，
   thinking split 标记为 `last_turn` / `last_turn_estimated`，报告中加脚注。
6. **tokenizer 可用性**：本地 `/tokenize` 未启动、超时或返回异常时，
   自动降级为 `estimated`。报告中必须显示 `token_count_source` 分布，
   不能让读者误以为所有 token 数都是精确值。
7. **sample.model_usage 丢失**：若 Inspect 日志裁剪 samples，per-sample token 统计失效。
   保持默认 `log_samples=True`；缺失时回退 `output_only` 并告警。
8. **精确计数与总量不完全相等**：`/tokenize` 的 thinking+final 可能不含特殊 token，
   与 `model_usage.output_tokens` 有少量差异。`thinking_ratio` 用 thinking+final 作分母，
   `tokens_per_correct` 用总量作分子，二者口径已在 2.2/2.3 固定。

---

## 6. 验收标准

- 全量 76 题**严格口径**截断率 **< 2%**，Coding **0 截断**
  （`truncated = truncated_thinking or stop_reason in {max_tokens, model_length}`）。
- 8k / 128k 基线用 `resummarize.py` 离线复算；8k 严格截断 15/76、
  128k Coding 11/20 与核对表一致，报告中不出现新旧口径混用。
- Writing judge 覆盖 **≥ 11/12**。
- `summary.json` 每个 suite 与 overall 均含 `token_efficiency`，
  且包含 `token_count_source` 与 `token_split_scope` 分布。
- 报告含 “Token & Thinking Efficiency” 表，并能与 benchmark 在同 `budget_profile`
  下对比 `tokens_per_correct`；预算不一致时明确标注 `budget_mismatch`。
- 报告中同时展示严格 `truncated` 与旧 `truncated_thinking`，baseline 对比不混用口径。
- 现有 44 个测试 + 新增测试全部通过。
- 最终报告明确给出：推荐 `max_tokens` 配置、质量对比、效率对比、速度/硬件矩阵。

---

## 7. V2.1 决策记录（对应评审待确认点）

| # | 待确认点 | 最终决策 | 理由 / 落点 |
| :-: | :--- | :--- | :--- |
| D1 | 截断如何定义 | `truncated = truncated_thinking or stop_reason in {max_tokens, model_length}`；新增 `truncated_reason`；保留旧字段 | 现有 `truncated_thinking` 漏掉“thinking 已闭合但 final 被截断”；128k Coding 实测旧口径 10/20、严格 11/20；8k 基线两者一致（15/76）（2.2、3.2、6） |
| D2 | `model_length` 是否算截断 | 计入严格 `truncated`，但单列原因 | 上下文溢出与预算不足是不同问题，报告需能区分（1.2、2.2） |
| D3 | token 计数优先级 | provider > exact > estimated；`completion_tokens` 始终取 `model_usage` | provider `reasoning_tokens` 是最直接的思考量；本地 tokenizer 只覆盖原文；总量必须用 Inspect 口径（2.1） |
| D4 | tokenizer 如何注入 | `EVAL_TOKENIZER_URL → EnvSettings → build_tasks_for_profile → scorer → 共享 TokenCounter`；benchmark 传 `None` | scorer 是唯一能拿到 thinking/final 原文的位置；避免云端 run 误连本地 8080（3.1、3.3、3.4） |
| D5 | suite `max_tokens` 与 YAML 示例不一致 | 先扩展四个 SuiteConfig，再使用 1.1 的 YAML；全局值仅兜底，`set_model_info` 取最大值 | 否则 Pydantic 校验失败；全局值不应成为 suite 上限（1.1、3.1、3.2） |
| D6 | 是否实现 `budget_sweep` 配置 | **不实现**；用 `inkling2_budget_b16/b24/b32` + `inkling2_eval_v2` 四个独立 profile | 一次 run 一个 summary，保持 manifest/跳过逻辑清晰；避免单 run 混多档预算（1.3、Phase 2） |
| D7 | 0 正确题如何取值 | 三个 `*_per_correct` 返回 `null`，报告显示 `—`；`correct_per_1k_tokens` 有 token 时为 0.0 | 避免把“没有正确题”误读为“效率为 0”（2.3、3.6） |
| D8 | Agent 多轮如何拆分 | 总量用 `model_usage`；拆分标记 `last_turn` / `last_turn_estimated`；provider 汇总标记 `all_turns`；报告加脚注 | 最后一轮不能代表全程，但总成本必须真实（2.5、3.4） |
| D9 | `thinking_ratio` 分母 | 样本与聚合均用 `thinking + final`；另设 `thinking_share_of_output` | 用总 output 作分母会被 Agent 多轮稀释；两个指标分别表达“思考占思考+正文”和“思考占全部输出”（2.2、2.3） |
| D10 | benchmark 预算是否与 target 一致 | 主对比必须同 `budget_profile`；成本受限时 16k 单列并标 `budget_mismatch` | 跨预算比较 `tokens_per_correct` 无意义（3.5、Phase 3、5.4） |
| D11 | 硬件冷却 | 每个本地 run 之间 60 s；显存温度 ≥ 95 °C 暂停 120 s | 8k 已到 90 °C，32k 持续时间更长（Phase 2、5.3） |
| D12 | `sample.model_usage` 是否可靠 | 保持 `log_samples=True`；缺失时回退 `output_only` 并告警，不静默记 0 | Inspect 0.3.292 已确认 `EvalSample.model_usage` 可用；裁剪 samples 会丢失（2.1、3.2、5.7） |
| D13 | 旧基线是否要重跑 | **不重跑**；新增 `eval/inkling2/resummarize.py` 从 `.eval` 日志离线复算严格截断与估计 token 效率 | 旧日志保留 `model_usage` 与 `stop_reason`，复算成本接近 0；128k 部分结果也能得到严格口径（3.7、Phase 0、Phase 1） |
