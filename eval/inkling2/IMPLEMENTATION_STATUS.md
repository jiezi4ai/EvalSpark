# Inkling-2-Mini × EvalSpark V2.1 实施交接说明

> 生成时间：2026-12-01
> 关联方案：`eval/inkling2/PLAN_V2.md`（V2.1，含 D1–D13 决策记录）
> 当前阶段：代码与报告层完成；真实硬件验证进行中
> 当前测试：`77 passed`

---

## 1. 一句话结论

V2.1 的**代码底座、报告层、离线复算工具、V2/预算 profile 都已完成**：分 suite 预算、`EVAL_TOKENIZER_URL`、token 效率指标、严格截断统计、四个 scorer 的精确 token 注入、报告展示、旧 run 复算脚本、B16/B24/B32 校准 profile 均已落地，现有 77 个测试全绿。

**剩余工作全部依赖真实硬件运行**：16k 快速验证、B16/B24/B32 预算校准、64k/128k/256k 全量重跑、benchmark 与最终报告。

> 说明：2026-12-01 曾出现一次模型生成循环，发生在准备创建 `tests/test_task_token_metadata.py` 时。该循环**没有造成代码损坏**；该测试现已补齐并通过。

---

## 2. 已完成内容

### 2.1 方案与口径（`eval/inkling2/PLAN_V2.md` V2.1）

已固化以下决策：

- 严格截断：
  `truncated = truncated_thinking or stop_reason in {"max_tokens", "model_length"}`
- token 拆分优先级：`provider > exact > estimated`
- `completion_tokens` 始终取 `sample.model_usage`
- 0 正确题时三个 `*_per_correct` 返回 `null`
- Agent 多轮拆分标记 `last_turn` / `last_turn_estimated`
- `thinking_ratio` 用 `thinking + final` 作分母，另设 `thinking_share_of_output`
- benchmark 只在同 `budget_profile` 下比较 `tokens_per_correct`
- 旧 8k/128k 基线用 `.eval` 日志离线复算，不重跑
- 不实现 `budget_sweep`，改用独立 profile

### 2.2 `src/eval_pack/config.py`

- 四个 Suite 配置新增可选 `max_tokens`（128–65536）：
  - `CodingSuiteConfig`
  - `ReasoningSuiteConfig`
  - `AgentSuiteConfig`
  - `WritingSuiteConfig`
- `EnvSettings` 新增 `eval_tokenizer_url`，读取 `EVAL_TOKENIZER_URL`。
- 新增 `has_tokenizer` 属性。
- `safe_fingerprint()` 增加 `eval_tokenizer_url_configured`，只记录是否配置，不持久化 URL。
- `.env.example` 已增加 `EVAL_TOKENIZER_URL=` 示例。
- `CHANGELOG.md` 已记录该能力。

### 2.3 新增 `src/eval_pack/token_metrics.py`

已实现：

- `TokenCounter`
  - 调用 llama-server `POST /tokenize`
  - 请求体：`{"content": text, "add_special": false}`
  - 30 s 超时、SHA256 缓存、空文本返回 0
  - 失败返回 `None`，只告警一次，累计 `failure_count`
  - `stats()` 输出 requests / failures / cache_hits / cache_entries
- `estimate_split(thinking_chars, final_chars, total_tokens)`
- `resolve_token_split(...)`
  - `provider > exact > estimated`
  - 自动给出 `token_count_source` / `token_split_scope`
- `is_truncated()` / `truncation_reason()`
- `compute_token_efficiency(samples)`
  - 总输出 / thinking / final
  - `thinking_ratio` / `thinking_share_of_output`
  - `tokens_per_correct` / `thinking_tokens_per_correct` / `final_tokens_per_correct`
  - `truncated_count` / `truncated_wasted_tokens` / `wasted_token_ratio`
  - `correct_per_1k_tokens`
  - `token_count_source` / `token_split_scope` 分布

### 2.4 `src/eval_pack/runner.py`

- 新增 `resolve_suite_budgets()`：
  - suite 级 `max_tokens` 优先；
  - 未配置时回退 profile 全局值；
  - 全局值不是上限。
- 每个 suite 使用独立 `GenerateConfig`：
  - `gen_config.model_copy(update={"max_tokens": ...})`
- `set_model_info(output_tokens=max(profile.max_tokens, max_suite_budget))`
- `build_tasks_for_profile(..., token_counter=...)`
- `run_regression_suite`：
  - target 且配置了 tokenizer 时创建共享 `TokenCounter`
  - benchmark 角色自动禁用本地 tokenizer
  - 把 `TokenCounter` 注入所有 scorer
- `summarize_eval_log()` 新增：
  - `completion_tokens`（`sample.model_usage`，缺失回退 `sample.output.usage`）
  - `stop_reason`
  - 严格 `truncated` / `truncated_reason`
  - 每样本 `thinking_tokens` / `final_tokens` / `wasted_tokens`
  - `token_count_source` / `token_split_scope` / `usage_source`
  - 每个 suite 的 `token_efficiency`
  - 保留旧 `truncated_thinking_count/rate`
  - 新增严格 `truncated_count/rate`
- `summary.json` 新增：
  - `budget_profile`
  - `effective_suites`
  - `token_efficiency`（overall）
  - `tokenizer`
- `manifest.json` 新增：
  - `budget_profile`
  - `effective_output_tokens`
  - `effective_suites`
  - `tokenizer_configured`

### 2.5 四个 scorer 注入

- `src/eval_pack/tasks/__init__.py`
  - 新增 `token_usage_metadata()`
  - 只有 thinking / final 都计数成功时才写 `token_count_source="exact"`
- `coding.py` / `reasoning.py` / `writing.py`
  - `scope="single_turn"`
- `agent.py`
  - `scope="last_turn"`
- 所有 scorer 都保留原有 `thinking_chars` / `final_chars` / `truncated_thinking`，不改变旧字段语义。

### 2.6 测试

新增/更新：

- `tests/test_token_metrics.py`（8 个用例）
  - 精确计数、缓存、空文本、失败回退
  - provider / exact / estimated 优先级
  - 严格截断与原因
  - 聚合公式、零正确题、空样本
- `tests/test_runner_budgets.py`（7 个用例）
  - 严格截断
  - provider `reasoning_tokens` 优先
  - exact metadata 优先
  - Agent `last_turn` / `last_turn_estimated`
  - `output_only` 回退
  - 分 suite 预算解析
  - `run_regression_suite` 实际传入不同 `max_tokens`
- `tests/test_config.py`（新增 2 个用例）
  - suite `max_tokens` 加载与边界
  - `EVAL_TOKENIZER_URL` 读取、去尾斜杠、空值、fingerprint
- `tests/test_task_token_metadata.py`（7 个用例）
  - `token_usage_metadata` 正常 exact / 无 counter / disabled / 失败回退
  - reasoning + mockllm 注入 `exact` + `single_turn`
  - writing + mockllm 注入 `exact` + `single_turn`
- `tests/test_resummarize.py`（2 个用例）
  - 不覆盖原 `summary.json`，写出 `summary.resummarized.json`
  - 缺失 `summary.json` 时从 `.eval` 日志重建
- `tests/test_report_diff.py`（新增 4 个用例）
  - 单次报告展示 token efficiency
  - 同 budget profile 输出效率差值
  - 不同 budget profile 标记 `budget_mismatch`
  - `load_run_summary` 优先读取 `summary.resummarized.json`
- `tests/test_runner_budgets.py`（新增 1 个用例）
  - `inkling2_eval_v2` / `b16` / `b24` / `b32` profile 的预算解析
- `tests/test_writing_metrics.py`（新增 2 个用例）
  - Judge 空响应后重试并成功
  - Judge 连续空响应后按上限放弃并回退 deterministic-only

当前结果：

```bash
cd ~/Works/EvalSpark
.venv/bin/python -m pytest -q
# 77 passed
```

### 2.7 真实旧日志验证

用现有 `.eval` 日志离线跑新版 `summarize_eval_log`，结果与方案核对表一致：

| Run | Suite | 旧口径 | 严格口径 |
| :--- | :--- | ---: | ---: |
| `q-64k-np1` (8k) | Coding | 7/20 | 7/20 |
| `q-64k-np1` (8k) | Reasoning | 4/28 | 4/28 |
| `q-64k-np1` (8k) | Writing | 4/12 | 4/12 |
| `q-128k-np1` | Coding | 10/20 | **11/20** |
| `q-128k-np1` | Reasoning | 6/28 | 6/28 |

说明严格口径确实能抓到“thinking 已闭合但正文被截断”的情况。

现已提供正式复算脚本，可直接复现上表：

```bash
.venv/bin/python eval/inkling2/resummarize.py \
  --runs 'runs/*q-64k*' 'runs/*q-128k*'
```

脚本只写 `summary.resummarized.json`，不覆盖原 `summary.json`；若原 run 在写 summary 前中断（如 128k 基线），会从目录名和 `.eval` 日志重建最小元数据。`report.load_run_summary` 与 `eval/inkling2/collect.py` 都会优先读取复算结果。

---

## 3. 当前 `summary.json` 新增字段

新 run 的 `summary.json` 大致形状：

```json
{
  "budget_profile": "inkling2_eval_v2",
  "effective_suites": {
    "coding": {"max_tokens": 32768, "timeout_seconds": 900},
    "reasoning": {"max_tokens": 16384, "timeout_seconds": 900}
  },
  "tokenizer": {
    "enabled": true,
    "requests": 152,
    "failures": 0,
    "cache_hits": 0,
    "cache_entries": 152
  },
  "token_efficiency": {
    "sample_count": 76,
    "correct_count": 58,
    "total_output_tokens": 420000,
    "total_thinking_tokens": 300000,
    "total_final_tokens": 120000,
    "avg_thinking_tokens": 3947.4,
    "thinking_ratio": 0.7143,
    "thinking_share_of_output": 0.7143,
    "truncated_count": 0,
    "truncated_wasted_tokens": 0,
    "wasted_token_ratio": 0.0,
    "tokens_per_correct": 7241.3793,
    "thinking_tokens_per_correct": 5172.4138,
    "final_tokens_per_correct": 2068.9655,
    "correct_per_1k_tokens": 0.1381,
    "token_count_source": {"exact": 76, "estimated": 0, "provider": 0},
    "token_split_scope": {
      "single_turn": 60,
      "all_turns": 0,
      "last_turn": 16,
      "last_turn_estimated": 0
    }
  },
  "suites": {
    "coding": {
      "truncated_thinking_count": 0,
      "truncated_thinking_rate": 0.0,
      "truncated_count": 0,
      "truncated_rate": 0.0,
      "token_efficiency": { "...": "..." },
      "samples": [
        {
          "truncated": false,
          "truncated_thinking": false,
          "truncated_reason": null,
          "stop_reason": "stop",
          "completion_tokens": 1234,
          "thinking_tokens": 800,
          "final_tokens": 434,
          "thinking_ratio": 0.6483,
          "thinking_share_of_output": 0.6483,
          "wasted_tokens": 0,
          "token_count_source": "exact",
          "token_split_scope": "single_turn",
          "usage_source": "model_usage"
        }
      ]
    }
  }
}
```

注意：上面的数字只是形状示例，不是实际评测结果。

---

## 4. 已完成项与剩余验证

### 4.1 `tests/test_task_token_metadata.py` 已补齐

覆盖：

- `token_usage_metadata` 正常返回 `exact`
- `token_counter=None` 返回 `{}`
- counter disabled 返回 `{}`
- counter 失败返回 `{}`
- reasoning scorer + mockllm → `token_count_source="exact"`、`token_split_scope="single_turn"`
- writing scorer + mockllm → 同上

### 4.2 `report.py` / `collect.py` 已展示新指标

- `report.py`：单次报告增加 “Token & Thinking Efficiency” 表，并同时展示旧口径与严格截断。
- `report.py`：diff 增加效率差值，仅在 `budget_profile` 相同且存在效率数据时输出；否则显示 `budget_mismatch`。
- `collect.py`：质量表增加“截断率（旧/严格）”“平均 Thinking Tokens”“Thinking Ratio”“Tokens/Correct”“Budget”。

### 4.3 `eval/inkling2/resummarize.py` 已新增

- 读 `runs/<run>/inspect_logs/*.eval`
- 按文件名映射 suite，同一 suite 有多份日志时取最新
- 调用 `summarize_eval_log`
- 输出 `summary.resummarized.json`，不覆盖原 `summary.json`
- 缺失 `summary.json` 时也能从日志重建
- `--budget-profile` 可给旧 run 打上显式预算标签，供同预算比较

### 4.4 V2 / 预算校准 profile 已创建

- `configs/inkling2_eval_v2.yaml`：Coding 32k，Reasoning/Writing 16k，Agent 12k
- `configs/inkling2_budget_b16.yaml`：Coding 16k
- `configs/inkling2_budget_b24.yaml`：Coding 24k
- `configs/inkling2_budget_b32.yaml`：Coding 32k

### 4.5 精确 token 计数已做接口级验证

真实 llama-server 的 `/tokenize` 已确认接受：

```json
{"content": "hello world", "add_special": false}
```

并返回 `{"tokens": [...]}`。完整 16k smoke 仍在等待跑完后核对 `token_count_source=exact` 与 `tokenizer.failures`。

如果没有配置 `EVAL_TOKENIZER_URL`，`token_count_source` 会全部是 `estimated`，这是预期行为。

### 4.6 Agent 多轮口径（已知限制）

Agent 的 thinking/final 只代表最后一轮：

- exact → `last_turn`
- estimated → `last_turn_estimated`

总成本仍用 `model_usage` 全量 token，因此 `thinking_share_of_output` 会偏低。最终报告需要脚注说明。

---

## 5. 如何立即验证当前状态

### 5.1 跑全量测试

```bash
cd ~/Works/EvalSpark
.venv/bin/python -m pytest -q
# 期望：77 passed
```

只跑本次相关测试：

```bash
.venv/bin/python -m pytest -q \
  tests/test_token_metrics.py \
  tests/test_runner_budgets.py \
  tests/test_config.py \
  tests/test_task_token_metadata.py \
  tests/test_resummarize.py \
  tests/test_report_diff.py
```

### 5.2 用旧 `.eval` 日志验证严格截断

```bash
cd ~/Works/EvalSpark
.venv/bin/python - <<'PY'
from pathlib import Path
from inspect_ai.log import read_eval_log
from eval_pack.runner import summarize_eval_log

def suite_from_name(name: str) -> str:
    for key in ("coding", "reasoning", "agent", "writing"):
        if key in name:
            return key
    return name

for run in ["20261130_131751_q-64k-np1", "20261130_135417_q-128k-np1"]:
    print("==", run)
    for path in sorted(Path("runs", run, "inspect_logs").glob("*.eval")):
        log = read_eval_log(str(path))
        summary = summarize_eval_log(suite_from_name(path.name), log, 1.0)
        eff = summary["token_efficiency"]
        print(
            suite_from_name(path.name),
            "n=", summary["sample_count"],
            "legacy=", summary["truncated_thinking_count"],
            "strict=", summary["truncated_count"],
            "source=", eff["token_count_source"],
        )
PY
```

期望：

- 8k：Coding 7/20、Reasoning 4/28、Writing 4/12
- 128k：Coding 严格 11/20、旧口径 10/20

同样的核对现在可直接用脚本完成：

```bash
.venv/bin/python eval/inkling2/resummarize.py \
  --runs 'runs/*q-64k*' 'runs/*q-128k*'
jq '.suites.coding | {truncated_thinking_count, truncated_count}' \
  runs/*q-128k*/summary.resummarized.json
```

### 5.3 查看新 run 的字段

```bash
jq '.budget_profile, .effective_suites, .tokenizer, .token_efficiency' \
  runs/*v2-smoke-16k*/summary.json

jq '.suites | map_values(.token_efficiency.token_count_source)' \
  runs/*v2-smoke-16k*/summary.json
```

---

## 6. 下一步执行清单（按顺序）

> 本轮已执行 Step 1–5；Step 6–8 是数小时级真实 GPU 评测，需在 16k smoke 结果确认后继续。

### Step 1：补 scorer 注入测试 ✅

已新增 `tests/test_task_token_metadata.py`，覆盖第 4.1 节的 6 种情况。

```bash
.venv/bin/python -m pytest -q tests/test_task_token_metadata.py
.venv/bin/python -m pytest -q
```

### Step 2：补报告层 ✅

已修改：

- `src/eval_pack/report.py`
- `eval/inkling2/collect.py`

单次报告列：

```text
Suite | Output Tokens | Thinking Tokens | Thinking Ratio | Thinking Share |
Tokens/Correct | Correct/1k | Truncated | Wasted% | Source
```

diff 只在 `baseline.budget_profile == candidate.budget_profile` 时输出效率差值，否则显示 `budget_mismatch`。

### Step 3：补离线复算工具 ✅

已新增 `eval/inkling2/resummarize.py`：

```bash
.venv/bin/python eval/inkling2/resummarize.py --runs 'runs/*q-64k*' 'runs/*q-128k*'
```

输出 `summary.resummarized.json`，不覆盖原文件。

### Step 4：创建 V2 / 预算 profile ✅

已创建：

```yaml
profile: inkling2_eval_v2
max_tokens: 16384
timeout_seconds: 900
suites:
  coding:
    max_tokens: 32768
  reasoning:
    max_tokens: 16384
  agent:
    max_tokens: 12288
  writing:
    max_tokens: 16384
```

以及：

- `inkling2_budget_b16.yaml`：Coding 16384
- `inkling2_budget_b24.yaml`：Coding 24576
- `inkling2_budget_b32.yaml`：Coding 32768

### Step 5：真实 16k 快速验证（已完成首轮）

先在 `.env` 增加（本轮已加入）：

```bash
EVAL_TOKENIZER_URL=http://127.0.0.1:8080/tokenize
```

然后：

```bash
.venv/bin/python eval/inkling2/run_eval.py run \
  --config 64k_np1 \
  --profile inkling2_eval_16k \
  --tag v2-smoke-16k \
  --only coding,writing
```

首轮结果（`runs/20261201_003647_v2-smoke-16k`）：

| Suite | 题数 | 均分 | 旧截断 | 严格截断 | Token 来源 | Thinking Ratio | Tokens/Correct | 浪费率 |
| :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: |
| Coding | 20 | 65.0% | 6/20 | **6/20** | exact 20/20 | 95.8% | 12,554 | 60.2% |
| Writing | 12 | 81.5% | 2/12 | **2/12** | exact 12/12 | 92.4% | 7,396 | 49.2% |

验证结论：

- `tokenizer.failures == 0`，Coding/Writing 全部为 `exact` / `single_turn`。
- 6 道 Coding 截断全部是 `max_tokens` 且 final token 为 0，说明 16k 对 Coding 明显不够。
- 首轮 Writing Judge 覆盖为 9/12，有 3 次空响应回退 deterministic-only；已为 Judge 增加最多 3 次重试。
- writing-only 复核（`runs/20261201_010834_v2-smoke-16k-writing-retry`）中 Judge 已不再出现空响应错误，覆盖 8/12；其余 4 题是 16k 下 thinking 循环导致 `max_tokens`、没有 final 文本，Judge 无法评分，不是 Judge 接口故障。
- 该结果说明 Writing 16k 也可能偏紧；按当前约定先按原 V2 profile 跑完全量，再根据最终结果讨论是否把 Writing 预算上调。

### Step 6：64k 预算校准

```bash
.venv/bin/python eval/inkling2/run_eval.py run --config 64k_np1 \
  --profile inkling2_budget_b16 --tag q-64k-np1-b16 --only coding,reasoning,writing

sleep 60

.venv/bin/python eval/inkling2/run_eval.py run --config 64k_np1 \
  --profile inkling2_budget_b24 --tag q-64k-np1-b24 --only coding,reasoning,writing

sleep 60

.venv/bin/python eval/inkling2/run_eval.py run --config 64k_np1 \
  --profile inkling2_budget_b32 --tag q-64k-np1-b32 --only coding,reasoning,writing
```

判定：严格截断 < 2%、Coding 0 截断，再选 `tokens_per_correct` 最低的最小预算。

### Step 7：全量重跑

```bash
.venv/bin/python eval/inkling2/run_eval.py run --config 64k_np1 \
  --profile inkling2_eval_v2 --tag q-64k-np1-v2

.venv/bin/python eval/inkling2/run_eval.py run --config 128k_np1 \
  --profile inkling2_eval_v2 --tag q-128k-np1-v2

.venv/bin/python eval/inkling2/run_eval.py run --config 256k_np1 \
  --profile inkling2_eval_v2 --tag q-256k-np1-v2

.venv/bin/python eval/inkling2/run_eval.py benchmark \
  --profile inkling2_eval_v2 --tag q-benchmark-v2
```

每个本地 run 之间冷却 60 s；显存温度 ≥ 95 °C 时暂停 120 s。

### Step 8：最终报告

```bash
.venv/bin/python eval/inkling2/collect.py \
  --runs 'runs/*q-64k*' 'runs/*q-128k*' 'runs/*q-256k*' 'runs/*benchmark*' \
  --out eval/inkling2/report.md
```

报告中必须包含：

- 严格截断率与旧口径截断率
- `tokens_per_correct` 同预算对比
- `thinking_ratio` / `thinking_share_of_output`
- 截断浪费 token 占比
- 速度与硬件矩阵

---

## 7. 如果要从零重新执行

推荐顺序：

```text
1. config.py：suite max_tokens + EVAL_TOKENIZER_URL
2. token_metrics.py
3. runner.py：分 suite 预算 + 严格截断 + token_efficiency
4. tasks/__init__.py：token_usage_metadata
5. 四个 scorer 注入
6. tests/test_token_metrics.py
7. tests/test_runner_budgets.py
8. tests/test_task_token_metadata.py
9. report.py / collect.py
10. resummarize.py
11. V2 / budget profiles
12. 16k 快速验证
13. B16 / B24 / B32 校准
14. 64k / 128k / 256k 全量 + benchmark
15. 最终报告
```

建议先做一个 checkpoint commit，因为当前改动都未提交：

```bash
cd ~/Works/EvalSpark
git add -A
git commit -m "checkpoint: V2.1 budgets, token metrics, strict truncation"
```

之后无论继续还是回退，都有安全点。

---

## 8. 关键口径速查

| 项 | 口径 |
| :--- | :--- |
| 严格截断 | `truncated_thinking or stop_reason in {max_tokens, model_length}` |
| 旧截断 | `truncated_thinking` |
| token 优先级 | `provider > exact > estimated` |
| 总输出 token | `sample.model_usage.output_tokens` 总和 |
| 0 正确题 | `tokens_per_correct` 等返回 `null`，报告显示 `—` |
| `thinking_ratio` | `thinking / (thinking + final)` |
| `thinking_share_of_output` | `thinking / completion_tokens` |
| Agent 拆分 | exact `last_turn`；estimated `last_turn_estimated` |
| benchmark 对比 | 必须同 `budget_profile`，否则标 `budget_mismatch` |
| 硬件冷却 | run 间 60 s；显存温度 ≥ 95 °C 暂停 120 s |

---

## 9. 常见问题

### 9.1 `token_count_source` 全是 `estimated`

检查：

- `.env` 是否有 `EVAL_TOKENIZER_URL=http://127.0.0.1:8080/tokenize`
- llama-server 是否启动
- `/tokenize` 是否返回 `{"tokens": [...]}`
- `summary.json.tokenizer.failures` 是否大于 0

### 9.2 0 正确题时报告显示 `—`

这是预期行为，不是 bug。`tokens_per_correct` 在 `correct_count=0` 时返回 `null`。

### 9.3 旧 run 没有 `token_efficiency`

旧 `summary.json` 不会自动更新。需要 `resummarize.py` 从 `.eval` 日志复算。

### 9.4 报告里看不到新指标

旧 run 需要先用 `resummarize.py` 生成 `summary.resummarized.json`；报告层会优先读取该文件。

### 9.5 Agent 的 thinking ratio 看起来偏低

Agent 只统计最后一轮 thinking/final，但 `completion_tokens` 是全轮次总量，所以 `thinking_share_of_output` 会偏低。这是已知口径，报告需加脚注。

---

## 10. 文件清单

### 已修改

- `.env.example`
- `CHANGELOG.md`
- `src/eval_pack/config.py`
- `src/eval_pack/runner.py`
- `src/eval_pack/tasks/__init__.py`
- `src/eval_pack/tasks/coding.py`
- `src/eval_pack/tasks/reasoning.py`
- `src/eval_pack/tasks/agent.py`
- `src/eval_pack/tasks/writing.py`
- `tests/test_config.py`
- `tests/test_runner_budgets.py`
- `tests/test_report_diff.py`
- `src/eval_pack/report.py`
- `eval/inkling2/collect.py`

### 新增

- `eval/inkling2/PLAN_V2.md`
- `eval/inkling2/IMPLEMENTATION_STATUS.md`
- `eval/inkling2/resummarize.py`
- `src/eval_pack/token_metrics.py`
- `tests/test_token_metrics.py`
- `tests/test_runner_budgets.py`
- `tests/test_task_token_metadata.py`
- `tests/test_resummarize.py`
- `configs/inkling2_eval_v2.yaml`
- `configs/inkling2_budget_b16.yaml`
- `configs/inkling2_budget_b24.yaml`
- `configs/inkling2_budget_b32.yaml`

### 待运行（非代码）

- Step 5：`v2-smoke-16k` 快速验证
- Step 6：B16 / B24 / B32 预算校准
- Step 7：64k / 128k / 256k 全量重跑 + benchmark
- Step 8：最终报告

> 注意：`src/eval_pack/cli.py` 和 `src/eval_pack/tasks/writing.py` 还包含更早阶段未提交的改动（judge、seed 等），提交前请一并 review。
