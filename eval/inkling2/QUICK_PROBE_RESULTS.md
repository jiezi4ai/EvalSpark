# Inkling-2-Mini 快速验证结果（Quick Probe v1）

> 运行日期：2026-12-01
> 部署：`NativeFP4-Q8 + 64k_np1`（单 7900XT，dflash2_ngram，K8V4）
> 方案：`eval/inkling2/QUICK_PROBE_PLAN.md`
> 自动报告：`eval/inkling2/quick_probe_report.md`（6144 全量）
> 原始指标：`eval/inkling2/quick_probe_metrics.json`

---

## 1. 结论先行

| 问题 | 结论 |
| :--- | :--- |
| 截断 | **已解决**。4096 / 6144 均为 **0/13** 严格截断；旧 `b32` 同题 6/11 截断。 |
| 重复 | **未观察到显著重复**。最长重复片段 74–106 tokens，旧截断样本达到 512 上限；无 Agent 重复工具调用。 |
| 过度思考 | **Coding/Writing/Agent 正常；Reasoning 仍偏长**。4096 下 `caesar` 稳定贴着预算，3 次里有 1 次预算耗尽后空答案/错答案。 |
| 预算 | **4096 对 Reasoning 偏紧；6144 更稳**。6144 全量 13 题无预算失败，`caesar` 4412 tokens 后正确作答。 |
| 质量 | 6144 全量均分 **0.8727**；4096 首轮 0.8075（受 2 个 Reasoning 预算失败拖累）。 |

**建议**：生产默认保留 `temp=0.6`、`top_p=1.0`、`top_k=0`、`min_p=0.0`；把
`reasoning_budget` 从 4096 提到 **6144**（Reasoning 密集场景），并相应把
`max_tokens` 从 8192 提到 **12288** 保留正文余量，或对 Reasoning 单独使用更高预算。

---

## 2. 运行矩阵

| Tag | 预算 | 范围 | 截断 | Overall | 说明 |
| :--- | ---: | :--- | ---: | ---: | :--- |
| `quick-new` | 4096 | 13 题 | 0/13 | 0.8075 | 首轮；Reasoning 2/4 预算耗尽后失败 |
| `quick-new-r2` | 4096 | Reasoning 4 题 | 0/4 | 0.8074 | 复核；无预算失败 |
| `quick-new-r3` | 4096 | Reasoning 4 题 | 0/4 | 0.8074 | 复核；无预算失败，`caesar` 4104 tokens |
| `quick-b6144` | 6144 | Reasoning 4 题 | 0/4 | 0.8074 | `caesar` 3145 tokens，明显更从容 |
| `quick-b6144-full` | 6144 | 13 题 | **0/13** | **0.8727** | 最终推荐档；无预算失败 |
| `b32`（旧） | 无 | 同题 11 个 | 6/11 | 0.4263 | temp 0.0，无预算，32k/16k 仍截断 |

---

## 3. 截断与重复

### 3.1 截断

- 4096 首轮：13/13 `stop_reason=stop`，无 `max_tokens`。
- 6144 全量：13/13 `stop=stop`，无 `max_tokens`。
- 旧 `b32` 同题：`coding_09/12/17/18`、`rg_caesar_cipher_00`、`writing_en_03`
  共 6 题 `max_tokens`，其中 4 道 Coding 在 32k 下仍被截断。

### 3.2 重复指标

| 指标 | 4096 首轮 | 6144 全量 | 旧 b32（截断样本） |
| :--- | ---: | ---: | ---: |
| 最低 thinking unique-8 | 0.8870 | 0.8931 | **0.0415** |
| 最长重复片段 | 74 | 106 | **512（上限）** |
| 最大重复行比例 | 0.1692 | 0.2737 | **0.9565** |
| Agent 重复工具调用 | 0 | 0 | — |

结论：没有出现旧配置那种“整段复读/空转”的退化循环。6144 全量中
`coding_18` 的 final unique-8 为 0.7381，但人工查看是完整实现，属于代码结构
天然重复，不是循环。

---

## 4. Reasoning 预算敏感性

同一组 4 道 Reasoning 题（seed 42，同一部署）：

| 运行 | 预算 | caesar thinking/final/score | countdown thinking/final/score | 预算失败 |
| :--- | ---: | :---: | :---: | ---: |
| `quick-new` | 4096 | 4111 / 7 / **0.000** | 4111 / 23 / **0.050** | **2** |
| `quick-new-r2` | 4096 | 3935 / 25 / 0.980 | 565 / 16 / 1.000 | 0 |
| `quick-new-r3` | 4096 | 4104 / 25 / 0.980 | 1277 / 16 / 1.000 | 0 |
| `quick-b6144` | 6144 | 3145 / 25 / 0.980 | 565 / 16 / 1.000 | 0 |
| `quick-b6144-full` | 6144 | 4412 / 25 / 0.980 | 303 / 16 / 1.000 | 0 |

解读：

- `caesar` 在 4096 下 3 次都用到 3935–4111 tokens（96–100% 预算），
  其中 1 次预算耗尽后输出空 `<answer></answer>`。
- 提到 6144 后，`caesar` 在两次运行中分别为 3145 / 4412 tokens，均正确；
  仍偏高，但不再贴死上限。
- `countdown` 在 4096 首轮偶发进入长思考（4111 tokens）后给错答案；
  其余运行 303–1277 tokens 均正确。
- `rg_propositional_logic_00` 在所有配置下都是 0.25，属于任务/模型能力问题，
  与预算无关。

因此：**4096 不是稳定安全值，6144 是更合理的最小推荐值**。若要求对
`caesar` 这类暴力枚举题更稳，可在 Reasoning 场景用 8192。

---

## 5. 各维度结果（6144 全量）

| Suite | n | 分数 | 截断 | 平均 Thinking | 备注 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| Coding | 4 | 0.750 | 0 | 2390 | `coding_09/12/17` 通过；`coding_18` 因 `_parse_field` 逻辑错误未通过，非截断/重复 |
| Reasoning | 4 | 0.807 | 0 | 1283 | 3/4 正确；`propositional_logic_00` 固定 0.25 |
| Agent | 2 | 1.000 | 0 | 7（仅末轮） | 无重复工具调用 |
| Writing | 3 | 0.933 | 0 | 873 | 无 Judge，仅确定性评分；`zh_02` 0.921 |

对比旧 `b32` 同题 11 个（不含 Agent）：旧均分 0.4263、截断 6/11；
新 6144 同 11 题均分约 0.821、截断 0/11。旧分低主要因为截断样本直接 0 分。

---

## 6. 风险与限制

1. **样本量小**：每维度 2–4 题，且 `temp=0.6` 有明显随机性
   （`coding_18` 在 4096 通过、6144 未通过；`countdown` 在 4096 首轮失败、复跑通过）。
   结论用于快速验证，不替代全量 76 题评测。
2. **Reasoning 覆盖不足**：profile 的 `per_task_limit: 1` 只跑每类 `_00`，
   未覆盖旧 `b32` 中同样截断的 `caesar_01/02`、`countdown_03`。
   若要确认预算上限，建议再跑 `per_task_limit: 4` 的 Reasoning 专项。
3. **Writing 无 Judge**：`JUDGE_*` 未配置，写作分数仅为确定性约束分，不代表文采。
4. **Agent thinking 口径**：仅统计最后一轮，数值偏小；总成本仍以 `model_usage` 为准。
5. **6144 + 8192 的余量**：Reasoning final 很短，8192 足够；但若全局设为 6144，
   Coding 长答案理论上可能挤占正文。生产建议 `budget=6144, max_tokens=12288`，
   或对 Reasoning 单独启用更高预算。

---

## 7. 建议的后续动作

1. **生产参数**：`temp=0.6`、`top_p=1.0`、`top_k=0`、`min_p=0.0` 保留；
   `reasoning_effort=low` 保留；`reasoning_budget` 改 **6144**；
   `max_tokens` 改 **12288**（或 Reasoning 单独 8192 / 12288）。
2. **Reasoning 专项**：用 `per_task_limit: 4` 跑 `caesar` + `countdown`，
   确认 6144 是否覆盖旧 `b32` 截断的 `_01/_02/_03` 变体。
3. **全量复跑**：确认后跑一次 `inkling2_eval` 76 题（temp 0.6 + budget 6144），
   与旧 `b32` 对比 `tokens_per_correct` 和截断率。
4. **可选**：若仍出现预算耗尽后空答案，强化 `--reasoning-budget-message`
   （明确要求“输出非空最终答案”），或对 Reasoning 使用 8192。
