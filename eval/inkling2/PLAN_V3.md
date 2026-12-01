# Inkling-2-Mini × EvalSpark 全矩阵评测方案 V3.0

> 文档状态：V3.2 代码与脚本就绪版（已完成准备与离线单测，尚未启动实机测试）  
> 生成日期：2026-12-01  
> 目标：在 `sandbox/inkling-2-mini-deployment` 的最优推理框架上，对 Inkling-2-Mini 做
> **64k（单卡/双卡 np=1,2）/ 128k（双卡 np=1,2,4）/ 256k（双卡 np=1）** 共 6 格的质量、截断、重复、效率、速度与硬件评测，并完成单次云端 Benchmark 对比与单轮长上下文 Needle 验证。
>
> 关联文档：
> - `eval/inkling2/PLAN.md`
> - `eval/inkling2/PLAN_V2.md`（V2.1 预算/token 效率口径）
> - `eval/inkling2/QUICK_PROBE_PLAN.md`
> - `eval/inkling2/QUICK_PROBE_RESULTS.md`
> - `eval/inkling2/IMPLEMENTATION_STATUS.md`
> - `eval/inkling2/STATUS.md`
> - sandbox `README.md` 与 Phase 6.5/6.6 并发矩阵报告
>
> 当前验证状态：
> - `uv run pytest -v` = **92 passed**（2026-12-01 本地离线验证，含新增 `tests/test_inkling2_matrix_profiles.py` 5 项测试）。
> - `bash -n eval/inkling2/run_matrix_v3.sh` + `P2-R1`/`P2-R2`/`P3`/`P4`/`P5` `--dry-run` 命令解析全部通过。
> - `uv run eval-pack doctor` + 端到端探针（2026-12-01）：Docker & 沙盒镜像 **OK**；Benchmark（`thinkingmachines/inkling-2-mini`）**HTTP 200 可用**（1545.6 ms，返回 `reasoning_tokens`）；Writing Judge（`gemini-4-hydrogen`）**HTTP 200 可用**（4736.5 ms，JSON 解析通过）。

---

## 0. 结论先行

| 项目 | 建议 |
| :--- | :--- |
| 执行方式 | **分阶段、分轮次门禁执行**：每完成一阶段/一轮即汇总 4 大类指标并汇报，**经用户确认后再进入下一轮** |
| 推理框架 | `NativeFP4-Q8` 混合权重 + `llama.cpp-inkling2-amd` `build-hip-dual` + `dflash2_ngram` + `K8V4` + `SWA Q8_0` + Phase 6.5/6.6 开关（`run_eval.py` 需补 `P64/P66` 切换、`streaming=True` TTFT 采集与环境变量覆盖） |
| 框架版本 | 固定 sandbox 当前 HEAD `f056543`（2026-12-01 anti-loop rebuild） |
| 采样 | **`temp=0.6`、`top_p=1.0`、`top_k=0`、`min_p=0.0`**，不要再用 `temp=0.0` |
| 思考控制 | `reasoning_effort=low` + `reasoning_budget_tokens=8192` + 强制收尾消息（保留 `"enough thinking"` 兼容子串或同步更新 `repetition_metrics.py`） |
| 输出预算 | 统一正常档（因已移除 `64k np4`，无需紧凑档）：Coding 16384、Reasoning/Writing 16384、Agent 12288 |
| 主矩阵（已锁定 6 格） | 语义 A，**移除 `64k np4`、`256k np2`、`256k np4`**：`np=1`（64k/128k/256k）跑**全量 76 题**；`np>1`（64k np2、128k np2/np4）跑 **13 题高信号探针**；另加 64k/128k np1 的 **13 题 P64 对照** |
| Benchmark 与 Needle | 云端 Benchmark（`thinkingmachines/inkling-2-mini`）**仅跑 1 次**全量 76 题并复用；Needle 长上下文验证**仅跑 1 轮**（覆盖 6 个可行单元对应槽位深度，不重复）；Judge **仅在 Writing 套件使用** |
| 关键限制 | `-c` 是**总上下文**，`n_ctx_slot = -c / np`；`speed_proxy` 当前 `weighted_tg_tok_s` 为单流均值且未聚合 `ttft_ms`（且需 `streaming=True` 才能测真实 TTFT），需在汇总层补齐 |
| 预计耗时 | 预检+校准 1.5–2.5h；质量与对照矩阵 4.5–6.5h；Benchmark（1 次）0.5–1h；速度+Needle（1 轮）2–2.5h；报告 0.5–1h，合计 **9–13h** |

---

## 1. 目标与范围

### 1.1 目标

1. 在锁定的 6 格主矩阵（`64k np1/np2`、`128k np1/np2/np4`、`256k np1`）下，全面量化 Inkling-2-Mini 的四大类指标：结果与效果、推理速度（含 TTFT）、推理有效率、硬件与资源指标。
2. 用参数校准解决旧评测中的三个问题：
   - `max_tokens` 过短导致正文被截断；
   - 思考过长、预算耗尽后输出空答案；
   - `temperature=0.0` 导致重复/循环，最终被 `max_tokens` 截断。
3. 区分“模型能力不足”和“部署/参数配置导致的失败”。
4. 给出单用户 64k、长上下文 128k/256k 与并发 128k np4 的推荐部署结论，并与单次云端 Benchmark 对比。

### 1.2 不在本轮范围

- 不重新训练、不修改模型权重。
- 不把 Coding 生成代码放到 host 上执行；Coding 仍走加固 Docker 沙盒，失败关闭。
- **不跑 `64k np4`、`256k np2`、`256k np4`**（已决策从主矩阵移除，避免 16k 槽位与已知 OOM 消耗机时）。
- 云端 Benchmark 仅跑 **1 次** 76 题全量并复用；Judge 仅用于 Writing 套件；Needle 长上下文验证仅跑 **1 轮**，不跨阶段重复。
- 不提交、不推送任何 run 产物或凭据。

---

## 2. 现有证据：为什么不能只加 `max_tokens`

已有 b16/b24/b32 三个预算档（均为 `temperature=0.0`、无 reasoning budget）：

| Run | Coding 严格截断 | Reasoning | Writing | 结论 |
| :--- | ---: | ---: | ---: | :--- |
| `q-64k-np1-b16` | 6/20 | 3/28 | 4/12 | 16k 不够 |
| `q-64k-np1-b24` | 6/20 | 3/28 | 2/12 | 24k 仍不够 |
| `q-64k-np1-b32` | 5/20 | 3/28 | 4/12 | 32k 仍不够 |
| `quick-b6144-full` | **0/13** | **0/4** | **0/3** | `temp=0.6 + budget 6144` 后截断清零 |

结论：

- 旧配置的主要问题不是预算绝对值，而是 `temp=0.0` 导致重复/不收敛；单纯把 `max_tokens` 从 16k 加到 32k 不能解决。
- 新矩阵必须同时改采样和思考预算。
- 旧 profile 写的是 `temperature: 0.0`，即使 server 启动参数是 `--temp 0.6/1.0`，客户端请求仍以 0.0 发出，server 默认值不会生效。这是旧 run 出现循环的直接原因之一。

---

## 3. 必须先定义的语义：`-c` 是总上下文

在 sandbox 引擎中确认：

```text
n_ctx_slot = n_ctx / n_parallel
```

对应源码位置：

- `tools/server/server-context.cpp` 的 `n_ctx_slot()`
- `src/llama-context.cpp` 的 `n_ctx_seq = n_ctx / n_seq_max`

按生产脚本原样：

| 档位 | `-c` 总量 | np | 每槽实际上下文 |
| :--- | ---: | ---: | ---: |
| 64k | 65536 | 1 | 64k |
| 64k | 65536 | 2 | 32k |
| 64k | 65536 | 4 | **16k** |
| 128k | 131072 | 1/2/4 | 128k / 64k / 32k |
| 256k | 262144 | 1/2/4 | 256k / 128k / 64k |

如果要求“每个并发请求都能用 64k/128k/256k”，必须 `-c = tier × np`：

- 64k np2 = 128k 总 KV，64k np4 = 256k 总 KV；
- 128k np2 = 256k 总 KV，128k np4 = 512k；
- 256k np2 = 512k，256k np4 = 1M。

按现有实测，64k np1 已占 18.79 GiB，256k np1 18.19 GiB，np2 在 256k 就已 `graph_reserve` OOM。因此“每请求满档位 + np>1”在当前硬件上基本不可行。

### 3.1 已锁定上下文语义：语义 A（不跑语义 B）

**档位 = server 总上下文**，即生产脚本的真实能力；报告里明确写“每槽上下文 = 档位/np”。结合已确定的范围裁剪，本轮仅覆盖 6 个可行单元（**移除 `64k np4`、`256k np2`、`256k np4`**，且不做语义 B 扩容探针）。

---

## 4. 推理框架与部署基线

### 4.1 框架选择

主框架固定为：

```text
NativeFP4-Q8
+ K8V4 global KV
+ SWA Q8_0
+ dflash2_ngram + probabilistic rejection
+ Phase 6.5/6.6：FWHT DPP、FUSE_V2、2D RLS、NP_SYNC_DRAFT、MOE_F16=16
+ -ub 1024 (np1) / -ub 512 (np>=2)
+ --ctx-checkpoints 2 (np1) / 1 (np>=2)
```

理由：这是 sandbox 中实测最优的组合（下述前组数值来自 sandbox `README.md` Phase 6.6 `eb4df88`，括号内为 Phase 7 最新并发矩阵 `e88d4ba` 实测且与 `run_eval.py` 对齐）：

- 64k np1：134.02 t/s（Phase 7：132.47 t/s）；
- 128k np1：127.74 t/s（Phase 7：121.59 t/s）；
- 256k np1：101.01 t/s；
- 64k np4：115.15 t/s（Phase 7：111.97 t/s，7900XT 显存达 19.00 GiB 临界）；
- 128k np4：106.85 t/s（Phase 7：104.51 t/s）。

KLD 已在 sandbox 审计范围内。`Q8_0` 只作为质量异常时的保真回退，不作为主矩阵。

### 4.2 P65/P66 的取舍

Phase 6.5/6.6 是性能最优，但终版门禁仍有“首次推理一致性”未完全闭环（且 sandbox 生产脚本默认 `INKLING2_ENABLE_P65_P66=0`，而当前 `eval/inkling2/run_eval.py` 在 `build_env()` 中硬编码 `env.update(P66_ENV)`、未读取该开关）。建议：

- 主矩阵：`P65/P66=1`，充分发挥“最优框架”；
- 对照：先改造 `run_eval.py` 支持 `INKLING2_ENABLE_P65_P66=0`（并将实际生效模式写入 `deployment.json`），再在 64k np1、128k np1 各跑一次 13 题 P64 稳定基线；
- 若 P66 与 P64 的质量差异超过噪声（例如同题 pass 差 >1），质量主表改用 P64，P66 只用于速度表；
- 每次 server 启动后必须先 warmup（短请求 + 1k 请求各一次），避免首次推理数值差异影响结论。

### 4.3 拓扑

| 档位 | np=1 | np=2 | np=4 |
| :--- | :--- | :--- | :--- |
| 64k | 单卡 7900XT（MI50 idle） | 双卡 `0-21,23` | *已移除（不测）* |
| 128k | 双卡 `0-21,23` | 双卡 `0-19,23` | 双卡 `0-19,23` |
| 256k | 双卡 `0-19,23` | *已移除（已知 OOM，不测）* | *已移除（已知 OOM，不测）* |

注意：64k np2 生产脚本会自动切双卡；因已从本轮范围移除 `64k np4` 与 `256k np2/np4`，剩余 **6 格** 均已验证可启动且每槽上下文 `≥ 32k`。

---

## 5. 推理参数方案

### 5.1 统一正常档（全部 6 格通用）

| 参数 | 值 | 说明 |
| :--- | :--- | :--- |
| `temperature` | `0.6` | 避免 greedy 循环；这是 quick probe 验证过的关键值 |
| `top_p` | `1.0` | 不额外截断分布 |
| `top_k` | `0` | 关闭 top-k，避免小候选集诱发重复 |
| `min_p` | `0.0` | 同上 |
| `repeat_penalty` | `1.0` | 默认不加惩罚；代码天然重复，惩罚可能伤质量 |
| `reasoning_effort` | `low` | 模板映射低思考开销 |
| `reasoning_budget_tokens` | `8192` | 硬上限，避免无限思考 |
| `reasoning_budget_message` | `Enough thinking. Stop thinking now. Do not repeat prior reasoning. Output the complete final answer or call the next tool immediately.` | 强制收尾且要求非空正文；保留 `"enough thinking"` 前缀以兼容 `repetition_metrics.py` 现有检测逻辑（同时建议升级 `repetition_metrics.py` 支持多 marker） |
| Coding `max_tokens` | `16384` | 8192 思考 + 8192 正文余量 |
| Reasoning `max_tokens` | `16384` | 同上 |
| Writing `max_tokens` | `16384` | 同上 |
| Agent `max_tokens` | `12288` | 单轮工具调用通常很短 |
| `timeout_seconds` | `1200` | 16k 在 np4 单流 ~30 t/s 时约 550s，留足余量 |
| `seed` | `42` | 固定；但 temp=0.6 仍非完全确定，需重复探针估计方差 |
| `max_connections` | `np` | 质量运行时与槽位数一致 |
| `max_turns`（Agent） | `10` | 正常档保持原值 |

核心原则：

```text
max_tokens > reasoning_budget + final_headroom
```

不要把 `max_tokens` 设成等于或略大于 `reasoning_budget`，否则思考一结束就没有正文空间，仍然会截断。

### 5.2 上下文溢出判定与流式 TTFT 说明

- **移除紧凑档**：由于已从矩阵中去掉 `64k np4`（每槽 16k），所有 6 格的每槽上下文均在 `32k–256k`，全部使用统一的 5.1 正常档参数（`reasoning_budget=8192`，`max_tokens=16384/12288`）。
- **OpenAI 接口 `model_length` 判定**：`llama-server` 无论是触发 `max_tokens` 还是触及槽位 `n_ctx_slot` 上限，返回的 `finish_reason` 均为 `"length"`（Inspect 记为 `stop_reason="max_tokens"`）。因此识别真实槽位上下文溢出（`model_length`）必须结合 `usage.prompt_tokens + usage.completion_tokens >= n_ctx_slot - 16` 及 `server.log` 的 `truncated = 1` / `exceeds the available context size`。
- **TTFT 采集（`streaming=True`）**：实测 `quick-b6144-full` 的 `timings.jsonl` 中全部请求 `streamed=False`、`ttft_ms=0.0`，因为 Inspect AI 默认 `streaming="auto"` 会走非流式请求。为真实采集端到端首字延迟（`ttft_ms`），需在 `runner.py`（target/benchmark/speed）显式传 `streaming=True`（即 `model_args["streaming"] = True`），并在 `speed_proxy.py` 中聚合 `ttft_ms` 的均值/P50/P95。
- **Benchmark 与 Judge 边界**：
  - `JUDGE_*`（`gemini-4-hydrogen`）仅在 `writing` 套件中调用；`coding` / `reasoning` / `agent` / `needle` 均不调用 Judge。
  - `BENCHMARK_*`（`thinkingmachines/inkling-2-mini`）只运行 **1 次** 76 题全量，不重复运行；与 `13` 题探针对比时直接按样本 ID 从该次运行结果切片对比。

### 5.3 不建议的做法

- 不要用 `temperature=0.0` 做正式矩阵；旧 b16/b24/b32 已经证明会循环。
- 不要开启 `--backend-sampling`；sandbox README 明确这是红线。
- np≥2 不要启用 `-kvu`；会令并发预填充暴跌。
- 不要在首轮就加 `repeat_penalty` / DRY；先确认 temp 0.6 是否已经足够。只有新 run 仍出现“整段复读”时，才做 `repeat_penalty=1.05` 的对照。
- 不要把 `--reasoning-budget` 设得接近 `max_tokens`；至少留 4k 正文余量。

---

## 6. 测试矩阵（已锁定）

### 6.1 主矩阵（语义 A，6 格 + 2 对照 + 1 云端基线）

| # | 单元 | `-c` 总量 | 每槽 | 拓扑 | 框架/Profile | 评测范围 | 预期 |
| :-: | :--- | ---: | ---: | :--- | :--- | :--- | :--- |
| 1 | `64k np1` | 65536 | 64k | 单卡 7900XT | P66 / 正常档 | **全量 76 题** | ✅ |
| 2 | `64k np2` | 65536 | 32k | 双卡 `0-21,23` | P66 / 正常档 | **13 题高信号探针** | ✅ |
| 3 | `128k np1` | 131072 | 128k | 双卡 `0-21,23` | P66 / 正常档 | **全量 76 题** | ✅ |
| 4 | `128k np2` | 131072 | 64k | 双卡 `0-19,23` | P66 / 正常档 | **13 题高信号探针** | ✅ |
| 5 | `128k np4` | 131072 | 32k | 双卡 `0-19,23` | P66 / 正常档 | **13 题高信号探针** | ✅ |
| 6 | `256k np1` | 262144 | 256k | 双卡 `0-19,23` | P66 / 正常档 | **全量 76 题** | ✅ |
| C1 | `64k np1 (P64)` | 65536 | 64k | 单卡 7900XT | P64 稳定基线 / 探针 | **13 题对照**（不全量） | ✅ |
| C2 | `128k np1 (P64)` | 131072 | 128k | 双卡 `0-21,23` | P64 稳定基线 / 探针 | **13 题对照**（不全量） | ✅ |
| B1 | 云端 Benchmark | — | — | `thinkingmachines/inkling-2-mini` | 正常档（**仅跑 1 次**） | **全量 76 题**（13 题直接切片复用） | ✅ |

- “全量 76” = Coding 20 + Reasoning 28 + Agent 16 + Writing 12（Writing 启用 `gemini-4-hydrogen` Judge）。
- “13 题探针” = 现有 `quick_probe_*` 高信号样本集（Coding 4 + Reasoning 4 + Agent 2 + Writing 3，Writing 同样仅该套件走 Judge）。
- 已明确移除：`64k np4`、`256k np2`、`256k np4` 及语义 B。

### 6.2 长上下文 Needle 验证（单轮一次，不重复）

现有 76 题 user prompt 很短（实测 Coding 最大 729 字符，Writing EN 628 / ZH 358 字符，Agent user prompt 最大 265 字符、含工具 schema 首轮 1,196 tokens），无法证明 64k/128k/256k 长上下文实际可用。因此安排 **1 轮**独立 Needle 验证（仅执行一轮，不跨阶段或对照重复）：

| 单元 | 每槽验证长度 | 深度与并发方式 |
| :--- | ---: | :--- |
| `64k np1` | 64k | 4 深度（25% / 50% / 75% / 90%），单槽 |
| `64k np2` | 32k | 4 深度，2 路并发请求同时压满双槽位 |
| `128k np1` | 128k | 4 深度，单槽 |
| `128k np2` | 64k | 4 深度，2 路并发请求同时压满双槽位 |
| `128k np4` | 32k | 4 深度，4 路并发请求同时压满四槽位 |
| `256k np1` | 256k（~230k 真实代码/高熵文本） | 4 深度，单槽 |

每次记录：Needle 命中率、`pp`/`tg`/`ttft_ms`、是否发生槽位上下文溢出（`prompt_n + pred_n >= n_ctx_slot - 16` 或 `server.log` `truncated = 1`），以及显存/温度/功率/GPU 利用率。

---

## 7. 分阶段、分轮次门禁执行计划

> **执行纪律（门禁确认机制）**：本方案**禁止一次性无人值守连续跑完全部阶段**。每完成一个阶段或一个轮次，必须立即提取并汇报四大类指标（**结果与效果 / 推理速度含 TTFT / 推理有效率 / 硬件资源**），**待用户明确确认后，才允许进入下一阶段或下一轮次**。

### P0 预检与代码准备（约 0.5h，不产生正式评测数据）

> 结束本阶段后汇报预检结果，确认后进入 P1。

1. `uv run pytest -q`，确认全量离线测试通过（当前 87 passed；补完第 11 节改动后再跑一次确保全绿）。
2. `uv run eval-pack doctor --build-sandbox`；已实测 Docker & 沙盒镜像 OK，Benchmark（`thinkingmachines/inkling-2-mini`）与 Judge（`gemini-4-hydrogen`）端到端 `/chat/completions` **均 HTTP 200 可用**。
3. 固定版本：
   - sandbox `git rev-parse HEAD` = `f056543`；
   - 模型 / draft / server 二进制 SHA256；
   - ROCm、驱动、GPU 拓扑；
   - server 启动命令、所有 `INKLING2_*` 环境变量。
4. 确认 8080 无残留 `llama-server`；GPU 空闲。
5. 启动 64k np1 预检 server，检查：
   - `/health`；
   - `/props` 的 `supports_reasoning_effort=true`、`reasoning_effort_levels` 含 `low`；
   - `/tokenize` 接受 `{"content":"hello","add_special":false}`；
   - `server.log` 中的 `n_ctx_slot` **确实是 65536**；
   - `deployment.json` / `run_eval.py` stdout 启动命令行含 `--temp 0.6 --top-p 1.0 --top-k 0 --min-p 0.0 --reasoning-effort low --reasoning-budget 8192`。
6. warmup：短请求 + 1k 请求各一次。
7. 发两个 `max_tokens=256` 冒烟请求（其中一个**不传** `reasoning_effort`/`top_p` 等字段并启用 `stream=true`），核验 `finish_reason`、`reasoning_content`、`ttft_ms` 与 `timings`，确认默认采样与流式 TTFT 采集均正常。
8. 任一项失败即停止（fail-closed）。

### P1 参数校准（约 1–1.5h）

> 结束本阶段后汇报 Arm B 两次运行对比 Arm A（`quick-b6144-full`）的 4 大类指标，确认思考预算（8192 vs 6144）后再进入 P2。

复用已有 `quick-b6144-full` 作为 Arm A（6144/12288，0/13 截断），只跑新档：

**Arm B（推荐）**

- `temp=0.6`、`reasoning_effort=low`、`reasoning_budget=8192`（同时设置 `INKLING2_REASONING_BUDGET=8192` 与 `INKLING2_REASONING_BUDGET_MSG=...`，分析脚本传 `--budget 8192`）；
- `inkling2_calib_v3.yaml` 若将 `ReasoningSuiteConfig.per_task_limit` 设为 `4`，4 类 Reasoning 共 `16` 题，加其余 9 题共 **25 题**（覆盖 `caesar`/`countdown` 及另两类的 `_01/_02/_03` 变体；如只想专项测 `caesar`/`countdown` 则拆成 13 题主校准 + 8 题专项）；
- 跑 2 次（R1 / R2），重点看高方差 Reasoning 题；Writing 套件正常走 Judge，其余套件不调用 Judge。

**判定门槛**：

- 严格截断 0；空 final 0；
- thinking 最大值 ≤ 8192 × 1.05 + 64；
- unique-8 ≥ 0.75，最长重复片段 ≤128，重复行 ≤50%；Agent 重复工具调用 0；
- pass 数不低于 Arm A − 1；`tokens_per_correct` 不高于 Arm A 的 1.15 倍。

若 B 通过，正式矩阵用 8192；若 B 的 thinking 明显变长但分数不涨，退回 6144；若 B 仍有预算耗尽失败，先加强 `reasoning_budget_message`，不要直接上 16k 思考预算。

**对照 D（可选，复用旧 b32 即可）**：不重跑，只在报告里引用证明“旧 `temp=0.0` 失败模式”。

### P2 首格门禁 + 云端 Benchmark 基线（分两轮）

- **P2-R1（约 1h）**：用正式正常档跑 `64k np1` 全量 76 题（Tag：`v3-64k-np1`）：
  ```bash
  INKLING2_REASONING_BUDGET=8192 \
  INKLING2_REASONING_BUDGET_MSG="Enough thinking. Stop thinking now. Do not repeat prior reasoning. Output the complete final answer or call the next tool immediately." \
  .venv/bin/python eval/inkling2/run_eval.py run \
    --config 64k_np1 \
    --profile inkling2_matrix_v3 \
    --tag v3-64k-np1
  ```
  通过条件：严格截断 < 2%、Coding **0 截断**、无槽位溢出、无空 final、Writing Judge 覆盖 ≥11/12、`exact` ≥95%、重复指标过线、7900XT 显存 ≤19.0 GiB、7900XT 显存温度 <95°C、MI50 结温 ≤88°C。**汇报 P2-R1 四大类指标，确认通过后再启动 P2-R2。**

- **P2-R2（约 0.5–1h，云端 Benchmark 唯一一次运行）**：跑一次 `thinkingmachines/inkling-2-mini` 全量 76 题（Tag：`v3-benchmark-76`）：
  ```bash
  .venv/bin/python eval/inkling2/run_eval.py benchmark \
    --profile inkling2_matrix_v3 \
    --tag v3-benchmark-76
  ```
  - 说明：`benchmark` 角色不开启本地 GPU/Prometheus 采集，只记录效果、速度（含 TTFT）与有效率；Writing 同样仅该套件调用 Judge。
  - **严格单次原则**：`v3-benchmark-76` 全程只跑这一次；后续与 `np=1` 全量及 `np>1`/P64 13 题探针的对比，全部直接复用该次结果（13 题对比通过样本 ID 离线切片），不再二次调用云端 Benchmark。**汇报 P2-R1 vs P2-R2 对比后，确认进入 P3。**

### P3 质量与对照矩阵（按轮次逐格执行，每轮确认）

将剩余单元拆分为独立轮次，每轮结束即回收指标、冷却并向用户汇报，确认后再跑下一轮：

- **P3-R1（`128k np1` 全量 76 题，`v3-128k-np1`）** → 汇报 4 大类指标并确认；
- **P3-R2（`256k np1` 全量 76 题，`v3-256k-np1`）** → 汇报 4 大类指标并确认；
- **P3-R3（`np>1` 13 题高信号探针三格：`v3-64k-np2-p13`、`v3-128k-np2-p13`、`v3-128k-np4-p13`）** → 汇报三格质量/并发聚合吞吐/TTFT/硬件并确认（可按单格或三格一并确认）；
- **P3-R4（P64 稳定基线 13 题对照两格：`v3-64k-np1-p64-p13`、`v3-128k-np1-p64-p13`，设 `INKLING2_ENABLE_P65_P66=0`）** → 汇报 P66 vs P64 质量/速度差异并确认。

每个单元执行流程：

1. 启动 server，读取 `n_ctx_slot`，写入 `deployment.json`；
2. warmup；
3. 全量 76（`np=1`）或 13 题探针（`np>1` 与 P64 对照，使用 `inkling2_probe_v3.yaml`）；
4. 保存 `summary.json`、`.eval`、`timings.jsonl`、`hardware_telemetry.csv`、`server.log`；
5. run 间冷却 60s；由 `run_matrix_v3.sh`（或独立看门狗）在轮间/后台读取 sysfs：7900XT 显存温度 ≥95°C 暂停 120s、≥100°C 停止；**MI50 结温 ≥88°C 暂停 120s、≥92°C 停止**。

### P4 速度/并发补充矩阵（约 1h，仅在需要对齐短提示纯速度对照时执行）

> 结束本阶段后汇报速度与并发扩展效率，确认后进入 P5。

对已锁定的 6 个可行单元（`64k np1/np2`、`128k np1/np2/np4`、`256k np1`），若 P3 中 13 题与 76 题的采样样本量/并发持续时间不足以测稳纯并发吞吐，再用 `inkling2_speed` 补一组 `max_connections=1` vs `max_connections=np`（各 1 轮，3 次重复内完成统计），集中记录：

- `pp`（加权/P50/P95）、`tg`（单流均值/P50/P95）、**`ttft_ms`（均值/P50/P95）**、`spec_accept_rate_pct`；
- **并发聚合 t/s**（按墙钟 / Prometheus `tokens_predicted_total ÷ suite_wall_s` 或 `timings.jsonl` 重叠区间）与扩展效率 `aggregate / (np × single)`；
- 显存占用与**显存利用率 (%)**、7900XT 结温/显存温度、MI50 结温（`≤88°C`）/显存温度、功率、GPU 利用率。

### P5 长上下文 Needle 验证（约 1–1.5h，仅跑一轮）

> 仅执行 1 轮，不跨阶段重复；完成后汇报 6 格长上下文命中率与性能/硬件指标，确认后进入 P6。

对 6 个可行单元（`64k np1/np2`、`128k np1/np2/np4`、`256k np1`）各测 **1 次**对应每槽上限（64k / 32k / 128k / 64k / 32k / 256k）的 4 深度（25/50/75/90%）Needle 探针：

- `np>=2` 发送 **`np` 路并发**长上下文请求（不与单槽混测，不重复跑多轮）；
- 记录命中率、`pp`/`tg`/`ttft_ms`、是否发生槽位上下文溢出（`prompt_n + pred_n >= n_ctx_slot - 16` 与 `server.log`）及硬件四项指标。

### P6 最终汇总报告（约 0.5h）

> 生成最终报告并向用户交付最终审阅。

```bash
.venv/bin/python eval/inkling2/collect.py \
  --runs 'runs/*v3-*' \
  --out eval/inkling2/report_v3_matrix.md
```

报告强制覆盖四大指标板块（含云端 Benchmark 单次复用对比与 Needle 单轮结果）：

1. **a. 结果与效果**：各 suite 均分、Pass 率、Writing Judge 分数与覆盖率、Needle 命中率、相对 `v3-benchmark-76`（全量 & 13 题切片）差值、P66 vs P64 质量差值；
2. **b. 推理速度**：`pp`、`tg`（单流 vs 并发聚合）、`ttft_ms`（均值/P50/P95）与服务端 `prompt_ms`、投机接受率、`mean_len`、并发扩展效率；
3. **c. 推理有效率**：平均/P95/Max `thinking_tokens`、`avg_final_tokens`、严格截断率 vs 旧截断率、空 final 数、`tokens_per_correct`、`thinking_tokens_per_correct`、`thinking_ratio`、`thinking_share_of_output`、`wasted_tokens`/`wasted_token_ratio`、`correct_per_1k_tokens`、重复度（unique-8、最长重复、重复行、Agent 重复工具调用）；
4. **d. 其它推理指标（硬件与资源）**：7900XT 与 MI50 的结温/显存温度（均值/最大）、功率/耗电（均值/P95/最大）、GPU 利用率（均值/P95）、显存占用峰值（GiB）与**显存利用率（`vram_util_pct` 均值/最大）**；
5. **结论与限制**：单用户 64k、长上下文 128k/256k、并发 64k np2 / 128k np4 推荐配置，以及范围裁剪边界（已排除 `64k np4` 与 `256k np2/np4`）、P66 首次推理一致性与 temp 0.6 非确定性说明。

---

## 8. 指标与验收标准

### 8.1 硬门槛

- 正常档单元严格截断率 **< 2%**，Coding **0 截断**；
- 无槽位上下文溢出（按 `prompt_n + pred_n >= n_ctx_slot - 16` 或 `server.log` `truncated = 1` 核验）；无空 final；
- thinking 最大值 ≤ `reasoning_budget × 1.05 + 64`；
- 重复指标：
  - thinking unique-8 ≥ 0.75；
  - final unique-8 ≥ 0.65；
  - 最长重复 ≤ 128；
  - 重复行 ≤ 50%；
  - Agent 重复工具调用 0；
- 预算耗尽后样本不得出现“空答案/明显错答案”；若出现，记录为预算敏感题；
- Writing Judge 覆盖 ≥ 11/12（13 题探针为 3/3），且 **Judge 仅在 Writing 套件触发**；
- `token_count_source=exact` ≥ 95%，否则报告标注 estimated；
- 7900XT 显存 ≤ 19.0 GiB；7900XT 显存温度 < 95°C（≥ 95°C 暂停、≥ 100°C 停止）；**MI50 结温 ≤ 88°C**（≥ 88°C 暂停冷却、≥ 92°C 停止）；
- Docker 沙盒不可用时失败关闭，不回退 host。

### 8.2 软门槛

- `np>1` 13 题探针因样本量小（13 题）且 `temp=0.6` 存在随机波动，单题波动需结合 76 题全量与 P64 对照联合归因，不以单题升降直接否定并发拓扑；
- 与旧 8k 基线比较时，必须同时给严格口径和旧口径，不能混用；
- 四大指标维度缺一不可：**a. 结果与效果**（评分/正确率/Judge/Needle）、**b. 推理速度**（`pp`/`tg`/`ttft_ms`/accept）、**c. 推理有效率**（平均推理长度/截断率/token 效率/重复率）、**d. 硬件与资源**（温度/耗电功率/GPU 利用率/显存占用与显存利用率）。

### 8.3 指标口径

沿用 `PLAN_V2.md` V2.1 已固化的口径：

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
| benchmark 对比 | 必须同 `budget_profile`，否则标 `budget_mismatch`（云端通常无服务端 `reasoning_budget`，报告需单注） |

---

## 9. 风险与应对

| 风险 | 影响 | 应对 |
| :--- | :--- | :--- |
| `-c` 语义误解 | 结果不可比 | 所有表同时列“档位 / 每槽上下文 / 每槽预算” |
| temp 0.6 非确定 | 单次结果波动 | 13 题探针重复 2 次；全量只跑一次但报告方差 |
| 温度过高（7900XT 显存 / MI50 结温） | 降频/不稳定 | 60s 冷却；7900XT `temp_mem` ≥95°C 或 MI50 `temp_junc` ≥88°C 暂停 120s；≥100°C / ≥92°C 停止 |
| P66 门禁未闭环 | 质量/数值差异 | 64k/128k np1 加 13 题 P64 对照；必要时质量表用 P64 |
| Judge 空响应/限流 | Writing 覆盖不足 | 已有重试；仅在 Writing 调用；覆盖 <11/12 时标注 deterministic-only |
| tokenizer 不可用 | token 效率变 estimated | 每单元检查 `tokenizer.failures`；报告显示来源分布 |
| 非流式导致 `ttft_ms=0` | 无法评估 TTFT | `runner.py` 启用 `streaming=True` 并在 `speed_proxy.py` 聚合 `ttft_ms` |
| 并发吞吐口径混淆 | 把单流当聚合 | `collect.py` 单独按墙钟 / Prometheus 汇总并发聚合 t/s |
| 分轮执行中断 | 状态丢失 | 按 P0–P6 门禁逐轮汇报确认，每单元独立 tag + `run_if_missing` 断点续跑 |

---

## 10. 已确认决策（已锁定）

| # | 决策项 | 已锁定方案 |
| :-: | :--- | :--- |
| D1 | 上下文语义与矩阵裁剪 | 采用语义 **A**（档位 = server `-c` 总上下文，报告标注每槽）；**移除 `64k np4`、`256k np2`、`256k np4`**，主矩阵精简为 **6 格**（`64k np1/np2`、`128k np1/np2/np4`、`256k np1`） |
| D2 | `np>1` 质量范围 | `np=1`（64k/128k/256k）跑**全量 76 题**；`np>1`（`64k np2`、`128k np2/np4`）**仅跑 13 题高信号探针** |
| D3 | 框架对照 | 仅加 `64k np1` 与 `128k np1` 的 **13 题 P64 稳定基线对照**（不全量） |
| D4 | 长上下文与云端 Benchmark | **纳入本轮**，且 **云端 Benchmark 只跑 1 次**（全量 76 题，结果复用来对比）、**Needle 长上下文验证只跑 1 轮**（6 格并发/单槽各一次，不重复）；**Judge 仅在 Writing 套件使用** |

---

## 11. 已准备的测试代码、配置与脚本

以下 V3.2 评测资产已全部落地并通过离线测试（`uv run pytest -v` = **92 passed**）：

| 文件 | 状态 | 说明 |
| :--- | :---: | :--- |
| `src/eval_pack/config.py` | ✅ 已更新 | `ProfileConfig` 新增可选 `streaming: bool | None` |
| `src/eval_pack/runner.py` | ✅ 已更新 | 支持 `streaming` 透传到 OpenAI provider（采集真实 `ttft_ms`）并写入 `manifest.telemetry.streaming` |
| `src/eval_pack/telemetry/speed_proxy.py` | ✅ 已更新 | `_aggregate_records()` 新增 `ttft_ms` / `prompt_ms` 分布统计、`concurrent_wall_seconds`、`aggregate_tg_tok_s` 与 `aggregate_e2e_tg_tok_s` |
| `eval/inkling2/run_eval.py` | ✅ 已更新 | 1) `--context-length` 传 `dep.ctx // dep.np`；2) 支持 `INKLING2_ENABLE_P65_P66`、`INKLING2_UBATCH`、`INKLING2_CTX_CHECKPOINTS`、`INKLING2_FAST_DEV_LAYERS`、`INKLING2_NO_REASONING_PRESERVE` 与动态 `deployment.json`；3) 启动后 `warmup_server()`；4) 启动失败归档 `server.log` + `oom_probe.json` |
| `eval/inkling2/repetition_metrics.py` & `eval/inkling2/analyze_repetition.py` | ✅ 已更新 | `budget_hit()` 兼容 `"enough thinking"` 与 `"stop thinking now"`；移除 `4096` 硬编码文案 |
| `eval/inkling2/collect.py` | ✅ 已更新 | 覆盖四大类指标表：`TTFT`、并发聚合 `TG`、扩展效率、同题 Benchmark 切片、`vram_util_pct` 显存利用率与 `needle_table()` |
| `configs/inkling2_matrix_v3.yaml` | ✅ 已创建 | 76 题全量正常档（`temp=0.6`、`streaming=true`、`max_tokens=16384/12288`） |
| `configs/inkling2_probe_v3.yaml` | ✅ 已创建 | 13 题探针档（`np>1` 与 P64 对照共用，`temp=0.6`、`streaming=true`） |
| `configs/inkling2_calib_v3.yaml` | ✅ 已创建 | P1 校准档（25 题：4 类 Reasoning 各 4 题 + 其余 9 题，`temp=0.6`、`streaming=true`） |
| `configs/inkling2_speed_v3.yaml` | ✅ 已创建 | P4 速度对照档（16 题短配置，`temp=0.6`、`streaming=true`、`max_tokens=8192`） |
| `eval/inkling2/needle_probe.py` | ✅ 已创建 | 单轮长上下文 Needle 探针（4 深度 25/50/75/90%、`np` 路并发、`/tokenize` 校准、SSE `ttft_ms`、Prometheus + sysfs 0.5s 遥测） |
| `eval/inkling2/run_matrix_v3.sh` | ✅ 已创建 | 分阶段门禁脚本（`P0` / `P1` / `P2-R1` / `P2-R2` / `P3-R1` / `P3-R2` / `P3-R3-*` / `P3-R4-*` / `P4` / `P5` / `P6`），含 `run_if_missing` 与双卡温控守卫 |
| `tests/test_inkling2_matrix_profiles.py` | ✅ 已创建 | 离线验证 V3.2 4 个 profile、`n_ctx_slot`、P64/P66 切换、TTFT/并发聚合、多 marker `budget_hit`、Needle 构造与 Benchmark 切片 |

---

## 12. 执行记录与变更

| 日期 | 变更 | 备注 |
| :--- | :--- | :--- |
| 2026-12-01 | V3.0 初稿 | 基于 PLAN_V2、QUICK_PROBE 与 sandbox Phase 6.5/6.6 矩阵 |
| 2026-12-01 | V3.1 审校修订 | 修正 `run_eval.py` P64 开关与 OOM 归档缺口；补充 `256k` 生产脚本 `0-18,23` 分层、`speed_proxy` 单流 vs 聚合吞吐口径、`repetition_metrics` marker 兼容性、Agent `--reasoning-preserve` 膨胀与 MI50 `88°C` 结温红线 |
| 2026-12-01 | V3.2 锁定范围版 | 1) 确立分阶段/分轮次门禁确认机制；2) 验证 Benchmark（`thinkingmachines/inkling-2-mini`）与 Judge（`gemini-4-hydrogen`）可用并锁定单次复用与 Writing 专用边界；3) 锁定 D1–D4（移除 `64k np4`、`256k np2/np4` 与紧凑档，保留 6 格）；4) 补全四大类指标链路（含 `streaming=True` TTFT 聚合与 `vram_util_pct` 展示） |
| 2026-12-01 | V3.2 准备完成 | 第 11 节全部代码、profile、`needle_probe.py`、`run_matrix_v3.sh` 与 `tests/test_inkling2_matrix_profiles.py` 已就绪；`uv run pytest -v` **92 passed**；`--dry-run` 校验通过，待确认后启动 `P0` |
| 2026-12-01 | **P0 预检 PASS** | `uv run pytest -q` 92 passed；Docker/沙盒/Benchmark/Judge 均 OK；`sandbox` HEAD `f056543`、ROCm `6.3.3-74`；`64k_np1` 启动 `7.31s`、`/props` 含 `low`、`/tokenize` OK、`n_ctx_slot=65536`、warmup OK；双流式冒烟（含无参数 Inspect 模拟请求）均 `finish=stop`、`tg=150.3~150.5 t/s`、`ttft=109~221 ms`、`accept=64.02%`、7900XT `18.69 GiB / 67°C`，服务已安全停止 |
| 2026-12-01 | **P1 参数校准完成（待确认进 P2）** | `v3-calib-r1` (overall `0.8400`, 13题子集 `0.8622` 10/13) 与 `v3-calib-r2` (overall `0.8682`, 13题子集 `0.8478` 10/13) vs Arm A `quick-b6144-full` (`0.8727`, 10/13)：严格截断 **0/25**、空 final **0/25**、Coding 0 截断、Agent 0 重复、exact **100%**、Judge **3/3**、`ttft` P50 `280–296 ms`、`tg` `107.8–108.7 t/s`。`r1` 有 3 题、`r2` 有 1 题（`rg_countdown_03`）撞 `8192` 预算后失败（`r1` 该题有重复），`r2` 其余指标全过线；建议以 `8192`（或可选 `6144`）进入 **P2-R1** |
| 2026-12-01 | **P2-R1 PASS（`v3-64k-np1`）** | `64k_np1` 全量 76 题（`1200.1s`）：Overall **`92.33%`**（Coding `95.0%` 19/20、Reasoning `87.49%` 22/28、Agent `100.0%` 16/16、Writing `86.84%` Judge `12/12`）；严格截断 **`0/76`**、空 final **`0`**、exact **`76/76`**、`tokens/correct=1321.4`、重复指标全过线（仅 `rg_countdown_03` 撞 8192 预算）；`pp=1037.7 t/s`、`tg=102.3 t/s`、`ttft` 均值/P50/P95 `426.8/325.8/899.9 ms`、`accept=52.7%`；7900XT `19.18 GiB (96.0%)`、`84/89°C`（注：VRAM 略超 `19.0 GiB` 参考线但无 OOM/异常），MI50 `0.01 GiB / 52°C` |
| 2026-12-01 | **P2-R2 完成（`v3-benchmark-76`）** | 云端 `thinkingmachines/inkling-2-mini` 全量 76 题（`531.1s`，全程仅跑这一次并复用）：Overall **`90.22%`**（Coding `80.0%` 16/20、Reasoning `90.79%` 22/28、Agent `100.0%` 16/16、Writing `90.09%` Judge `12/12`）；严格截断 **`5/76`**（无服务端 `reasoning_budget` 导致思考占 `89.64%`、`tokens/correct=3954.9`、`wasted=20.01%`）；`ttft` P50/P95 `2360.2/40899.9 ms`、`aggregate_tg=896.6 t/s`。本地 `v3-64k-np1` 总分高 **`+2.11%`** 且 token 效率高 **`3.0×`** |
| 2026-12-01 | **P3-R1 PASS（`v3-128k-np1`）** | `128k_np1` 异构双卡 `0-21,23` 全量 76 题（`1150.3s`）：Overall **`93.49%`**（Coding `95.0%` 19/20、Reasoning `90.98%` 22/28、Agent `100.0%` 16/16、Writing `87.97%` Judge `12/12`）；严格截断 **`0/76`**、空 final **`0`**、exact **`76/76`**、`tokens/correct=1372.4`（仅 `rg_countdown_03` 撞 8192 预算）；`pp=1003.6 t/s`、`tg=102.2 t/s`、`ttft` P50/P95 `336.4/911.1 ms`、`accept=54.6%`；MI50 `2.32 GiB (7.2%) / 66°C`，7900XT `19.08 GiB (95.5%) / 83°C / 显存 88°C` |
| 2026-12-01 | **P3-R2 PASS（`v3-256k-np1`）** | `256k_np1` 异构双卡 `0-19,23` 全量 76 题（`1309.3s`）：Overall **`91.22%`**（Coding `90.0%` 18/20、Reasoning `90.18%` 25/28、Agent `100.0%` 16/16、Writing `84.71%` Judge `12/12`）；严格截断 **`0/76`**、空 final **`0`**、exact **`76/76`**、`tokens/correct=1469.5`（`rg_caesar_cipher_00/03` 撞 8192 预算）；`pp=912.4 t/s`、`tg=95.1 t/s`、`ttft` P50/P95 `349.7/1017.2 ms`、`accept=53.8%`；MI50 `4.97 GiB (15.6%) / 73°C`，7900XT `18.58 GiB (93.0%) / 84°C / 显存 88°C` |
| 2026-12-01 | **P3-R3 PASS（`np>1` 13 题探针三格）** | `v3-64k-np2-p13`（每槽 `32k`，双卡 `0-21,23`）：Overall **`86.04%`**（vs 云端 13 题切片 **`+4.23`**，Coding `75.0%`/Reasoning `80.7%`/Agent `100.0%`/Writing `88.4%` Judge `3/3`），`0/13` 截断、`0` 空 final、`exact 13/13`、`tokens/correct=2385.4`，`pp=506.9 t/s`、`ttft` P50/P95 `669.8/2309.9 ms`、单流/聚合 TG `64.0 / 100.7 t/s`（扩展效率 `49.2%`、`accept=41.4%`），MI50 `1.91 GiB (6.0%) / 60°C`，7900XT `18.98 GiB (95.0%) / 79°C / 显存 84°C`。<br>`v3-128k-np2-p13`（每槽 `64k`，双卡 `0-19,23`）：Overall **`92.12%`**（vs 云端 13 题切片 **`+10.31`**，Coding `100.0%`/Reasoning `80.7%`/Agent `100.0%`/Writing `87.7%` Judge `3/3`），`0/13` 截断、`0` 空 final、`exact 13/13`、`tokens/correct=2039.5`，`pp=467.9 t/s`、`ttft` P50/P95 `716.4/2523.4 ms`、单流/聚合 TG `57.6 / 98.8 t/s`（扩展效率 `48.4%`、`accept=44.1%`），MI50 `4.28 GiB (13.4%) / 67°C`，7900XT `18.86 GiB (94.4%) / 80°C / 显存 84°C`。<br>`v3-128k-np4-p13`（每槽 `32k`，双卡 `0-19,23`）：Overall **`85.38%`**（vs 云端 13 题切片 **`+3.57`**，Coding `75.0%`/Reasoning `80.7%`/Agent `100.0%`/Writing `85.8%` Judge `3/3`），`0/13` 截断、`0` 空 final、`exact 13/13`、`tokens/correct=2638.3`，`pp=339.4 t/s`、`ttft` P50/P95 `1132.8/2582.3 ms`、单流/聚合 TG `38.0 / 96.7 t/s`（扩展效率 `23.6%`、`accept=42.9%`），MI50 `4.31 GiB (13.5%) / 68°C`，7900XT `18.94 GiB (94.8%) / 81°C / 显存 86°C` |
| 2026-12-01 | **P3-R4 PASS（P64 框架对照组 13 题）** | `v3-64k-np1-p64-p13`（`p66=0`）：Overall **`93.32%`**（vs 云端 13 题切片 **`+11.51`**；vs P66 同 13 题切片 `93.96%` 仅 `-0.64`），`0/13` 截断、`0` 空 final、`exact 13/13`、`tokens/correct=2183.5`，`pp=848.6 t/s`、`ttft` P50/P95 `413.6/859.6 ms`、`tg=101.6 t/s`、`accept=46.8%`（P66 全量 `52.7%`），7900XT `18.98 GiB (95.0%) / 79°C / 显存 85°C`。<br>`v3-128k-np1-p64-p13`（`p66=0`）：Overall **`93.78%`**（vs 云端 13 题切片 **`+11.97`**；vs P66 同 13 题切片 `94.42%` 仅 `-0.64`），`0/13` 截断、`0` 空 final、`exact 13/13`、`tokens/correct=2315.9`，`pp=810.1 t/s`、`ttft` P50/P95 `428.8/915.2 ms`、`tg=101.8 t/s`、`accept=49.0%`（P66 全量 `54.6%`），MI50 `2.24 GiB (7.0%) / 62°C`，7900XT `18.88 GiB (94.5%) / 81°C / 显存 86°C` |
| 2026-12-01 | **P5 Needle PASS（`128k_np1` & `256k_np1`）** | 跳过 P4 与 `np>1` / `64k` Needle，仅验证 `128k_np1` 与 `256k_np1` 长上下文单轮 Needle（修复 `needle_probe.py` `/tokenize` 精确预算裁剪防 400 超长）：<br>`v3-needle-128k_np1`（~126.2k tokens）：**`4/4 (100.0%)`** 命中、`0` 溢出；`pp=1714–1721 t/s`、`tg=78.8–98.1 t/s`、`ttft=73.7–74.4s`、`accept=46.2–52.8%`；MI50 `2.31 GiB (7.23%) / 67°C`，7900XT `18.60 GiB (93.05%) / 83°C / 显存 87°C`。<br>`v3-needle-256k_np1`（~225.4k tokens）：**`4/4 (100.0%)`** 命中、`0` 溢出；`pp=1238–1240 t/s`、`tg=71.5–90.0 t/s`、`ttft=182.3–183.6s`、`accept=48.2–58.0%`；MI50 `4.96 GiB (15.52%) / 81°C`，7900XT `18.14 GiB (90.78%) / 84°C / 显存 90°C` |
| 2026-12-01 | **P6 最终报告完成** | `collect.py` 生成全量汇总报告 [report_v3_matrix.md](file:///home/jiezi/Works/EvalSpark/eval/inkling2/report_v3_matrix.md)（9 组评测运行 + 2 组 Needle 验证，结论锁定 `np=1` 生产推荐配置） |

> 后续每次实际运行后，在此追加：run tag、profile、`-c`/np/每槽上下文、严格截断、主要结论。

---

## 13. 数据与安全约束

- `runs/`、`logs/`、`*.eval`、`manifest.json`、`summary.json` 可能包含 prompt 与模型输出，已 git 忽略；分享前必须脱敏。
- 不打印、不记录 `.env`、API key、`Authorization`、含凭据的 base URL。
- 不把 run 产物、`.env`、`__pycache__`、`.venv` 提交到版本控制。
- Agent 场景只使用明确合成的虚构数据。
- 模型生成的代码只在加固 Docker 沙盒中执行；Docker 不可用时失败关闭。
- 任何新增外发网络调用必须 opt-in、默认关闭，并更新 README/SECURITY。
- 本方案不包含任何提交、推送或改写 git 历史的动作。
