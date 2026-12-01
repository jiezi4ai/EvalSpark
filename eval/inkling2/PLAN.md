# Inkling-2-Mini × EvalSpark 评测方案

> 目标：在 `~/Works/EvalSpark` 上评测 `sandbox/inkling-2-mini-deployment` 最新代码部署的
> Inkling-2-Mini，覆盖 64k / 128k / 256k 在异构双卡（MI50 32GB + RX 7900 XT 20GB）上
> `np=1/2/4` 的最优配置；对比云端 benchmark 模型；写作题使用独立 judge；同时采集
> 推理速度（pp / tg / 投机接受率）与硬件遥测（温度 / 功率 / GPU 利用率 / 显存）。

## 1. 部署配置确认（源码 + 实测矩阵）

依据：

- `sandbox/inkling-2-mini-deployment` 最新提交 `575b292`（矩阵脚本 `86956eb`，引擎 `e88d4ba`）。
- `docs/Inkling-2-Mini_Dual-AMD-Lab_阶段六Phase6.5_6.6_64k_128k_256k_并发矩阵实测报告_2026-11-30.md`
- 生产脚本 `scripts/production/inkling2-dual-fp4q8-{64k,128k,256k}.sh`
- 矩阵脚本 `scripts/benchmarks/phase7/p66_verify_and_bench.sh`

固定栈：

- 主模型：`Inkling-2-Mini-lbf16-NativeFP4-Q8.gguf`（17.57 GB）
- 草稿模型：`dflash2-Inkling-2-Mini-Q8_0.gguf`（537.7 MB）
- KV：Global `K8V4` + 40 层 SWA `Q8_0`（`INKLING2_SWA_KV_Q8=1`）
- 投机：`ngram-mod(12) + draft-dflash2`，`n_max=7`，`n_ubatch=64`，`probabilistic`
- Phase 6.5/6.6 全栈：`FWHT_DPP=1`、`FUSE_V2=1`、`MOE_F16=16`、`MOE_SITU_MAX_B=15`、
  `FA_GQA3_REG_MAX_Q=16`、`NP_SYNC_DRAFT=1`、`NP_MAX_VERIFY_TOKENS=32`、RLS/compete/ckpt 开关
- 采样：`temperature=0`、`top_k=1`（EvalSpark 侧），服务端默认 `temp=1/top_k=0` 会被请求覆盖

| 上下文 | np | 拓扑（7900XT 承载层） | `-ub` | ckpt | 实测 tg (t/s) | 结论 |
| :-: | :-: | :--- | :-: | :-: | ---: | :--- |
| 64k | 1 | **单卡 7900XT，零 PCIe 跳** | 1024 | 2 | **132.47** | 单用户 64k 最优；MI50 空闲（0.01 GiB / 20 W） |
| 64k | 1 | 双卡 `0-21,23` | 1024 | 2 | 128.55 | 比单卡慢约 3%，仅作对照 |
| 64k | 2 | 双卡 `0-21,23` | 512 | 1 | 94.15 聚合 / 49.77 单流 | 单流优先 |
| 64k | 4 | 双卡 `0-20,23` | 512 | 1 | **111.97 聚合 / 30.18 单流** | 多用户吞吐最优；VRAM 约 19.00 GiB 临界 |
| 128k | 1 | 双卡 `0-21,23` | 1024 | 2 | **121.59** | 单用户最优 |
| 128k | 2 | 双卡 `0-19,23` | 512 | 1 | 81.11 / 41.13 | 单流优先 |
| 128k | 4 | 双卡 `0-19,23` | 512 | 1 | **104.51 / 27.58** | 多用户吞吐最优 |
| 256k | 1 | 双卡 `0-19,23` | 1024 | 2 | **101.01** | 单用户最优 |
| 256k | 2/4 | — | 512 | 1 | **OOM** | `graph_reserve` 在 ROCm1 申请 5.43 GiB 计算缓冲失败 |

> 重要区分：生产脚本默认 `INKLING2_ENABLE_P65_P66=0`（Phase 6.4 稳定基线）；上表是
> `P66=1` 全栈的实测最优值。本评测使用全栈配置，以对齐全项目“最新代码下的最优配置”。
>
> 64k 单卡必须显式 `HIP_VISIBLE_DEVICES=1`；若沿用 `.env` 的 `HIP_VISIBLE_DEVICES=0,1`
> 或 `INKLING2_64K_SINGLE_GPU=0`，脚本会退化为双卡，无法复现 132 t/s。
>
> 256k `np>=2` 在最新矩阵中仍 OOM；生产脚本的 `0-18,23` 自动分层未在矩阵中验证，
> 本评测按“不可行”记录，不把 OOM 当作质量失败。

## 2. 评测题库与判分

EvalSpark `fast30` 全量 76 题：

| 维度 | 题数 | 判分方式 |
| :--- | ---: | :--- |
| Coding | 20 | Docker `--network=none` 隔离 pytest；AST 变异题；确定性 PASS/FAIL |
| Reasoning | 28 | `reasoning-gym` 7 类程序化题，自定义 seed，程序化 verifier |
| Agent / Tool Use | 16 | 有状态 SQLite/KV 沙盒；工具调用轨迹与副作用断言 |
| Writing | 12（中 6 + 英 6） | 独立 judge（`gemini-4-hydrogen`）rubric 0–10 + 确定性约束/Slop/多样性 |

写作最终分：`0.55 × judge + 0.25 × constraints + 0.12 × anti_slop + 0.08 × diversity`。
当 judge 不可用或输出为空时自动降级为纯确定性指标，并在 `metadata.judge_mode` 标记。
本次已修复 thinking judge 的 `max_tokens=512` 被推理耗尽的问题（改为 3072，并兼容
`reasoning_content`），确保写作题实际走 judge。

思考模型配置：`max_tokens=8192`、`timeout=300s`、`temperature=0`、`seed=42`。
EvalSpark 会为本地 OpenAI 兼容端点注册中性 `family`，避免 Inspect 把未知模型名误判为
frontier 模型而丢弃 `temperature` / 改写 `max_tokens`。

Benchmark 模型：`.env` 中的 `thinkingmachines/inkling-2-mini`（OpenRouter，云端参照）。
只比较任务结果与生成速度，不比较本地硬件指标。

## 3. 速度与硬件指标

每次 target 运行同时开启：

1. **Speed proxy**（`eval-pack --track-speed`）：拦截 OpenAI 请求，读取 llama-server
   `timings`，记录每请求 `prompt_n/prompt_ms/pp`、`predicted_n/predicted_ms/tg`、
   `draft_n/draft_n_accepted`、TTFT、cache 命中；输出 `timings.jsonl` 与聚合统计。
2. **Prometheus `/metrics`**：`llamacpp:prompt_tokens_total`、
   `tokens_predicted_total`、`spec_decode_*`、`n_decode_total`，做整轮/分维度交叉校验。
3. **AMD sysfs 遥测**（`--monitor-gpu --gpu-poll-interval 0.5`）：温度（edge/junction/memory）、
   功率、`gpu_busy_percent`、VRAM used/total、sclk、fan；输出 `hardware_telemetry.csv`
   与按 suite 聚合的 `summary.json.hardware_telemetry`。

报告指标：pp 加权/均值/P50/P95、tg 加权/均值/P50/P95、spec accept、每 suite 分解；
GPU 峰值显存、结温/显存温度、功率均值/最大、利用率均值/P95。

## 4. 运行矩阵

质量（`inkling2_eval`，76 题，`max_connections=np`）：

1. `64k_np1`：单卡 7900XT（单用户最优）
2. `128k_np1`：双卡 `0-21,23`
3. `256k_np1`：双卡 `0-19,23`
4. `benchmark`：云端 `thinkingmachines/inkling-2-mini`

速度/硬件矩阵（`inkling2_speed`，17 题，控制单轮时长）：

5. `64k_np2`、`64k_np4`
6. `128k_np2`、`128k_np4`
7. `256k_np2`、`256k_np4`（预期 OOM，记录启动日志与失败阶段）

可选质量复核（时间允许时）：

8. `64k_np4`、`128k_np4` 全量 76 题，验证合批对正确率的影响。
9. `64k_np1` + `max_tokens=16384` 仅跑 Coding + Writing（32 题），量化 8k 预算截断的影响。

## 5. 复现命令

```bash
cd ~/Works/EvalSpark

# 质量
.venv/bin/python eval/inkling2/run_eval.py run --config 64k_np1  --profile inkling2_eval --tag q-64k-np1
.venv/bin/python eval/inkling2/run_eval.py run --config 128k_np1 --profile inkling2_eval --tag q-128k-np1
.venv/bin/python eval/inkling2/run_eval.py run --config 256k_np1 --profile inkling2_eval --tag q-256k-np1
.venv/bin/python eval/inkling2/run_eval.py benchmark --profile inkling2_eval --tag q-benchmark

# 速度/硬件矩阵
.venv/bin/python eval/inkling2/run_eval.py run --config 64k_np2 --profile inkling2_speed --tag s-64k-np2
.venv/bin/python eval/inkling2/run_eval.py run --config 64k_np4 --profile inkling2_speed --tag s-64k-np4
.venv/bin/python eval/inkling2/run_eval.py run --config 128k_np2 --profile inkling2_speed --tag s-128k-np2
.venv/bin/python eval/inkling2/run_eval.py run --config 128k_np4 --profile inkling2_speed --tag s-128k-np4
.venv/bin/python eval/inkling2/run_eval.py run --config 256k_np2 --profile inkling2_speed --tag s-256k-np2
.venv/bin/python eval/inkling2/run_eval.py run --config 256k_np4 --profile inkling2_speed --tag s-256k-np4

# 汇总
.venv/bin/python eval/inkling2/collect.py --runs 'runs/*q-*' 'runs/*s-*' --out eval/inkling2/report.md
```

单个 run 产物：`summary.json`（质量 + 速度 + 硬件）、`timings.jsonl`（逐请求）、
`hardware_telemetry.csv`（0.5 s 采样）、`server.log`、`deployment.json`、`report.md`。

## 6. 口径与注意事项

- **质量与拓扑解耦**：模型权重不变，`np` 主要影响吞吐/显存；质量主表取各上下文 `np=1`
  最优拓扑。`np=2/4` 用短矩阵验证速度与硬件，避免 10 套全量题库造成数小时重复。
- **t=0 与 t=1**：本评测统一 `temperature=0`（贪婪），对齐全项目矩阵的 t=0 口径；
  t=1 交互态吞吐通常低 3–15%，不作为本次主结论。
- **并发聚合**：EvalSpark 的 speed proxy 记录的是服务端 timings；并发场景同时看
  “聚合 tg”和“单流 tg”，不能只看聚合。
- **功率采样**：MI50 使用 `power1_input`，7900XT 使用 `power1_average`；1 Hz 会混叠短时尖峰，
  EvalSpark 使用 0.5 s 采样，报告中同时给均值/P95/最大。
- **裁判成本/稳定性**：judge 为云端模型；若单题 judge 返回空，自动降级并标记，
  汇总时统计 `judge_mode=llm_judge_plus_deterministic` 覆盖率。
- **256k 多槽位**：OOM 属于部署约束，不进入质量均分；报告中单列失败原因。
