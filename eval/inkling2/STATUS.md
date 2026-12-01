# Inkling-2-Mini × EvalSpark 评测暂停状态

> 暂停时间：2026-11-30 22:24（本地）
> 状态：已手动停止所有评测进程与 llama-server，8080 端口已释放。
> 已完成结果和原始日志均保留在 `runs/`，未删除。

## 1. 已完成

### `q-64k-np1`：64k / np=1 / 单卡 7900XT（全量 76 题）

- 结果目录：`runs/20261130_131751_q-64k-np1`
- 汇总报告：`eval/inkling2/report_64k.md`
- Overall：**79.14%**，Pass：**76.3%**
- 截断率：**19.7%**（Coding 7/20，Writing 4/12）
- 写作 Judge 覆盖：**8/12（67%）**，已调用 judge 的题均分 **0.83**

| 维度 | 均分 | Pass | 截断 |
| :--- | ---: | ---: | ---: |
| Coding | 60.0% | 60.0% | 7/20 |
| Reasoning | 80.4% | 78.6% | 4/28 |
| Agent | 100.0% | 100.0% | 0/16 |
| Writing（Judge） | 76.1% | 66.7% | 4/12 |

速度与硬件：

- PP 加权 `1055.4 t/s`，TG 加权 `122.5 t/s`，TG P50/P95 `118.5 / 161.6`，投机接受率 `61.0%`
- MI50：`0.01 GiB`、`51.1/52 °C`、`21.8/22 W`、`0/0%`（完全空闲，验证 64k 单卡零跳）
- 7900XT：`18.94 GiB`、结温 `76.4/83 °C`、显存温度最大 `90 °C`、功率 `252.6/365 W`、利用率 `86.6/98%`

## 2. 部分完成（未生成 summary.json）

### `q-128k-np1`：128k / np=1 / 双卡 `0-21,23`

- 结果目录：`runs/20261130_135417_q-128k-np1`
- 已保留：`timings.jsonl`、`hardware_telemetry.csv`、`inspect_logs/*.eval`
- 已完成的 suite：
  - Coding：**40.0%**，截断 **10/20**
  - Reasoning：**73.13%**，6/28 请求达到 8192 token
  - Agent：刚启动即暂停，未形成可汇总结果
  - Writing：未开始
- 该目录没有 `summary.json`，下次 `run_all.sh` 会因 `run_if_missing` 检测不到 summary 而自动重跑 128k。

128k 运行中硬件峰值：

| GPU | 峰值显存 | 结温最大 | 显存温度最大 | 功率均值/最大 | 利用率均值/P95 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| MI50 32GB | `2.34 GiB` | `70 °C` | `61 °C` | `47.4 / 151 W` | `70.9 / 99%` |
| 7900XT 20GB | `18.81 GiB` | `83 °C` | `90 °C` | `264.9 / 333 W` | `91.7 / 98%` |

## 3. 未开始

- 256k / np=1 全量质量
- 云端 benchmark `thinkingmachines/inkling-2-mini` 全量
- 64k np1 双卡对照
- 64k / 128k 的 np=2 / np=4 速度与硬件矩阵
- 256k np=2 / np=4 OOM 复现
- 16k 预算敏感性（Coding + Writing）
- 可选的 64k/128k np4 全量质量复核
- 最终汇总 `eval/inkling2/report.md`

## 4. 如何继续

直接重新运行总编排脚本，已完成的 `q-64k-np1` 会自动跳过：

```bash
cd ~/Works/EvalSpark
bash eval/inkling2/run_all.sh
```

默认会依次执行：

1. 重跑 128k / np1 全量
2. 256k / np1 全量
3. 云端 benchmark 全量
4. 64k 双卡 np1 对照
5. 64k / 128k np2 / np4 速度矩阵
6. 256k np2 / np4 OOM 复现
7. 汇总 `eval/inkling2/report.md`

需要额外敏感性/复核时：

```bash
# 追加 16k 预算敏感性（Coding + Writing）
WITH_16K_BUDGET=1 bash eval/inkling2/run_all.sh

# 追加 64k/128k np4 全量质量复核
WITH_NP4_QUALITY=1 bash eval/inkling2/run_all.sh
```

## 5. 环境状态

- `~/Works/EvalSpark/.env` 已修复 OpenRouter benchmark base URL 与 Key 前缀；`eval-pack doctor` 全部 OK。
- EvalSpark 代码已修复：
  - thinking judge 的 512 token 预算问题（改为 3072，并兼容 `reasoning_content`）
  - 未知本地模型被 Inspect 误判为 frontier 模型（注册中性 family + `--context-length`）
  - profile 新增可选 `seed` 并传入 `GenerateConfig`
- 新增评测资产：`configs/inkling2_*.yaml`、`eval/inkling2/{PLAN,run_eval,run_all,collect}.*`
- 当前无 llama-server、无 eval-pack、无 run_all.sh 进程；8080 已释放。
- 64k 单卡复现时必须确保 `HIP_VISIBLE_DEVICES=1`；`run_eval.py` 已固定该拓扑。
