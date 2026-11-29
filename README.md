# Qwen3.8-27B 推测解码实验

<img src="report/unified_framework/figures/icon.svg" width="58" alt="推测解码实验图标">

在单张 NVIDIA B200 上，用 vLLM 0.34.0 跑 Qwen3.8-27B-FP8。实验比较四种解码设置在同样请求下的吞吐、延迟和草稿接受率。

## 快速开始

从仓库根目录运行。下面两条命令可以在没有 GPU 的机器上查看配置和启动参数。

```bash
python src/unified_framework.py profiles
python src/unified_framework.py serve --method dflash --print-command
```

实际启动需要 B200、vLLM 和模型权重。服务命令里的 `--model`、`--draft-model` 与 `--vllm` 可替换成本机路径。[下载权重和复跑命令](report/unified_framework/README.md)

## 实测

| 方法 | 发布设置 |
|---|---|
| Normal | 自回归解码基线 |
| Native MTP | 按活动 batch size 选 K。1 至 4 用 K=6，5 至 32 用 K=5 |
| DSpark | K=8，草稿端 FP8 per-tensor，Triton Attention |
| DFlash 2 | K=7，独立草稿模型在线量化为 MXFP8，FlashAttention 4 |

Spec-Bench 和 SPEED-Bench 使用公开文本提示，BurstGPT v2.0 回放请求长度和到达间隔。每个公开负载配对测三轮，Normal 是同卡基线。

![Spec-Bench 留出集上四种方法的吞吐倍率](report/unified_framework/figures/spec-bench-throughput.png)

[各负载结果、延迟和量化对照](report/unified_framework/results.md) · [发布配置](config/unified_framework.json) · [EAGLE-4 与自适应 Suffix 单卡实测](report/unified_framework/eagle4_suffix.md)

## 目录

| 路径 | 内容 |
|---|---|
| [src/](src/) | 统一 CLI、负载准备、结果汇总和绘图 |
| [report/unified_framework/](report/unified_framework/) | 当前框架的复跑命令、结果和图表 |
| [report/course_study/](report/course_study/) | 课程实验、早期 Suffix 对照、汇总表和命令记录 |
| [tree_study/](tree_study/) · [树形投机解码报告](report/tree_drafting/results.md) | DSpark / DFlash2 的树搜索、分支状态验证与 B200 耗时消融 |
| [results/](results/) | 原始测量和结构化结果 |
| [logs/](logs/) | 课程实验日志，按运行标签查找 |

复现当前图表只需要发布的 JSON 和 Matplotlib。

```bash
python -m pip install matplotlib==3.11.2
python src/unified_framework.py report \
  --results results/processed/unified-framework/summary.json --output replay/report
```

## DFlash2 树形投机解码

DFlash2 一次为多个可能的续写生成候选，Qwen3.8-27B-FP8 批量验证并提交接受的路径。在单张 B200、48 条 SpecBench 提示各 128 token 的连续批处理测试中，树形实现于 C1/C4/C16 分别达到 **286.1 / 594.7 / 1,176.8 tok/s**，相对同并发原生 AR 为 **11.8× / 6.1× / 3.2×**，相对原生 DFlash2 链式投机解码为 **3.7× / 2.6× / 1.7×**。

一致性按顺序 AR（C1）的同长度前缀比较：树形 C1/C4 为 **48/48**，C16 为 **47/48**（prompt 95 在 token 41 起分歧，属于已记录的 C16 边界）。C1 原生链式与树形均为 48/48；C4/C16 的原生 AR 本身与 C1 序列只有 13/48、18/48 相同，说明批处理路径的数值不保序。一致性为 empirical / conditional on `H_visit`。

![原生 AR、原生链式投机解码与树形实现的吞吐对比](report/tree_drafting/tree-vs-native-48p.png)

[实验报告与复现命令](report/tree_drafting/results.md) · [原始输出与运行配置](report/tree_drafting/data/) · [交付与消融](report/tree_drafting/delivery-r2.md)
