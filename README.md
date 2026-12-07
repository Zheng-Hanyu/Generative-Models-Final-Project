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
| [tree_study/](tree_study/) · [树形投机解码报告](report/tree_drafting/results.md) | DFlash2 树形解码、发布预设和同卡对照 |
| [results/](results/) | 原始测量和结构化结果 |
| [logs/](logs/) | 课程实验日志，按运行标签查找 |

复现当前图表只需要发布的 JSON 和 Matplotlib。

```bash
python -m pip install matplotlib==3.11.2
python src/unified_framework.py report \
  --results results/processed/unified-framework/summary.json --output replay/report
```

## DFlash2 树形推测解码

在同一张 B200 上，交付预设的 C1 整轮吞吐达到 **534.9 tok/s**，原生 CUDA Graph chain8 为 **425.2 tok/s**。按 30 条 SpecPilot dev 提示逐请求配对，树形解码为 **1.234×**。C16、C20、C24 闭环负载各测 100 条提示，合计逐请求加速为 **1.021×**。

![单张 B200 上 vLLM AR、vLLM chain8 与优化树的吞吐对比。横轴为并发，纵轴为输出 token/s，单请求与批量面板使用不同纵轴范围。](report/tree_drafting/throughput-b200.png)

### 优化与消融

表中百分比是该行对照到变体的相对变化。除标明算子或分段时间的行以外，均为整轮输出 tok/s。同一行使用同卡、同负载的对照，短负载与官方闭环负载分开读，各行收益不能相加。多个开关共同变化时按组合报告。原始远端运行名保留在对应行。

| 优化 | 测量条件 | 对照 → 变体 | 变化 | 交付配置 / 记录 |
|---|---|---:|---:|---|
| 分页树注意力。共享分页前缀，后缀仅看祖先，按接受路径提交 KV | C16 短负载 | 1034.0 → 1263.9 | **+22.2%** | 启用 · `c16-original` / `c16-paged` |
| 整段目标验证 CUDA Graph | C1 短负载，分页注意力对照 | 344.8 → 352.5 | **+2.2%** | 启用 · `c1-paged` / `c1-full` |
| 整段图、跨请求打包 GEMM、共享 192 节点预算 | C16 短负载，分页注意力对照 | 1263.9 → 1578.8 | **+24.9%** | 组合消融，交付批量预设保留整段图和打包 GEMM · `c16-paged` / `c16-fused` |
| 分解式 GDN WY。跨状态分块复用树系数 | C16 短负载，上一行组合对照 | 1578.8 → 1692.9 | **+7.2%** | 批量启用 · `c16-fused` / `c16-wy-confirm` |
| 扩大批量图覆盖，并捕获目标输出头、接受与 KV/GDN 状态提交 | C16 短负载 | 1692.9 → 1780.6 | **+5.2%** | 批量启用，组合消融 · `c16-wy-confirm` / `packedcommit` |
| 收紧验证节点和状态槽预留 | C24 闭环，图与提交配置固定 | 自适应上限 32：3112.9 → 上限 16：3566.2 → 固定 9 节点、8 槽：3698.8 | **+14.6%，再 +3.7%** | 批量用固定 9 节点 · `cap-wide` / `cap-tree` / `cap-nine-sync` |
| 用 vLLM 原生异步调度驱动固定宽度树 | C24 闭环 | 3698.8 → 3961.1 | **+7.1%** | 批量启用 · `cap-nine-sync` / `cap-nine-async` |
| 融合候选归一化与排序 | C24 闭环 | 建树 **35.68 → 16.81 ms/整轮**，整轮吞吐 3961.1 → 3919.4 | 建树 **−52.9%**，吞吐 **−1.1%** | 批量包含在 FP8 草稿组合中 · `cap-nine-async` / `cap-rank-async` |
| FP8 草稿主干、约 98K 校准词表和草稿输出头 | C24 闭环，融合排序对照 | 3919.4 → 4152.7 | **+6.0%** | 批量启用 · `cap-rank-async` / `cap-fp8-async` |
| SiLU 门控乘积与块 FP8 量化融合。保留 BF16 舍入，直接写 CUTLASS 缩放布局 | GPU7 C1 / C24；192 行算子微基准 | 523.8 → 538.4 / 4194.1 → 4318.1；**21.62 → 10.51 µs** | 吞吐 **+2.8% / +3.0%**；算子耗时 **−51.4%** | C1、C24 启用 · `devsingle-control` / `devsingle-actq`；`cap-actqref` / `cap-actqstride` |

下表列出测过的替代路径。相同输出校验、足够大的收益和稳定复测都影响预设选择。

| 试验 | 对照 → 变体 | 结果 |
|---|---|---|
| 融合分页前缀与树后缀的 softmax 合并 | C16 短负载 1692.0 → 1726.9 tok/s | **+2.1%**，独立试验 |
| 把 FP8 草稿主干与缩词表头用于 C1 | C1 短负载 348.2 → 349.1 tok/s | **+0.3%**，差异在热轮波动内 |
| 三个 GDN value head 共享 QK/KK；批次树张量视图复用 | C24 同一 4152.7 tok/s 对照，分别到 4188.1 / 4175.1 | **+0.85% / +0.54%**，独立试验 |
| 可达深度截断候选；融合接受路径 gather 和特征拼接 | C24 自适应 16 节点，3566.2 分别到 3571.9 / 3565.8 tok/s | **+0.16% / −0.01%** |
| 变长草稿打包与变宽目标图 | C24 自适应对照 3566.2，优化后打包到 3515.0、变宽目标图到 3209.2 tok/s | **−1.4% / −10.0%** |
| 把已知短提示作为链送入验证 | C24 同步 9 节点 3698.8 → 959.0 tok/s | **−74.1%** |
| 目标输出头融合（GEMM + argmax）与 INT8 筛选后 BF16 重算 | 32/192 行融合算子从 0.413/0.562 变为 0.443/2.436 ms；INT8 认证另有数值检查 | 融合算子耗时 **+7.3% / +333.5%**；INT8 路径无独立公平端到端收益数字 |
| 两级验证，第一级分别用 FP8、仅 MLP NVFP4、MLP 与注意力 W4A16 | C1 单级 520.6 → 511.6 / 450.7 / 440.4 tok/s | **−1.7% / −13.4% / −15.4%** |
| 混合 prefill/decode 批次进入原生分段图 | C24 4314.0 → 4483.5 tok/s，回放 1 → 72 次 | 吞吐 **+3.9%**，跨配置仅 4/100 条完整输出相同，独立性能效果未确认 |

### 分段用时与收益上限

开启同一组 CUDA event，在 GPU7 的 C1 和 GPU0 的 C24 分别同卡复测 vLLM chain8 与优化树。每档使用相同请求流、greedy、2048 输出上限和 0.78 显存比例，取第二轮。C1 测 30 条首轮提示，C24 测 100 条闭环请求。链保留原生 CUDA Graph，C24 热轮记录到 902 次目标图和 974 次草稿图回放。

| 负载 | 方法 | Prefill / 混合步 ms/token | 纯 decode 目标执行 ms/token | 纯 decode 采样 ms/token | 草稿提案 ms/token | 整轮壁钟 ms/token |
|---|---|---:|---:|---:|---:|---:|
| C1 · GPU7 | vLLM chain8 | 0.0272 | 1.9175 | 0.0947 | 0.2964 | **2.3416** |
| C1 · GPU7 | 优化树 | 0.0585 | 1.4940 | 0.0858 | 0.2233 | **1.8658** |
| C24 · GPU0 | vLLM chain8 | 0.0310 | 0.1943 | 0.0061 | 0.0217 | **0.2534** |
| C24 · GPU0 | 优化树 | 0.0526 | 0.1357 | 0.0332 | 0.0191 | **0.2423** |

各值以整轮实际生成的 token 数归一化。纯 decode 目标执行包含 runner 准备、前向和到采样前的发射间隙。采样覆盖双方相同的 `sample` 边界，树在这里还执行图内状态提交。runner 后处理在两者的采样区间之外。草稿提案包含候选选择与树路径的建树。Prefill / 混合步列合并该类步骤的目标执行和采样。区间时长与整轮壁钟不构成严格可加的预算。

- **C1 的主要收益来自每个输出 token 分摊到的目标执行更少。** 树把纯 decode 目标执行降低了 **22.1%**，草稿提案降低 **24.7%**。虽然 prefill / 混合步更贵，整轮吞吐仍从 **427.1 升到 536.0 tok/s**。
- **C24 的目标执行收益被采样和混合批抵消了大半。** 树的纯 decode 目标执行节省约 **0.0586 ms/token**，但采样区间增加约 **0.0272 ms/token**，prefill / 混合步增加约 **0.0216 ms/token**。整轮吞吐从 **3946.4 升到 4127.6 tok/s**（**+4.6%**），同提示逐请求几何平均约 **1.000×**。这里的热轮输出数不同，链生成 84,566 个 token，树生成 82,018 个 token。
- **更长的接受路径也要看验证成本。** 独立的 C1 两级验证消融中，每次精确验证平均提交从 7.01 增至 13.75 个 token，但整轮吞吐仍降约 1.7%。C24 的融合排序也把建树耗时减半，却少于每轮 20 秒里的 19 ms。两项结果都说明，局部指标改善后还需要检查端到端收益。

上方吞吐图来自原先的正式性能跑分。本节的数字来自加了计时事件的复测，用于比较分段构成。[两轮分段计时数据](report/tree_drafting/paired-stage-timing.csv)

[复跑命令、各并发结果与配对数据](report/tree_drafting/results.md)
