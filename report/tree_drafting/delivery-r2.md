# Tree-drafting 交付 r2

保留四行 Triton KV gather。logits 计算恢复用 `batch.logits_indices` 显式取行。原 `final-20261129` 保留为上一版回退点。

## 配置

| 项 | 默认 |
|---|---|
| 模型 | Qwen3.8-27B-FP8，DFlash2，vLLM 0.34 |
| generation | greedy，128 token，16 draft slots |
| 树 | best-first branching 8，预算 32；单请求至多 32，多请求至多 16 |
| 验证 | fused KV、MLP/GDN graph、adaptive tree、graph shrink、merged decoder graphs |
| 数值路径 | 小树 LEAF_OUTPUTS、split BF16、snapshot-free，接受路径状态重放 |
| 实验设备与设定 | GPU 7 B200，TREE_GPU_MEM=0.82，continuous + ragged，16 提示，每组两轮 |

## AR 前缀矩阵

一致性为 empirical / conditional on `H_visit`。每个请求比较完整输出 token IDs 与独立原生 greedy AR 的同长度前缀。实际批大小取 tree 验证统计。

| 配置 | 实际最高树批大小 | AR 前缀请求匹配 | 输出 token |
|---|---:|---:|---:|
| C1 | 1 | 32/32 | 3184 |
| C4 | 4 | 32/32 | 3184 |
| C8 | 8 | 32/32 | 3184 |
| C16 | 16 | 32/32 | 3184 |
| C4 固定预算 8 | 4 | 32/32 | 3184 |

历史快路径反例，Sel/PV 下不成立：

| 历史配置 | 独立 AR 前缀 |
|---|---:|
| C16、固定 n24 | 16/32 |
| C1、任意尾宽 | 26/32 |

两项为归档观测，交付版拒绝预算 24，尾部无需按任意剩余长度发布新树预算。历史路径分别为 `guard-study/stress-production` 和 `adaptive-study/engineering-c1`。

## 性能

以下为同一 16 提示 C16 continuous + ragged 的第二轮，阶段列记录整轮所有验证步的 CUDA Event 总毫秒，最后一列为验证总毫秒除以轮数。完整两轮和源码散列保存在 JSONL 与 meta。

| 版本 / 消融 | AR 前缀 | tok/s | seconds | draft ms | build ms | verify ms | verify ms/轮 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 此前 retained | 32/32 | 1198.9 | 1.3278 | 80.93 | 1.66 | 1146.95 | 31.860 |
| 复现基线 | 32/32 | 1201.5 | 1.3250 | 81.50 | 1.66 | 1142.91 | 31.747 |
| 默认接线 | 32/32 | 1200.4 | 1.3262 | 79.66 | 1.66 | 1145.98 | 31.833 |
| 实验 1 B1（保留） | 32/32 | 1226.9 | 1.2976 | 83.96 | 1.66 | 1113.21 | 30.923 |
| 实验 1 B2（保留） | 32/32 | 1231.8 | 1.2924 | 82.21 | 1.65 | 1109.26 | 30.813 |
| 实验 2 B1（已回退） | 32/32 | 1198.9 | 1.3278 | 81.55 | 1.66 | 1145.67 | 31.824 |
| 实验 2 B2（已回退） | 32/32 | 1198.6 | 1.3282 | 80.08 | 1.66 | 1144.15 | 31.782 |
| 上一版，两项改动 | 32/32 | 1236.3 | 1.2878 | 81.41 | 1.64 | 1106.40 | 30.733 |
| r2，仅四行 KV gather | 32/32 | 1227.1 | 1.2974 | 82.88 | 1.64 | 1113.10 | 30.920 |
| `--without-fused-kv` | 32/32 | 1114.2 | 1.4288 | 83.95 | 1.64 | 1242.94 | 34.526 |
| `--without-mlp-graph` | 32/32 | 764.7 | 2.0818 | 105.51 | 1.65 | 1867.66 | 51.879 |
| `--without-gdn-graph` | 32/32 | 784.1 | 2.0305 | 104.14 | 1.65 | 1822.27 | 50.619 |
| `--without-adaptive-tree` + 固定 16 | 32/32 | 1231.7 | 1.2925 | 85.02 | 1.61 | 1108.35 | 30.788 |
| `--without-graph-shrink` | 32/32 | 1136.2 | 1.4012 | 81.68 | 1.66 | 1219.88 | 33.886 |
| `--without-merge-decoder-graphs` | 32/32 | 1147.2 | 1.3877 | 108.06 | 2.20 | 1173.69 | 32.602 |

关闭 adaptive 时使用固定 16 节点，保留 C16 的行布局约束。表中的 AR 匹配仅适用于本次已测提示。

| 消融 | 和接线阶段同一关闭配置的输出匹配 |
|---|---:|
| `--without-fused-kv` | 32/32 |
| `--without-mlp-graph` | 32/32 |
| `--without-gdn-graph` | 32/32 |
| `--without-adaptive-tree` | 32/32 |
| `--without-graph-shrink` | 32/32 |
| `--without-merge-decoder-graphs` | 32/32 |

C16 首轮吞吐按复现基线、上一版、r2 排列为 708.9 → 652.0 → 695.6 tok/s，两轮中位数为 955.2 → 944.1 → 961.3 tok/s。

48 提示单请求终版。

| 版本 | AR 前缀 | tok/s | seconds | draft ms | build ms | verify ms | verify ms/轮 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 上一版 C1 48p | 96/96 | 285.6 | 21.5089 | 2340.78 | 61.82 | 18504.35 | 15.093 |
| r2 C1 48p | 96/96 | 276.5 | 22.2168 | 2758.23 | 62.09 | 18733.13 | 15.280 |

## 实验决策

四行 KV gather 留在交付路径。hidden view 在 C16 热轮中位数为 +0.26%，在 C1 48 提示为 −0.48%，两种场景合并冷、热轮的中位数均下降，因此按用户要求回退。
历史 ABBA 每格 repeat=2，按 A1/B1/B2/A2 交替。以下列出热轮和两轮合计的中位数。

### 想法 1

```text
C16 p16: ABBA warm TPS {'A1': 1197.788, 'B1': 1226.871, 'B2': 1231.848, 'A2': 1204.787}
Warm median 1201.287 -> 1229.360 (+2.337%). Both-repeat median 966.486 -> 977.608.
C1 p48: ABBA warm TPS {'A1': 283.949, 'B1': 286.383, 'B2': 286.654, 'A2': 288.804}
Warm median 286.377 -> 286.518 (+0.049%). Both-repeat median 284.220 -> 285.791.
r2: KEEP
```
前缀核对 C1 32/32 · C4 32/32 · C8 32/32 · C16 32/32

### 想法 2

```text
C16 p16: ABBA warm TPS {'A1': 1189.428, 'B1': 1198.94, 'B2': 1198.635, 'A2': 1201.889}
Warm median 1195.658 -> 1198.788 (+0.262%). Both-repeat median 971.031 -> 969.390.
C1 p48: ABBA warm TPS {'A1': 280.802, 'B1': 273.539, 'B2': 286.609, 'A2': 282.058}
Warm median 281.430 -> 280.074 (-0.482%). Both-repeat median 280.182 -> 279.372.
r2: REVERT
```
前缀核对 C1 32/32 · C4 32/32 · C8 32/32 · C16 32/32

决策记录。

```text
r2: idea1 retained (four-row Triton KV gather)
r2: idea2 reverted (identity logits indices hidden view)
```

剖析与各项比例见服务器 `~/opt-notes.md` 和归档内 `optimize/event-summary.txt`、`optimize/verify-breakdown.txt`。CUDA Event 稳态采集完成。Nsight 第二轮停滞，导出 warmup 和第一轮中有标记的 kernel 活动。按归集的 GPU kernel 时长，GEMM 42.25%、attention 27.46%、GDN 18.39%；packing/copy 5.22%、norm/quant 4.65%。Host launch API 与 GPU kernel 时长分别统计，graph replay 与 kernel 分类不可相加。Nsight 结果未用于吞吐门槛。

完整验收通过 compileall、帮助输出、small-engineering 与 tree-WY 对照。五个宽度的数值夹具仅用于开发校验，8/16/32 另覆盖双请求行布局。原始内核日志归档于 `optimize/kv-gather-only-r2/final-kernels`。

## 删除范围

- `tree_study/run.py` 的 A/B、audit、control-chain、shared-verifier、快照、native-wide、capture 入口及预算 24、64、128。
- `tree_study/hooks.py` 的离线 capture、DSpark lattice 和链式对照接线；`tree_study/trees.py` 的 Markov lattice 入口。
- r2 回退 `PackedVerifier.accept` 内的恒等索引 hidden view 分支，保留既有的 logits gather。
- `tree_study/packed.py` 的上线快照与 wide 分支搬至 `dev/tree_study/reference.py`，只由 kernel 测试调用；`gdn_wy.py` 和 `commit.py` 的数值实现原样保留。接受状态的 replay 仍然是线上必需路径。
- 删除历史跑批与报告工具，完整文件及行数见下方。历史数据保留。
- `perf/engine-graph` 已从本地分支引用移除，旧提交仍可从 preopt bundle 恢复；旧 main 和 tags 保留。

```text
13	69	README.md
0	51	tree_study/ab_summary.py
0	79	tree_study/analyze.py
0	51	tree_study/audit.py
0	60	tree_study/audit_results.py
0	29	tree_study/capture.sh
87	184	tree_study/check_kernels.py
0	75	tree_study/collect.py
153	22	tree_study/gdn_wy.py
0	71	tree_study/graph_bench.py
23	85	tree_study/hooks.py
0	53	tree_study/kv_profile.py
26	52	tree_study/mask.py
0	22	tree_study/matrix.sh
0	4	tree_study/on_gpu.sh
0	32	tree_study/overnight.sh
286	365	tree_study/packed.py
0	52	tree_study/plot_budget.py
0	113	tree_study/replay.py
0	65	tree_study/report.py
127	420	tree_study/run.py
0	124	tree_study/summarize.py
0	37	tree_study/trees.py
```

删除的 CLI、capture 与实验符号扫描。

```text
rg -n -e --\(kv-ab\|mlp-ab\|decoder-graph-ab\|verifier-ab\|audit\|control-chain\|shared-verifier\|snapshot-states\|native-wide\|leaf-cost\|tail-skip\|skip-suffix\|dispatch-fp8\|gdn-forks\|kv-prefix-pages\)\|pack_subtrees\|snapshot_states\|shared_chain\|markov_lattice\|from\ \(audit\|replay\)\ import\|mode\ ==\ \"capture\" tree_study
0 matches (rg exit 1)

PackedVerifier restored to explicit logits gather.
```


## 校验与恢复

| 项 | 路径 |
|---|---|
| 交付 tag | `final-20261129-r2` |
| 代码 bundle | `/home/genai/.cache/tree-drafting-code-final-20261129-r2.bundle` |
| 结果 tar | `/home/genai/.cache/tree-drafting-results-final-20261129-r2.tar.gz` |
| 结果 SHA-256 | `15604544e9d745ffb98cfae536e8483b5b22e86f665678230d90aea69f4efd3a` |
| 完整 SHA-256 清单 | `/home/genai/.cache/tree-drafting-final-20261129-r2.sha256` |
| 含代码 bundle SHA-256 的交付文档 | `/home/genai/.cache/tree-drafting-final-20261129-r2/DELIVERY.md` |
| 上一版 tag | `final-20261129` |
| 即时回退点 | `/home/genai/.cache/tree-drafting-code-preopt-20261129.bundle` + `/home/genai/.cache/tree-drafting-worktree-preopt-20261129.patch` |
| preopt 结果 | `/home/genai/.cache/tree-drafting-results-preopt-20261129.tar.gz` |

代码 bundle 含本文件所在提交，因此它的 SHA-256 随包写入外部交付文档与校验清单。

数据和权重沿用服务器上的 group-baselines、models、src/vllm 及 Pixi 环境。bundle 和结果归档包含跟踪源码、评测输出和清单，模型环境仍由服务器提供。
在独立目录恢复交付版本：

```bash
sha256sum -c "/home/genai/.cache/tree-drafting-final-20261129-r2.sha256"
git clone --branch "final-20261129-r2" "/home/genai/.cache/tree-drafting-code-final-20261129-r2.bundle" tree-drafting-final-r2
tar -xzf "/home/genai/.cache/tree-drafting-results-final-20261129-r2.tar.gz" -C tree-drafting-final-r2
```

恢复优化前的未提交工作区：

```bash
git clone --branch fix/bugs-cleanup "/home/genai/.cache/tree-drafting-code-preopt-20261129.bundle" tree-drafting-preopt
git -C tree-drafting-preopt apply --check "/home/genai/.cache/tree-drafting-worktree-preopt-20261129.patch"
git -C tree-drafting-preopt apply "/home/genai/.cache/tree-drafting-worktree-preopt-20261129.patch"
tar -xzf "/home/genai/.cache/tree-drafting-results-preopt-20261129.tar.gz" -C tree-drafting-preopt
```
