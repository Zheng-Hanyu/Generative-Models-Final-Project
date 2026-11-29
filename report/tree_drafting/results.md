# B200 上的 DFlash2 树形投机解码

DFlash2 平行提出多个候选续写，Qwen3.8-27B-FP8 批量验证树节点，解码器只提交被接受的路径。实现按并发调整树宽，并用 CUDA Graph 和融合 KV 收集减少验证开销。

## 当前实现

单张 B200，vLLM 0.34，16 条 SpecBench 提示，每条最多 128 个输出 token。continuous + ragged 场景下，两轮共 32 条请求。每条输出的 token ID 序列与独立原生 greedy AR 的同长度前缀匹配。结论为 empirical / conditional on `H_visit`。

| 并发 | 逐 token 匹配 |
|---:|---:|
| 1 | [32/32](data/c1/) |
| 4 | [32/32](data/c4/) |
| 8 | [32/32](data/c8/) |
| 16 | [32/32](data/c16/) |

C16 热轮为 **1,227.1 tok/s**，比同配置工程优化前的 **1,201.5 tok/s** 快 **2.13%**。每个验证步平均耗时从 31.747 ms 降到 30.920 ms。首轮为 695.6 tok/s，优化前为 708.9 tok/s。六项消融与完整的 C1 48 提示结果见 [r2 交付记录](delivery-r2.md)。

## 48 提示并发对照

单张 B200，48 条 SpecBench 提示，每条 128 token，原生 DFlash2 链式取 k=7，吞吐包含 prefill，取第二轮。

| 并发 | 原生 AR | 原生 DFlash2 链式 | 树形 | 树形 / AR | 树形 / 链式 |
|---|---:|---:|---:|---:|---:|
| C1 | 24.2 | 78.3 | 286.1 | 11.8× | 3.65× |
| C4 | 96.9 | 224.4 | 594.7 | 6.1× | 2.65× |
| C16 | 366.4 | 701.6 | 1,176.8 | 3.2× | 1.68× |

![48 提示下原生 AR、原生链式与树形的吞吐](tree-vs-native-48p.png)

一致性按顺序 AR（C1）的同长度前缀比较：树形 C1 48/48、C4 48/48、C16 47/48（prompt 95，首个差异在 token 41）。原生链式 C1 48/48、C4 15/48、C16 13/48；原生 AR 在 C4/C16 也只有 13/48、18/48 与 C1 相同。批处理路径本身不保序，因此这里以顺序 AR 作为参考；C16 的 prompt 95 是 48 提示集上的已知边界，一致性仍为 empirical / conditional on `H_visit`，不做全量宣称。

[绘图数据](data/throughput-48p.csv) · [汇总](data/throughput-48p-summary.json) · [原始输出](data/throughput-48p/) · [绘图脚本](../../src/plot_tree_throughput.py)

更早的 4 提示 × 64 token 历史对照见 [initial-study.md](initial-study.md)。

## 复现

使用 vLLM 0.34 环境和空闲 B200。将 `TREE_TARGET` 指向 Qwen3.8-27B-FP8 权重，将 `TREE_MODEL_DIR` 设为含 `Qwen3.8-27B-DFlash2` 子目录的路径。`TREE_PYTHON` 指向该环境的 Python。默认提示文件为仓库的 `data/spec_bench/question.jsonl`。

```bash
export TREE_GPU=7 TREE_SAMPLES=16 TREE_GPU_MEM=0.82
export TREE_RUN_DIR=results-tree-study
bash tree_study/on_gpu.sh ar
for c in 1 4 8 16; do
  bash tree_study/on_gpu.sh live --concurrency "$c" --continuous --ragged --repeat 2
done
bash tree_study/on_gpu.sh kernels --small-engineering
bash tree_study/on_gpu.sh kernels --tree-wy
python src/plot_tree_chain.py
```

绘图使用 Matplotlib 和仓库已有的字体及绘图样式。每组 live 结果附带源码 SHA-256 和输出 token ID。
