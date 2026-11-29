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

## 与朴素投机解码的速度对比

![B200 上原生链式投机解码和优化树的吞吐对比](tree-vs-native-chain.png)

图使用此前同一工作负载的测量。单张 B200、C1、4 条 SpecBench 提示，每条输出 64 token，吞吐包含 prefill。DFlash2 原生链式实现为 63.76 tok/s，优化树为 123.86 tok/s，约 **1.94 倍**。DSpark 对应为 50.68 和 94.07 tok/s，约 **1.86 倍**。图中的历史 C1 实验与上面的 r2 C16 测量使用不同负载。

[历史实验报告](initial-study.md) · [绘图数据](data/chain-comparison.csv) · [绘图脚本](../../src/plot_tree_chain.py)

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
