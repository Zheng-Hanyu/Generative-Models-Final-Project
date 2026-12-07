# B200 上的 DFlash2 树形推测解码

交付预设 `--specpilot-optimized` 使用目标模型 CUDA Graph、分页树注意力和按接受路径提交缓存。C1 用 32 个验证节点和 16 个草稿槽。C16、C20、C24 用 9 个验证节点、8 个草稿槽、FP8 草稿、异步调度和融合排序。C1 和 C24 启用 SiLU 门控乘积与 FP8 量化融合，缩放张量采用 B200 CUTLASS 消费的紧凑列主序。

## 实测

单张 B200 GPU0，vLLM 0.34.0，Qwen3.8-27B-FP8，TP1，显存比例 0.78。三组使用 greedy、同一提示集和 2048 输出 token 上限。原生 AR 和 DFlash2 chain8 均开启 CUDA Graph。两轮取第二轮，C1 用 30 条提示逐条运行，C16/C20/C24 每档按相同请求流闭环运行 100 条提示。

| 并发 | 原生 AR tok/s | 原生 chain8 tok/s | 交付树形 tok/s | 逐请求树 / chain8 |
|---:|---:|---:|---:|---:|
| 1 | 115.8 | 425.2 | 534.9 | 1.234× |
| 16 | 1203.9 | 3300.5 | 3414.9 | 0.983× [0.960, 1.006] |
| 20 | 1359.2 | 3159.9 | 3405.4 | 1.028× [1.007, 1.051] |
| 24 | 1488.9 | 3951.9 | 4292.8 | 1.053× [1.024, 1.085] |

吞吐是整轮输出 token 总数除以用时。加速比取逐请求几何平均，括号内为配对 bootstrap 区间。C16/C20/C24 合计 300 条请求，树相对 chain8 为 1.021× [1.006, 1.035]，相对 AR 为 2.676× [2.612, 2.740]。GPU7 上 C1 独立复测为 538.4 对 427.5 tok/s，逐请求为 1.236×。本项目的 B200 测量与 SpecPilot 的 H100 报告仍有差距。全负载逐 token 等价性尚未验证。

[GPU0 最终预设和两条原生对照的逐请求数据](paired-hot-runs.csv)

用 Matplotlib 在仓库根目录运行 `python src/plot_tree_delivery.py` 可从该 CSV 重画 [吞吐对比图](throughput-b200.png)。

### 分段计时复跑

给同一并发档的 chain8 和树形命令同时设置 `TREE_PAIRED_TIMING=1`。该开关在两种实现的 vLLM runner 上使用相同的 CUDA event 边界，保留原有 CUDA Graph 和调度配置。JSONL 中的 `paired_stage_ms` 记录各区间在本轮的毫秒数。

- **目标执行**从 `GPUModelRunner.execute_model` 入口到 `sample` 入口，包含准备操作、模型前向和发射间隙。
- **采样**覆盖 `GPUModelRunner.sample`。树的图内状态提交计入该区间。参见实现中的 runner 后处理，位于采样区间之外。
- **草稿提案**覆盖 DFlash2 的 `propose`，包含各自的候选选择及树方法的建树。
- 目标执行与采样按该步是否含 prefill 分组。混合步中的 decode 行保留在 prefill / 混合组，计时不能用于推断单独某行的成本。

README 的表使用第二轮、按**全部请求的实际输出 token 数**归一化的结果。CUDA event 能跨过主机发射间隙。整轮壁钟还包含请求调度、异步输出处理等开销，因此分段数值用于比较区间成本。

## 复跑

在 Linux 项目环境下使用单张空闲 B200。项目服务器的 vLLM 0.34.0 环境为 `/home/genai/.pixi/envs/default`。用 `TREE_PYTHON` 可指定带 DFlash2 的同版本环境。目标模型路径默认为 `/home/model/Qwen3.8-27B-FP8`，可由 `TREE_TARGET` 覆盖。草稿权重置于 `${TREE_MODEL_DIR:-models}/Qwen3.8-27B-DFlash2`。服务器使用 `src/vllm` 中与 wheel 同版本的副本。

```bash
git clone https://github.com/StargazerX0/SpecPilot.git src/SpecPilot
git -C src/SpecPilot checkout --detach 1058dc29481150e66ae11b8e8cf55ed60caf254a
nvidia-smi -i 0,7
tmux new-session -s tree-final
```

在 tmux 中选择一张空闲卡。启动器监视选定的 GPU，退出码 75 表示占用或独占锁冲突。运行配置、日志和输出位于 `results-specpilot-port/`，成功完成并通过独占监控的记录带 `complete` 标记。

```bash
set -e
gpu=0
bash tree_study/port_bench.sh "$gpu" final-tree-c1 live --specpilot-optimized --specpilot-dev --concurrency 1 --repeat 2
bash tree_study/port_bench.sh "$gpu" final-chain-c1 live --score-policy native --slots 8 --specpilot-dev --concurrency 1 --repeat 2
bash tree_study/port_bench.sh "$gpu" final-ar-c1 ar --specpilot-dev --concurrency 1 --repeat 2
for c in 16 20 24; do
  bash tree_study/port_bench.sh "$gpu" "final-tree-c$c" live --specpilot-optimized --specpilot-load --concurrency "$c" --repeat 2
  bash tree_study/port_bench.sh "$gpu" "final-chain-c$c" live --score-policy native --slots 8 --specpilot-load --concurrency "$c" --repeat 2
  bash tree_study/port_bench.sh "$gpu" "final-ar-c$c" ar --specpilot-load --concurrency "$c" --repeat 2
done
```
