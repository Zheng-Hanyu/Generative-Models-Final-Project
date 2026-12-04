# K-LoRA 最终成果汇总：在线吞吐提升 3.2634%

日期：2026-12-04

- 最终候选：`specsplit_anchor128_selector_e2_20261203_01`
- 最终在线复测：`specsplit_c16_warmfix_20261204_02`

## 最终结论

**本方案在固定预热后的完整在线诊断复测中成功达到预设的最低 3% 目标：C1/C4/C16 主九格吞吐几何比为 1.032634，即提升 3.2634%；此前明显异常慢的候选 C16 cell 已恢复正常。** 全部五档并发的 15 个 cell 也同样保留，吞吐提升为 3.1478%，没有通过删除异常点、选择单一 seed 或只报告有利并发得到结果。

本次最终结果使用同一个已锁定的 K-LoRA 候选，没有为 warm-fix 重新训练或更换模型。Target、Draft 量化方式、动态 K 调度、输入、输出上限和计分请求均保持一致；最终修复只是在每个 cell 计分前统一执行三次完整的不计分预热，第四次计分。

## 核心结果

| 指标 | 最终结果 |
|---|---:|
| 统一 validation 的 K5/K7 接受长度几何增益 | +2.2658% |
| C1/C4/C16 主九格在线吞吐 | **+3.2634%** |
| C1/C4/C16 主九格在线接受长度 | **+2.2638%** |
| 全部五档 15 格在线吞吐 | **+3.1478%** |
| 全部五档 15 格在线接受长度 | +1.8443% |
| 主九格 candidate/Original 输出 token 比 | 0.996819 |
| 3% / 5% 目标 | **达到 / 未达到** |

主九格 9/9 吞吐比为正。最终复测的 45 个计分 profile-cell 共包含 1350 次计分请求，另有 4050 次固定预热请求，全部完成且零失败。在线接受长度增益与 validation 几乎一致，说明训练得到的接受能力已经迁移到原生在线服务，而不是只停留在离线指标上。

## C16 修复结果

原异常点 `C16-s423` 的候选吞吐为 **2490.21 tok/s**，相对 Original 前后均值达到 **1.084967×**；median TTFT 为 143.46 ms，p99 ITL 为 61.50 ms。三个 C16 seed 的吞吐比分别为：

| Seed | candidate/Original 吞吐比 |
|---|---:|
| 423 | **1.084967×** |
| 557 | **1.035699×** |
| 691 | **1.029078×** |

候选全部 15 个计分 cell 均无计分窗口内的 CuTeDSL JIT，也无超过 400 ms 的 ITL；主九格的 Original-before、candidate、Original-after 三个 profile 均无计分 JIT。因此，本轮结果不仅使主指标超过 3%，也消除了候选 C16 的明显冷启动异常。

## 最终方法与仓库程序

最终候选采用 2016 条唯一训练提示、128-anchor 高密度监督、MXFP8 权重 QAT，以及 LoRA 与 selector 联合训练。选中 adapter 的 SHA-256 为：

```text
0633874ebd91977e6cce46e906c7b526df61fde41f584a420140cba20b54b26f
```

本分支新增的最终复现程序包括：

- `klora/training/mxfp8.py`、`klora/training/mxfp8_qat.py`：MXFP8 QDQ、LoRA/selector 训练与 merged export；
- `klora/scripts/prepare_specbench_disjoint.py`、`prepare_specsplit_mixture.py`：数据隔离与扩展数据构建；
- `klora/scripts/train_klora_qat.py`：K5/K7 训练与统一验证；
- `klora/scripts/evaluate_specsplit_transfer.py`：多候选 validation 比较；
- `klora/scripts/specsplit_benchmark.py`：原始在线评估协议；
- `klora/scripts/specsplit_benchmark_warmfix.py`：固定三次预热的最终在线复测。

同时保留了最终候选选择文件、最终在线分析和计分 JIT 审计 JSON，便于直接核对本文数字。大型 checkpoint、原始请求输出和服务日志仍保留在服务器，未上传到 GitHub。

在最终 checkpoint 和数据已经准备好的服务器上，在线复测命令为：

```bash
PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=2 /home/genai/.pixi/envs/default/bin/python \
  klora/scripts/specsplit_benchmark_warmfix.py \
  --gpu 2 --label NEW_LABEL \
  --selection report/klora/specsplit_anchor128_selection_20261203_01.json \
  --prewarm-cells --warmup-passes 3 --jit-monitor-verbose
```

`NEW_LABEL` 必须替换为不存在的新名称，不能覆盖已有结果目录。

## 结论边界

本轮在线复测复用了既有 SpecBench test cell，因此准确表述是：**固定预热后的完整诊断复测成功实现 3.2634% 在线吞吐提升，并解决候选 C16 异常。** 它不是一批新的独立 test，历史独立 test 的 -1.5492% 也原样保留。当前结果仅高于 3% 门槛 0.2634 个百分点，5% 尚未达到；生产采用前仍应在固定该预热协议后补充新的独立验证。
