# FSDP-3 单 SM Multimem Pause 实验

把 `AllGather_STMC` 和 `ReduceScatter_LDMC` 各固定为每卡 1 CTA，测量增加每个 warp 发完完整 4 KiB tile 后的 pause 能否降低 GEMM 的耗时增幅，以及延长的通信是否抵消这部分收益。训练沿用 [01 的 4K 配置](01_single_sm_benefit.md)。微基准独立测 AG 或 RS 与训练代表形状的 GEMM 并跑。

## 历史实验里的 5%–10%

下文的历史归档路径相对于 Bridge 仓库根目录。

4 卡 GB200 的 `4096 × 8192 × 7168` BF16 GEMM 在匹配 Green Context 配额、且 GEMM 窗口有 NVLink 流量时，AG/RS 用 4/6 CTA 的单 kernel 耗时增加 **4.2%–5.4%**，各用 1 CTA 时增加 **0.7%–1.2%**。在 1/1 CTA 组，把 AG pause 从 0 加到 4096 cycles 后，AG 窗口的 RX 从 **192.6 降到 97.8 GB/s/GPU**，GEMM 耗时增幅从 **1.08% 降到 0.72%**。另一批 4 卡实验的 `+9.15%` 是并跑与整卡独跑的批次差异。同分区纯 GEMM 已增加 `8.15%`，再加入通信增加 `0.93%`。这些结果把 SM 配额差异和通信期间的耗时差异都量化出来了。4 卡配额对照（`results/gb200/nvls-collective-gemm-background/run_gb200_4gpu_comm_influnce_on_gemm/analysis/README.md`） · 4 卡 pause 统计（`results/gb200/nvls-collective-gemm-background/pause-ag-rs-gemm-analysis-20261204/case-summary.csv`）

32 卡 GB200 的 AG-only、1 CTA 扫描提供了接近基线的例子。以下只统计简化包中 node0 的 rank 0–3。每卡 AG 输出 4096 MiB，每轮 10 个 GEMM。批次列使用 `timings.rank*.json` 的 `gemm_ms`，先按 rank 取轮次中位数并除以同 rank、同 SM 配额的纯 GEMM 基线，再取各 rank 增幅的中位数。kernel 列用同一口径，只纳入全程落在 AG kernel 内、GPU Metrics 覆盖至少 90% 且 NVLink 用户流量至少 1 GB/s 的样本。

| `M × N × K` | AG pause（cycles） | GEMM 批次耗时增幅 | 有流量的单 kernel 耗时增幅 | 样本数 / 400 |
| --- | ---: | ---: | ---: | ---: |
| `4096 × 8192 × 7168` | 0 | +10.02% | +3.26% | 396 |
| `4096 × 8192 × 7168` | 7168 | +0.65% | +0.97% | 400 |
| `4096 × 8192 × 7168` | 10240 | +0.30% | +0.62% | 400 |
| `4096 × 2048 × 7168` | 0 | +25.46% | +3.85% | 388 |
| `4096 × 2048 × 7168` | 7168 | +1.50% | +0.99% | 398 |

第一种形状从 0 到 10240 cycles 时，入选 GEMM 窗口的 NVLink 收发用户流量之和中位数从 **742 降到 274 GB/s/GPU**。真实流量下已经测到约 1% 以内的残余影响，4 卡 GB200、Hopper 和本次训练形状的效果由新实验测定。表中是耗时增幅。固定 FLOP 数下，吞吐下降用 `1 − T(独跑) / T(并跑)` 计算。全宽 AG-only 原始 trace 与计时，case 08/09/12/14（`results/gb200/nvls-collective-gemm-background-1204/run_gb200_32gpu_comm_with_pause_influnce_on_gemm-simplify`） · TP=4 AG-only 原始 trace 与计时，case 08/09/12（`results/gb200/nvls-collective-gemm-background-1204/run_gb200_32gpu_comm_with_pause_influence_on_tp4_gemm-simplify`）

## 4K 训练的 GEMM 与波次

Qwen3.5-27B 的 8 层 full-attention 配置每卡每个 microbatch 有 4096 tokens，hidden size 5120，MLP 中间维 17408，24 个 Q heads、4 组 KV、head dim 128。门控 QKV 输出维度为 `(2 × 24 + 2 × 4) × 128 = 7168`。LM head 在两份 trace 中的实际 `aten::mm` 输出维为 248192。表中的 `M × N × K` 遵循 `[M,K] × [K,N] → [M,N]`，`wgrad` 写成 `dYᵀX`。QKV、O、FC1、FC2 每层每 microbatch 各做一次 forward、dgrad 和 wgrad。LM head 每 microbatch 做一套，Embedding 是查表。Attention score、softmax 和加权求和由融合 DPA kernel 执行。

用 NVTX forward 算子与 autograd `seq`、CUDA correlation ID 对齐 launch。两份采集各匹配 1584 次线性 GEMM（4 rank × 4 microbatch × 33 个 forward 线性算子 × 3）。由 `ceil(grid CTA / (cluster CTA × maxActiveClusters))` 计算 CTA 调度波次。H800 有 132 SM，表中所有 launch 都是 132 CTA、66 个可驻留的 2-CTA cluster，因此各为一波。其 persistent kernel 在 CTA 内继续调度多个 tile。GB200 有 152 SM。GB200 的历史 trace 使用 head dim 256，MLP 和 LM head 的形状与本次相同。表中 `待采` 对应本次 head dim 128 的 GB200 投影。H800 的匹配 4K 训练 trace（`results/01-analyse-h800/04-fsdp3-comm/06-fsdp3-multimem/superpod-h800-4gpu/model_27b-fsdp_3-symm-layers_8-attn_full-mtp_0-experts_0-cg_off-mbs_1-seq_4096-cp_1-ep_1-disp_none-gbs_16-gpus_4-profile_nsys-train_bf16-ag_bf16-rs_fp32-head_dim_128-grad_comm_fp32/node0/qwen35_27b-fsdp_3-symm-attn_full-experts_0-cg_off-cp_1-ep_1-mbs_1-gbs_16-seq_4k-grad_comm_fp32.nsys-rep`） · GB200 历史 4K 训练 trace（`results/01-analyse/04-fsdp3-comm/261119-comprehensive-06/01-baseline/01-cuda-graph/model_27b-fsdp_3-layers_8-attn_full-mtp_0-experts_0-cg_off-mbs_1-seq_4096-cp_1-ep_1-disp_none-gbs_16-gpus_4-profile_nsys-forward-ag/node0/qwen35_27b-fsdp_3-attn_full-experts_0-cg_off-cp_1-ep_1-mbs_1-gbs_16-seq_4k.nsys-rep`） · [Nsight Compute 波次口径](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)

| 线性层 | 阶段 | `M × N × K` | H800 波次 | GB200 grid CTA / 波次 |
| --- | --- | --- | ---: | ---: |
| 门控 QKV | forward | `4096 × 7168 × 5120` | 1 | 待采 |
| 门控 QKV | dgrad | `4096 × 5120 × 7168` | 1 | 待采 |
| 门控 QKV | wgrad | `7168 × 5120 × 4096` | 1 | 待采 |
| Attention O | forward | `4096 × 5120 × 3072` | 1 | 待采 |
| Attention O | dgrad | `4096 × 3072 × 5120` | 1 | 待采 |
| Attention O | wgrad | `5120 × 3072 × 4096` | 1 | 待采 |
| MLP FC1（gate + up） | forward | `4096 × 34816 × 5120` | 1 | 4352 / 29 |
| MLP FC1 | dgrad | `4096 × 5120 × 34816` | 1 | 448 / 3 |
| MLP FC1 | wgrad | `34816 × 5120 × 4096` | 1 | 5440 / 38 |
| MLP FC2（down） | forward | `4096 × 5120 × 17408` | 1 | 448 / 3 |
| MLP FC2 | dgrad | `4096 × 17408 × 5120` | 1 | 2176 / 15 |
| MLP FC2 | wgrad | `5120 × 17408 × 4096` | 1 | 2720 / 19 |
| LM head | forward | `4096 × 248192 × 5120` | 1 | 31040 / 216 |
| LM head | dgrad | `4096 × 5120 × 248192` | 1 | 448 / 3 |
| LM head | wgrad | `248192 × 5120 × 4096` | 1 | 38800 / 270 |

GB200 历史 head dim 256 的 QKV forward/dgrad/wgrad 分别为 **12 / 3 / 15** 波，QKV 宽度 14336。Attention O 为 **5 / 7 / 7** 波，输入宽度 6144。新 trace 重算的波次应使用实际 kernel 的 launch 属性及可用 SM 配额。 历史训练报告的 SHA-256 分别为 H800 `49afb19be67ae54577bbd62df75d84318d1a6f73204ea4c2146cefb372f6d171` 与 GB200 `8959d80b662d1916bb92968e28802a71491ba8d25dc5403cb3826b75bf9b7358`。

### 推荐先测的三个形状

| 微基准参数 | 代表算子 | `M × N × K` | 选取原因 |
| --- | --- | --- | --- |
| `attn-out` | Attention O forward | `4096 × 5120 × 3072` | 每层的短 GEMM，H800 trace rank 0 p50 约 211 µs |
| `mlp-fc2` | MLP down forward | `4096 × 5120 × 17408` | 长 K、窄输出，GB200 实测 3 波，H800 rank 0 p50 约 913 µs |
| `mlp-fc1` | MLP gate + up forward | `4096 × 34816 × 5120` | 每层的大宽度 GEMM，GB200 实测 29 波，H800 rank 0 p50 约 1984 µs |

## 运行 02

训练脚本与 01 共用模型、调度和 RMSNorm SM margin。两者都在前向与反向给通信留 SM，GB200 4 卡每卡留 8 个，Hopper 4 卡留 4 个，Hopper 8 卡留 2 个。FSDP-3 共用 DP communicator，反向保持 `RS → 梯度 shard add → 后续 AG`。训练每步 4 个 microbatch，30 步。默认依次扫 AG 和 RS 的相同 pause 值 `0,256,1024,2048,4096`。可重复传 `--pause AG,RS` 隔离其中一项，或验证微基准挑出的组合。

微基准复用现有的 [comm influence on GEMM](../../../gb200/nvls-collective-gemm-background/run_benchmark.sh)。每个形状先跑纯 GEMM，再对每个 pause 值分别跑 AG+GEMM 和 RS+GEMM。各组都保留相同的 Green Context 分区，通信发射各 1 CTA，实际物理分区大小见 `green_partition_sms`。GEMM 使用 BF16 `X @ Wᵀ`，每轮执行 4 次，共 10 个测量轮。AG 用 612 MiB BF16 输出，RS 用 1224 MiB FP32 SUM 输入，取自 H800 4K trace 中间层约 611.6 MiB / 1223.2 MiB 的每卡通信。GPU trace 记录实际 GEMM kernel 和重叠，训练用 TE，微基准用 `torch.mm`。

使用已经编译的 `libnccl.so.2`，版本后缀为 `2.32.3-multimem-ag-rs`。GB200 使用 `build`，Hopper 使用 `build-sm_90`。以 `--nccl-lib` 或 `NCCL_LIB` 指定现有安装。新版在 STMC 和 LDMC 分别读取 `NCCL_SYM_AG_STMC_PAUSE_CYCLES` 与 `NCCL_SYM_RS_LDMC_PAUSE_CYCLES`，01 和 02 可用同一个 `--nccl-lib` 参数固定运行库。训练以已安装的支持 symmetric MemPool 的 Bridge/PyTorch 环境启动，按 01 指定 `MEGATRON_LM_DIR`。微基准需要 CUDA 13 Green Context 和 Nsight Systems。[Pause 构建说明](../../../../install/install-nccl-2.32.3-multimem-ag-rs.sh) · [Green Context 分区规则](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/green-contexts.html)

```bash
study=examples/scale-down/03-comm-observation/01-fsdp3-influnce-on-gemm
export MEGATRON_LM_DIR=/path/to/megatron-lm
export NCCL_LIB=/path/to/compiled/libnccl.so.2

# 训练，按可见型号默认 GB200 4 卡或 Hopper 8 卡
bash "$study/02_single_sm_with_pause_benefit.sh" --dry-run
bash "$study/02_single_sm_with_pause_benefit.sh"
bash "$study/02_single_sm_with_pause_benefit.sh" --profile nsys --pause 0,0 --pause 1024,0 --pause 0,1024

# 独立微基准，在对应 GPU 主机上运行
bash "$study/02_gb200_comm_influence_on_gemm.sh"
bash "$study/02_hopper_comm_influence_on_gemm.sh"
bash "$study/02_hopper_comm_influence_on_gemm.sh" --gpus 4 --gemm mlp-fc2 --pauses 0,1024,4096
```

两个微基准入口都可用 `--dry-run`。训练和微基准的产物分别在实验结果根目录的 `02-single-sm-with-pause/` 和 `02-gemm-pause/` 下，可用 `RESULTS_ROOT` 指定根目录。

## 如何判断能否接近零影响

1. 核对 `2.32.3-multimem-ag-rs` 运行库、实际 STMC/LDMC kernel、每卡 1 CTA 和 pause 值。训练 trace 检查 RMSNorm 与通信有实际重叠机会，并检查后续 backward AG 在 GPU 上执行前等待 RS 后的 add 完成。
2. 在同 rank、同 GEMM kernel 与配额下，用纯 GEMM 基线比较批次 `gemm_ms` 和全重叠单 kernel 的耗时。用 NVLink user-data 计数确认采样窗口内正在传数据，使用 CUDA event 与 Nsight GPU 区间分别统计整轮和单 kernel。对各平台、形状和 AG/RS 至少独立重复三轮。全重叠样本的耗时差及重复测量的不确定范围均落在 ±1% 内时，记作该形状与通信模式下的近零影响。
3. 同时记录逻辑带宽 `完整 buffer bytes / 最慢 rank 完成时长`、并跑整轮 `makespan_ms` 和训练中暴露在 GEMM 外的通信或等待。用关闭 profiler 的 iteration 11–30 中位步耗时，比较同库、同 1 CTA 的 `0,0` 组和每个 pause 组合。只有稳态步耗时改善超过重复波动，才计为训练净收益。
