# FSDP-3 Multimem AG/RS 单 SM 实验

在同一组 GPU 上测量把参数 all-gather（AG）和梯度 reduce-scatter（RS）同时限制到每卡 1 CTA 后，FSDP-3 的稳态训练步是否变快。GB200 四卡还测量 AG 和 RS 各用每卡 2 CTA 的配置。CTA 数减少时，GEMM 可能获得更多 SM 资源，AG/RS 也可能变长。用端到端步耗时判断净收益，用 GPU 时间线解释收益或回退。

## 对照组

| Case | 数据并行 | Symmetric kernel | CTA 数 | 参数 AG 时间 |
| --- | --- | --- | --- | --- |
| `fsdp3-default` | Megatron FSDP-3 | `AllGather_STMC` / `ReduceScatter_LDMC` | NCCL 默认调优 | Forward 和 backward 逐层预取 |
| `fsdp3-1cta` | Megatron FSDP-3 | `AllGather_STMC` / `ReduceScatter_LDMC` | AG 和 RS 各 1 CTA/GPU | 同上 |
| `fsdp3-2cta` | Megatron FSDP-3（GB200 四卡） | `AllGather_STMC` / `ReduceScatter_LDMC` | AG 和 RS 各 2 CTA/GPU | 同上 |
| `ddp-forward-overlap` | Megatron DDP + distributed optimizer | `AllGather_STMC` / `ReduceScatter_LDMC` | NCCL 默认调优 | 下一步第一个 microbatch 的 forward 预取参数 bucket |

- FSDP-3 各组让 AG 和 RS 共用 DP communicator，并设置 `ddp.fsdp3_all_gather_after_previous_layer_gradient_accumulation=true`。在同一 communicator 上已提交的 RS 之后，反向参数 AG 等待对应的本地梯度 shard `add` 完成。Forward 的预取仍可和计算重叠。
- DDP 使用 `--fsdp ddp --ddp-overlap --symmetric --multimem`。关闭 `overlap_param_gather_with_optimizer_step`，由 forward pre-hook 等待当前 bucket 并发起后续 bucket 的 AG。Distributed optimizer 提供参数 AG 和梯度 RS，DDP 在初始化时注册这两个通信 buffer。
- `fsdp3-default` 和 DDP 组设置 `NCCL_SYM_CTAS=0`。固定 CTA 的 FSDP-3 组按组名设置为 1 或 2。该值覆盖 NCCL 2.32.3 symmetric kernel 的 CTA 调优，作用域是当前进程的 symmetric kernel。启动器固定 `NCCL_SYM_NOWIN_ENABLE=0`，采集时核对 AG/RS 以外的 collective 是否也改变了 kernel 或 grid。两个目标 kernel 需要 NVLS 和对称注册的通信 buffer。[NCCL 用户缓冲区注册](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/bufferreg.html)

## 固定配置

沿用 Qwen3.5-27B dense recipe，保留 8 层 full attention，attention head dim 128，序列长度 **4096**。各组都用 mock data、BF16 计算和参数 AG，梯度 RS 默认用 BF16 SUM。`--grad-comm-dtype fp32` 可将全部 FSDP-3 组和 DDP 对照的梯度 RS 切换为 FP32 SUM。固定 `TP=PP=CP=EP=1`，关闭 CUDA Graph、重计算和 offload，使用相同的 DP stream 优先级、随机种子和 GPU 时钟策略。Transformer Engine RMSNorm 前向和反向均预留 SM，GB200 4 卡每卡留 8 个，Hopper 4 卡留 4 个，Hopper 8 卡留 2 个。同一硬件上的各组使用同一个 margin。

| 单节点配置 | 默认 / 参数 | DP | MBS | GBS | 每 rank 每步 microbatch |
| --- | --- | ---: | ---: | ---: | ---: |
| GB200 4 GPU | 默认或 `--gpus 4` | 4 | 1 | 16 | 4 |
| Hopper 8 GPU | 默认或 `--gpus 8` | 8 | 1 | 32 | 4 |
| Hopper 4 GPU | `--gpus 4` | 4 | 1 | 16 | 4 |

## 运行

从 Megatron-Bridge 根目录，在同一节点分配参与实验的 GPU，并确认它们处于同一支持 NVLS 的 NVLink 域。启动器按可见 GPU 型号选择默认卡数，GB200 单节点上限为 4 张。使用支持 NCCL symmetric MemPool 注册的 PyTorch 和 NCCL 2.32.3。`MEGATRON_LM_DIR` 指向包含反向 AG 等待开关的 MCore，例如 `core_v0.19.0_scale_down` 上的 `a3b3d507403b5aa7e20d4f89c413705c496357e3`。H800 使用同一节点的 GPU 配额和已有的 CUDA/PyTorch 环境。[Hopper PyTorch 构建脚本](../../../../install/install-torch-2.13.0-nccl-2.32.3-hopper.sh)

```bash
export MEGATRON_LM_DIR=/path/to/megatron-lm
study=examples/scale-down/03-nccl-motivation/01-fsdp3-influnce-on-training/01_single_sm_benefit.sh

# GB200 4 GPU 或 Hopper 8 GPU
bash "$study" --dry-run
bash "$study"
bash "$study" --profile none
bash "$study" --grad-comm-dtype fp32

# Hopper 4 GPU
bash "$study" --gpus 4
bash "$study" --gpus 4 --profile none
```

脚本按表中顺序逐组运行，每组 30 个训练 step。默认用 Nsight Systems 2026.6.1 采集训练日志的 iteration 13。用 `NSYS_BIN` 指定 Nsight Systems 路径，做步耗时对照时传 `--profile none`。结果按平台和卡数写入 `results/03-nccl-motivation/01-fsdp3-influnce-on-gemm/01_single_sm_benefit/`。指定 `RESULTS_ROOT` 后仍沿用 `03-nccl-motivation/01-fsdp3-influnce-on-gemm/01_single_sm_benefit/` 子路径。各组保存 `command.txt`、`launch.json`、`config.yaml`、`run_info.txt`、`train.log`，采集组还保存 `.nsys-rep`。 [Bridge 公共启动器](../../01-analyse/04-fsdp3-comm/run_pretrain_fsdp3.sh)

## 验收与解读

1. 每组训练完成 30 步且 loss 有限。FSDP-3 各组对齐模型、batch、精度与调度，并核对 `run_info.txt` 的 `nccl_sym_ctas` 及 `command.txt` 里的两项 RMSNorm SM margin。记录 GPU 拓扑、时钟策略、Bridge/MCore SHA 和实际加载的 NCCL 版本。[NCCL 版本检查脚本](../../../../install/probe-torch-nccl-version.sh)
2. 在稳态 GPU 时间线上逐 rank 核对训练 AG 为 `AllGather_STMC`、RS 为 `ReduceScatter_LDMC`。确认 `fsdp3-1cta` 和 `fsdp3-2cta` 中两类 launch 的 `gridX × gridY × gridZ` 分别为 1 和 2，并记录默认组按消息大小实际选择的 CTA 数。若稳态 AG/RS 回退到 Ring 或 copy engine，将该次结果标为无效。目标 launch 网格有差异才形成 CTA 对照。如果其他 collective 的 kernel 或 grid 也发生变化，将步耗时差异归因于进程级 symmetric CTA 限制。
3. 在 FSDP-3 各组检查 `RS 完成 → 梯度 shard add 完成 → 后续 backward AG`，以 GPU kernel 起止时间和 stream 依赖为准。在 DDP 上检查第一 microbatch 的 forward 中后续 bucket AG 与 GEMM 的实际重叠，同时核对梯度 RS。
4. 对每种 GPU 配置用 `--profile none` 串行重复至少 3 轮。每轮取 iteration 11–30 的 `elapsed time per iteration (ms)` 中位数，报告各轮离散程度和各固定 CTA 组相对 `fsdp3-default` 的配对加速比。吞吐按 `4096 × GBS / step 秒数` 报告。只有步耗时改善超过重复测量波动，才判断有稳态收益。
5. 按方向、层、算子和 GEMM shape 对齐 FSDP-3 各组，分别统计与 AG 或 RS 重叠的 GEMM 耗时、AG/RS 时长和依赖等待。GEMM 提速与通信等待变化共同解释总步耗时。DDP 的 bucket 调度、通信次数和参数驻留与 FSDP-3 有差异，作为 forward AG overlap 的训练参照。
