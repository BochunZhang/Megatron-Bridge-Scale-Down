# TP 与 FSDP-3 Multimem

单机至少有 8 张可见 GPU 时启动。固定使用 8 个 rank，`TP=2`、`DP=4`、`PP=CP=EP=1`，三组均开启 sequence parallelism（SP）。SuperPOD 作业申请同一节点的 8 张 H800。

| Case | DP 实现 | TE TP overlap | 参数 all-gather |
| --- | --- | --- | --- |
| `01-ddp-tp-overlap-optimizer-ag` | Megatron DDP + distributed optimizer | 开 | `optimizer.step()` 中更新参数后同步执行 |
| `02-fsdp3-tp` | Megatron FSDP-3 | 关 | FSDP 逐层预取，DP 通信请求 multimem |
| `03-fsdp3-tp-overlap` | Megatron FSDP-3 | 开 | FSDP 逐层预取，DP 通信请求 multimem |

三组共用 Qwen3.5-27B 的 8 层 full-attention 裁剪模型，head dim 128，seq 4096，MBS 1，GBS 16，每步 4 个 microbatch。关闭 CUDA Graph，用 mock data 训练 10 步，在 `[7, 8)` 采集 Nsight Systems CUDA/NVTX 时间线。两个 FSDP-3 case 使用相同的高优先级 DP stream、对称注册、Multimem AG/RS 和反向 AG 调度。

默认使用 FP8 Linear 和 FP8 DPA。传入 `--bf16` 后，三个 case 均使用 BF16 Linear、BF16 DPA 和 BF16 参数 all-gather。两套精度均使用 cuDNN fused attention 和 BF16 梯度 reduce-scatter。

## 运行

从仓库根目录启动。运行环境需要支持 TP overlap 的 Transformer Engine、支持 STMC/LDMC 的 NCCL 2.32.3、Nsight Systems，以及包含反向 AG 调度字段的 Megatron-Core。SuperPOD 使用与上一轮相同的 MCore `f47c0ac862dccd40d316d982eaf715f348d3006c`，在启动前设置 `MEGATRON_LM_DIR`，并沿用 `NVTE_BWD_LAYERNORM_SM_MARGIN=2`。

```bash
bash examples/scale-down/01-analyse/04-fsdp3-comm/07-fsdp3-multimem/02_tp_with_fsdp3.sh
bash examples/scale-down/01-analyse/04-fsdp3-comm/07-fsdp3-multimem/02_tp_with_fsdp3.sh --bf16
```

可设置 `RESULTS_ROOT` 指定产物根目录，也可传 `--dry-run` 展开命令。三组顺序运行，分别保存 `command.txt`、`config.yaml`、`train.log` 和原始 `.nsys-rep`。任一组失败时，作业仍尝试其余组，并在结束时返回失败。

## 持久通信对照

`--persistent` 只切换后两组 FSDP-3 case，默认 RS → AG。首轮完成对称注册后，上一层 RS 与下一层预取 AG 共享一次 launch，再执行梯度累加。`--launch-comm-first` 单独控制计算流等待启动事件。两个参数可以组合。需要更新 Megatron-LM 和 NCCL 补丁，见[安装与运行说明](../../../../../install/README-nccl-2.32.3-persistent-multimem-ag-rs.md)。

## 验收

- 三组均完成 10 步、loss 有限，并且各自生成非空 `.nsys-rep`。检查配置中的 TP/DP/SP 和 TP overlap 开关。
- Case 1 核对 DP 参数 AG 位于 `optimizer_step` 的 NVTX 范围内。Case 2 和 3 默认按 rank 查证 `AllGather_STMC` 和 `ReduceScatter_LDMC`。使用 `--persistent` 时还应在稳定反向阶段看到 `ncclSymkDevKernel_Persistent_AllGather_STMA_ReduceScatter_LDMC_sum_bf16`，并区分未配对的 DP collectives 与 TP 通信。
- BF16 对照核对 Linear 和 DPA 的计算精度、参数 AG 的 BF16 dtype，以及 RS 的 BF16 SUM kernel。
- 比较 case 2 和 3 的 TP 通信与 GEMM 重叠、DP AG/RS 与 TP 通信重叠，以及迭代时间。
