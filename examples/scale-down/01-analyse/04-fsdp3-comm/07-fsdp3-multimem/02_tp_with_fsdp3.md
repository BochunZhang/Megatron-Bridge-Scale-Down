# TP 与 FSDP-3 Multimem

单机至少有 8 张可见 GPU 时启动。固定使用 8 个 rank，`TP=2`、`DP=4`、`PP=CP=EP=1`，三组均开启 sequence parallelism（SP）。SuperPOD 作业申请同一节点的 8 张 H800。

| Case | DP 实现 | TE TP overlap | 参数 all-gather |
| --- | --- | --- | --- |
| `01-ddp-tp-overlap-optimizer-ag` | Megatron DDP + distributed optimizer | 开 | `optimizer.step()` 中更新参数后同步执行 |
| `02-fsdp3-tp` | Megatron FSDP-3 | 关 | FSDP 逐层预取，DP 通信请求 multimem |
| `03-fsdp3-tp-overlap` | Megatron FSDP-3 | 开 | FSDP 逐层预取，DP 通信请求 multimem |

三组共用 Qwen3.5-27B 的 8 层 full-attention 裁剪模型，head dim 128，seq 4096，MBS 1，GBS 16，每步 4 个 microbatch。DDP 默认使用 eager。FSDP-3 启用 `--persistent` 后默认捕获 `full_iteration`，可传 `--cuda-graph off` 对照。使用 `--launch-comm-first` 时走 eager。用 mock data 训练 10 步，在 `[7, 8)` 采集 Nsight Systems CUDA/NVTX 时间线。两个 FSDP-3 case 使用相同的高优先级 DP stream、对称注册、Multimem AG/RS 和反向 AG 调度。

默认使用 FP8 Linear 和 FP8 DPA。传入 `--bf16` 后，三个 case 均使用 BF16 Linear、BF16 DPA 和 BF16 参数 all-gather。两套精度均使用 cuDNN fused attention 和 BF16 梯度 reduce-scatter。

## 运行

从仓库根目录启动。运行环境需要支持 TP overlap 的 Transformer Engine、支持 STMC/LDMC 的 NCCL 2.32.3，以及包含对应 FSDP-3 调度实现的 Megatron-Core。通过 `MEGATRON_LM_DIR` 选择 MCore 源码。Hopper 上的 persistent FSDP 用例按通信 grid 的总 CTA 数设置 `NVTE_BWD_LAYERNORM_SM_MARGIN`。TP2 × DP4 默认串行复用 4 个 CTA，开启 `--fsdp3-ag-rs-overlap` 后为 4 + 4 = 8。指定 `NCCL_SYM_CTAS=c` 时分别为 c 和 2c。DDP 对照保留外部设置。

可设置 `RESULTS_ROOT` 指定产物根目录，或传 `--dry-run` 展开命令。默认依次运行三组，传 `--fsdp3-tp-overlap-only` 只运行 Case 3。各组分别保存 `command.txt`、`config.yaml`、`train.log` 和原始 `.nsys-rep`。

```bash
cases=examples/scale-down/01-analyse/04-fsdp3-comm/07-fsdp3-multimem
bash "$cases/02_tp_with_fsdp3.sh"
bash "$cases/02_tp_with_fsdp3.sh" --bf16
```

## 持久通信对照

`--persistent` 只切换后两组 FSDP-3 case。首轮完成对称注册后，上一层 RS 与下一层预取 AG 按此顺序共享一次 launch。梯度累加流可以在对应 RS 完成后执行 add。`--launch-comm-first` 单独控制计算流等待启动事件。需要更新 Megatron-LM 和 NCCL 补丁，见[安装与运行说明](../../../../../install/README-nccl-2.32.3-persistent-multimem-ag-rs.md)。

以下命令在单机 H800 上测量 BF16 和 FP8 训练，两种精度都使用 BF16 RS。第一条命令在 4 卡或 8 卡分配上测量 TP1，后两条在 8 卡分配上只测量 TP2 + SP + TP overlap。

```bash
bash "$cases/01_baseline.sh" --bf16-rs-only --persistent --launch-comm-first
bash "$cases/02_tp_with_fsdp3.sh" --fsdp3-tp-overlap-only --persistent --launch-comm-first --bf16
bash "$cases/02_tp_with_fsdp3.sh" --fsdp3-tp-overlap-only --persistent --launch-comm-first
```

## 验收

- 所选各组均完成 10 步、loss 有限，并且各自生成非空 `.nsys-rep`。核对 TP/DP/SP、TP overlap、Linear 和 DPA 精度。
- Case 1 核对 DP 参数 AG 位于 `optimizer_step` 的 NVTX 范围内。Case 2 和 3 检查 `average_in_collective=true`。原版路径核对 `AllGather_STMC` 和 `ReduceScatter_LDMC_avg_bf16`。使用 `--persistent` 时核对 `ncclSymkDevKernel_Persistent_Multimem_Kernel`，并区分未配对的 DP collectives 与 TP 通信。
- 对每个 rank 的 `multimem/rank-*.csv` 检查 RS 的 `dtype=9`、`op=4` 和每个 ticket 的 CTA 编号集合。Hopper 上 DP4 应为 0–3，DP8 应为 0–1。检查通信流没有独立的梯度预乘。切换预缩放 SUM 与归约后 AVG 时需要复核损失和梯度数值。
- 比较 Case 2 和 3 的 TP 通信与 GEMM 重叠、DP AG/RS 与 TP 通信重叠，以及迭代时间。
