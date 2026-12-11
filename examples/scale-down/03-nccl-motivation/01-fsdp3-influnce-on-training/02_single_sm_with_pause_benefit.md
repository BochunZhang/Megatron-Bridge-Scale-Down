# FSDP-3 单 SM Multimem Pause 训练实验

把 `AllGather_STMC` 和 `ReduceScatter_LDMC` 各固定为每卡 1 CTA，测量每个 warp 发完完整 4 KiB tile 后的 pause 对 GEMM 耗时、通信尾部和稳态训练步耗时的影响。训练沿用 [01 的 4K 配置](01_single_sm_benefit.md)。独立测量见 [GEMM 微基准](../02-fsdp3-influnce-on-gemm/README.md)。

## 运行

训练脚本与 01 共用模型、调度和 RMSNorm SM margin。两者都在前向与反向给通信留 SM，GB200 4 卡每卡留 8 个，Hopper 4 卡留 4 个，Hopper 8 卡留 2 个。FSDP-3 共用 DP communicator，反向保持 `RS → 梯度 shard add → 后续 AG`。梯度 RS 默认用 BF16 SUM，传 `--grad-comm-dtype fp32` 可切换为 FP32 SUM。训练每步 4 个 microbatch，30 步。默认依次扫 AG 和 RS 的相同 pause 值 `0,256,1024,2048,4096`。可重复传 `--pause AG,RS` 隔离其中一项，或验证微基准挑出的组合。

使用已经编译的 `libnccl.so.2`，版本后缀为 `2.32.3-multimem-ag-rs`。GB200 使用 `build`，Hopper 使用 `build-sm_90`。以 `--nccl-lib` 或 `NCCL_LIB` 指定现有安装。新版在 STMC 和 LDMC 分别读取 `NCCL_SYM_AG_STMC_PAUSE_CYCLES` 与 `NCCL_SYM_RS_LDMC_PAUSE_CYCLES`，01 和 02 可用同一个 `--nccl-lib` 参数固定运行库。训练以已安装的支持 symmetric MemPool 的 Bridge/PyTorch 环境启动，按 01 指定 `MEGATRON_LM_DIR`。[Pause 构建说明](../../../../install/install-nccl-2.32.3-multimem-ag-rs.sh)

```bash
study=examples/scale-down/03-nccl-motivation/01-fsdp3-influnce-on-training
export MEGATRON_LM_DIR=/path/to/megatron-lm
export NCCL_LIB=/path/to/compiled/libnccl.so.2

# 按可见型号默认 GB200 4 卡或 Hopper 8 卡。Hopper 4 卡加 --gpus 4。
bash "$study/02_single_sm_with_pause_benefit.sh" --dry-run
bash "$study/02_single_sm_with_pause_benefit.sh"
bash "$study/02_single_sm_with_pause_benefit.sh" --grad-comm-dtype fp32
bash "$study/02_single_sm_with_pause_benefit.sh" --pause 0,0 --pause 1024,0 --pause 0,1024
bash "$study/02_single_sm_with_pause_benefit.sh" --profile none
```

每组默认用 Nsight Systems 2026.6.1 采集训练日志的 iteration 13，步耗时对照用 `--profile none`。结果写入 `results/03-nccl-motivation/01-fsdp3-influnce-on-gemm/02_single_sm_with_pause_benefit/`。指定 `RESULTS_ROOT` 后仍沿用 `03-nccl-motivation/01-fsdp3-influnce-on-gemm/02_single_sm_with_pause_benefit/` 子路径。

## 验收与解读

1. 核对 `2.32.3-multimem-ag-rs` 运行库、实际 STMC/LDMC kernel、每卡 1 CTA 和 pause 值。训练 trace 检查 RMSNorm 与通信有实际重叠机会，并检查后续 backward AG 在 GPU 上执行前等待 RS 后的 add 完成。
2. 记录训练中暴露在 GEMM 外的通信或等待。用关闭 profiler 的 iteration 11–30 中位步耗时，比较同库、同 1 CTA 的 `0,0` 组和每个 pause 组合。只有稳态步耗时改善超过重复波动，才计为训练净收益。
