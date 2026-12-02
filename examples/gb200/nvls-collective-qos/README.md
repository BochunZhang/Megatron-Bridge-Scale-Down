# 4 卡 AG 与 NCCL-EP

在同一台 GB200 的四张 NVLink GPU 上，对照 MoE 单跑、AG 与 dispatch 同时放行、AG 在专家计算完成后与 combine 同时放行。AG 使用对称窗口和高优先级流，固定运行 `AllGather_STMC`。NCCL-EP 使用独立 communicator 和普通优先级流。每卡用固定 seed 生成 4096 个 BF16 token 的路由，每卡 16 个专家，共 64 个，top-k=10。专家执行 hidden=8192、FFN=2048 的 grouped SwiGLU 前向。三组复用相同的输入、路由和权重。

激活 PyTorch 2.13、启用了 NCCL-EP 的 TE 2.21 和 NCCL 2.32.3 环境，在仓库根目录运行。

```bash
qos=examples/gb200/nvls-collective-qos/03-ag-nccl-ep.sh
bash "$qos" --profile none
bash "$qos" --profile nsys
```

## Green Context

加 `--green-ag` 后，AG 使用独立 SM 分区，dispatch、专家 GEMM 和 combine 都使用剩余 SM 分区。MoE 单跑时 AG 分区空闲，因此三组的 MoE SM 配额一致。专家 GEMM 使用 PyTorch 的 BF16 grouped GEMM，在当前 CUDA stream 上发起。裸 `--green-ag` 按 NCCL CTA 模型自动选择分区，也可以显式指定驱动支持的 SM 数。

```bash
bash "$qos" --profile none --green-ag
bash "$qos" --profile nsys --green-ag 8
```

Green Context 复用 GEMM 对照的 CUDA helper，需 CUDA 13.0 或更新的 toolkit 和驱动以及 C++ 编译器。可用 `CUDA_HOME` 和 `CXX` 指定工具链。每个 rank 的 `green_partition_sms` 记录实际分区，`ag` 和 `remaining` 分别对应 AG 和 MoE。两个分区仍共享 HBM 和 NVLink。[Green Context 实现说明](../nvls-collective-gemm-background/README.md#green-context-通信隔离)

## 结果

每组默认测 10 轮，AG 完整输出为每卡 1024 MiB。使用 `--rounds` 和 `--size-mib` 调整，`--dry-run` 可预览命令。结果默认写入 `results/gb200/nvls-collective-qos/03-ag-nccl-ep/`，可用 `--output-dir` 指定。

`summary.json` 汇总各组最慢 rank 的阶段耗时。对于 CUDA event 区间相交的样本，按同 rank、同轮与 MoE 单跑配对，`median_paired_slowdown` 大于 1 表示变慢。`timings.rank*.json` 保存逐轮耗时、路由计数和 SM 分区。以 `--profile none` 比较耗时，用 `trace.nsys-rep` 的 `nvls-moe/…/ag`、`dispatch`、`experts` 和 `combine` NVTX 区间核对 kernel 的执行 context 和重叠。
