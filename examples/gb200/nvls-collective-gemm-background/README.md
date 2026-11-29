# GB200 上 AG 和 RS 与背景 GEMM 的重叠

在同一台 GB200 主机、同一 NVLink multicast 域选卡，每卡一个 rank。AllGather 和 ReduceScatter 使用各自的 NCCL communicator、对称内存 window 和高优先级 CUDA stream。实际 kernel 必须是 `AllGather_STMC` 和 `ReduceScatter_LDMC`。

每组预热后采 10 轮。每轮把一次 AG、一次 RS 和可选的 10 次 BF16 GEMM 先排入各自的流，再从同一个 CUDA event 放行。通信先入队，GEMM 在普通优先级流运行。各 rank 等待本轮全部工作结束后才进入下一轮。CUDA stream priority 影响 CTA 调度，实际通信和计算的重叠由 trace 校验。 [CUDA stream priority](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__STREAM.html) · [NCCL 多 communicator 并发](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/communicators.html#using-multiple-nccl-communicators-concurrently)

## 运行

在仓库根目录使用已激活的 GB200 CUDA PyTorch 环境。需要 PyTorch 的 NCCL symmetric memory pool 支持、NCCL 2.32.3 或兼容构建，以及支持 GPU Metrics 的 Nsight Systems。默认查找仓库根目录下的 `NsightSystems-2026.6.1/bin/nsys`，可用 `--nsys` 或 `NSYS_BIN` 覆盖。启动账户要能采集 GPU 性能计数器，并能执行 `nvidia-smi --reset-gpu-clocks`。启动器在每组开始前对所选 GPU 显式解锁并保存命令输出。 [GPU Metrics 权限](https://docs.nvidia.com/nsight-systems/UserGuide/index.html#gpu-metrics)

```bash
bash examples/gb200/nvls-collective-gemm-background/run_benchmark.sh --gpus 0,1,2,3
```

默认依次跑无 GEMM 和有 GEMM 两组。每卡 AG 输出和 RS 输入各为 1 GiB。矩阵形状按 `M,N,K` 设置，默认 `4096,8192,7168`，对应 `[4096,7168] × [7168,8192]`。GPU 指标默认以 20 kHz 采样。下面单跑有 GEMM 组，并显式使用指定的 NCCL 及 50 kHz 采样。

```bash
bash examples/gb200/nvls-collective-gemm-background/run_benchmark.sh \
    --gpus 0,1,2,3 --gemm --gemm-shape 4096,8192,7168 --size-mib 1024 --sample-khz 50 \
    --nccl-lib nccl/nccl-2.32.3/build/lib/libnccl.so.2
```

`--no-gemm` 单跑通信对照。`--dry-run` 查看对应的解锁、采集和分析命令。`--metrics-set` 可替换默认 GB200 GPU 指标配置。

## 结果

每组在 `results/gb200/nvls-collective-gemm-background/` 下创建独立目录。目录名包含通信量、GEMM 模式与形状、采样率（kHz）、GPU 数和 `yymmdd-hhmmss` 时间戳。

- `summary.json` 汇总 RS 和 AG 的逻辑带宽及重叠情况。`rounds.csv` 保存逐轮测量。逻辑带宽以每卡完整 RS 输入或 AG 输出的字节数除以用时，单位为十进制 GB/s。
- `gpu_metrics.csv` 保存采样窗口内的 HBM 读写、NVLink 收发吞吐及带宽占比。默认 GB200 指标集从 DRAM sector 和 NVLink 用户数据字节数计算设备级吞吐。计数包含窗口内的全部活动。
- `trace.nsys-rep`、`trace.sqlite`、NCCL 日志和各 rank 的 CUDA event 计时一起保留，便于核对实际选核、时间重叠及采样覆盖。
