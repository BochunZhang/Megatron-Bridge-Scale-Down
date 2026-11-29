# GB200 上 AG 和 RS 与背景 GEMM 的重叠

每台 GB200 host 固定使用 4 张 GPU，每卡一个 rank。所有 GPU 必须在同一 NVLink multicast 域。多机运行要求 MNNVL 和 IMEX 可用。AllGather 和 ReduceScatter 使用各自的 NCCL communicator、对称内存 window 和高优先级 CUDA stream。实际 kernel 必须是 `AllGather_STMC` 和 `ReduceScatter_LDMC`。 [NCCL MNNVL 设置](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html#nccl-mnnvl-enable)

每组预热后采 10 轮。每轮把一次 AG、一次 RS 和可选的 BF16 GEMM 先排入各自的流，再从同一个 CUDA event 放行。有 GEMM 组默认每轮执行 20 次 GEMM，可用 `--gemm-count` 调整。通信先入队，GEMM 在普通优先级流运行。各 rank 等待本轮全部工作结束后才进入下一轮。CUDA stream priority 影响 CTA 调度，实际通信和计算的重叠由 trace 校验。 [CUDA stream priority](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__STREAM.html) · [NCCL 多 communicator 并发](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/communicators.html#using-multiple-nccl-communicators-concurrently)

## 运行

在仓库根目录使用已激活的 GB200 CUDA PyTorch 环境。需要 PyTorch 的 NCCL symmetric memory pool 支持、NCCL 2.32.3 或兼容构建，以及支持 GPU Metrics 的 Nsight Systems。默认查找仓库根目录下的 `NsightSystems-2026.6.1/bin/nsys`，可用 `--nsys` 或 `NSYS_BIN` 覆盖。启动账户要能采集 GPU 性能计数器，并能执行 `nvidia-smi --reset-gpu-clocks`。启动器在每组开始前对所选 GPU 显式解锁并保存命令输出。 [GPU Metrics 权限](https://docs.nvidia.com/nsight-systems/UserGuide/index.html#gpu-metrics)

```bash
bash examples/gb200/nvls-collective-gemm-background/run_benchmark.sh --gpus 4
```

默认依次跑无 GEMM 和有 GEMM 两组。每卡 AG 输出和 RS 输入各为 1 GiB。矩阵形状按 `M,N,K` 设置，默认 `4096,8192,7168`，对应 `[4096,7168] × [7168,8192]`。GPU 指标默认以 20 kHz 采样。下面单跑有 GEMM 组，每轮执行 32 次 GEMM，使用指定的 NCCL 及 50 kHz 采样。

```bash
bash examples/gb200/nvls-collective-gemm-background/run_benchmark.sh \
    --gpus 4 --gemm --gemm-count 32 --gemm-shape 4096,8192,7168 --size-mib 1024 --sample-khz 50 \
    --nccl-lib nccl/nccl-2.32.3/build/lib/libnccl.so.2
```

`--no-gemm` 单跑通信对照。`--dry-run` 查看对应的解锁、采集和分析命令。`--metrics-set` 可替换默认 GB200 GPU 指标配置。

### 多 host

`--gpu` 和 `--gpus` 都指定总卡数。例如 `--gpu 16` 是 4 个 host。每台 host 各运行一次相同的命令，使用相同的 master 地址、端口和实验参数，并将 `--node-rank` 分别设为 0、1、2、3。

```bash
bash examples/gb200/nvls-collective-gemm-background/run_benchmark.sh --gpu 16 \
    --node-rank "$NODE_RANK" --master-addr "$MASTER_ADDR" --master-port 29500
```

启动器也读取调度器提供的 `NODE_RANK` 或 `RANK`，以及 `MASTER_ADDR` 或 `DLC_MASTER_ADDR`。`MASTER_PORT` 可设置基准端口。前一个端口用来交换统一的时间戳，无 GEMM 组和有 GEMM 组使用基准端口及其下一个端口。需要时可设置 `GLOO_SOCKET_IFNAME` 和 `NCCL_SOCKET_IFNAME`。通信量必须能均分为总卡数个 BF16 shard，例如 12 卡可用 `--size-mib 1023`。

## 结果

每组在 `results/gb200/nvls-collective-gemm-background/` 下创建独立目录。目录名包含通信量、GEMM 模式、次数与形状、采样率（kHz）、GPU 数和 `yymmdd-hhmmss` 时间戳。`.nsys-rep` 文件名还带 host 编号，例如 `ag-rs-1024MiB-gemm-gemms20-mnk4096x8192x7168-20kHz-gpu16-261129-190505-node0.nsys-rep`。打开报告后，各 rank 的 NVTX 时间线上都能看到覆盖采集轮次的 `nvls-gemm-case/<报告名>` 标注。

- `collective_bandwidth.json` 汇总全局 RS 和 AG 带宽。每轮取所有 rank 从本地起跑 event 到该 collective 完成的最长时长，用每卡完整 RS 输入或 AG 输出的字节数除以该时长，单位为十进制 GB/s。
- 每台 host 各采一份 Nsight trace。多机结果按 `node0/`、`node1/` 等落盘，全局带宽文件在 `node0/`。每台 host 的 `summary.json` 和 `rounds.csv` 保存本机采样的带宽与重叠。用于这些统计的 Nsight 时间戳来自同一台 host。
- 默认指标集在报告的 GPU Metrics 下显示 `NVLink RX User Data` 和 `NVLink TX User Data`。每个方向的 request 和 response 都有 `Bytes`、`GB/s` 和 `Throughput %`。
- `gpu_metrics.csv` 保存采样窗口内的 HBM 读写、NVLink 收发吞吐及带宽占比。分析按方向合计 request 和 response 字节数，NVLink 占比相对于 GB200 每方向 900 GB/s。计数包含窗口内的全部活动。
- `.nsys-rep`、`trace.sqlite`、NCCL 日志和各 rank 的 CUDA event 计时一起保留，便于核对实际选核、时间重叠及采样覆盖。
