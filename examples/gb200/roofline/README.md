# GB200 FP32 输出 GEMM roofline

每种采集遍历 BF16、MXFP8 和 NVFP4 输入，共 90 组。两条 sweep 的变量均为 2⁰ 到 2¹⁴ 的 15 个点。

| Sweep | A × B → FP32 输出 | 矩阵维度 `[M,N,K]` |
| --- | --- | --- |
| K | `[5120,m] × [m,6144] → [5120,6144]` | `[5120,6144,m]` |
| M | `[m,8192] × [8192,7168] → [m,7168]` | `[m,7168,8192]` |

三个 dtype 都直接写入预分配的 FP32 输出。MXFP8 使用 E4M3 输入及每 32 个元素一组的 E8M0 scale，NVFP4
使用打包的 E2M1 输入及每 16 个元素一组的 E4M3 scale。输入和单位 scale 在预热前准备。两种 block-scaled
格式在 K 小于 32 时补零到 32，M sweep 保留原始行数。`case.json` 记录逻辑和实际执行的 `[M,N,K]` 与各自的
`2×M×N×K`。用逻辑 FLOP 计算有效吞吐，解释小 K 点的耗时和流量时同时查看实际执行形状。
[cuBLASLt block scaling](https://docs.nvidia.com/cuda/archive/13.0.3/cublas/index.html#d-block-scaling-for-fp8-and-fp4-data-types)

## 独跑采集

在仓库根目录执行，使用 GB200 上启用 CUDA 的 PyTorch 环境。需要支持 `torch.mm` 的 FP32 `out_dtype`，以及
`aten._scaled_mm_v2.out` 的 MXFP8 和 NVFP4 CUDA 路径。NCU 需要 GPU 性能计数器权限。

```bash
bash examples/gb200/roofline/run_gemm_sweep.sh ncu
bash examples/gb200/roofline/run_gemm_sweep.sh nsys
```

Bash 在 profiler 下调用 `uv run --active --no-sync python -m torch.distributed.run`，为独跑启动一个 Python worker。
NCU 跟踪子进程，Nsight Systems 采集整个进程树。默认在 PCI 顺序的 GPU 2 上运行。`--gpu` 可指定独跑 GPU。
工具默认路径分别为仓库根目录下的
`NVIDIA-Nsight-Compute-2026.4/ncu` 和 `NsightSystems-2026.6.1/bin/nsys`，可用 `NCU_BIN` / `NSYS_BIN`
或 `--ncu` / `--nsys` 覆盖。用 `--sizes 1,32,16384` 缩小两条 sweep，用 `--dtypes bf16 nvfp4` 选择输入格式，
用 `--dry-run` 展开命令。每个形状默认预热 5 次。NCU 采 1 次，Nsight Systems 采 8 次，可用 `--gemm-rounds` 调整。

NCU 采用 application replay，沿用预热和运行时 GPU 时钟，采集 DRAM 带宽占峰值比例、读写字节数与吞吐、
kernel 时长和 SM 吞吐比例。把 `trace.ncu-rep` 或 `trace.ncu-repz` 下载到本机，可执行下列命令导出原始计数器。

```bash
"$NCU_BIN" --import "$report" --page raw --csv --print-units base > raw.csv
```

按 `dram__throughput.avg.pct_of_peak_sustained_elapsed` 读取每个 kernel 的带宽占比。
`(读字节数 + 写字节数) / kernel 时长（ns）` 得到十进制 GB/s。Nsight Systems 结果使用下述时间线口径计算 GEMM TFLOP/s。

## GPU 2 并跑采集

用同一节点、同一 NVLink multicast 域内的 GPU。`--gpus` 默认 `0,1,2,3`，须包含 GPU 2 和至少另外两张卡。
使用支持 CE multicast 的 NCCL 2.32.2 或更新版本。可选 `--nccl-lib` 指定 PyTorch 加载的 `libnccl.so.2`。

```bash
bash examples/gb200/hbm-conflict/run_ce_gemm_sweep.sh
```

Nsight Systems 跟踪 torchrun 启动的所有 rank。每个 rank 用 HBM 中的独立发送区和对称接收区运行
NCCL copy-engine multicast all-gather。每轮先排入一个
AllGather，GPU 2 的计算 stream 等待本地通信 stream 到达起点，再延迟 100 µs 执行 GEMM。默认每卡接收 4 GiB，`--size-mib`
调整完整输出大小，`--lead-us` 调整起点间隔。采集会核验 AllGather 输出和 NCCL 的 CE multicast 路径日志。
对照同台 GPU 2、相同 dtype、形状及预热设置的 `run_gemm_sweep.sh nsys` 独跑结果。

## 本机解析时间线

下载 `results/gb200/roofline/` 或 `results/gb200/hbm-conflict/ce-gemm-sweep/` 中对应的采集目录。每个成功的 case 包含
原始 profiler report、`case.json`、`gemm.json` 和启动日志。可以在本机用 Nsight Systems 打开 `.nsys-rep`，或用
本机 CLI 导出 SQLite。

```bash
"$NSYS_BIN" export --type=sqlite --output=trace.sqlite "$report"
```

1. 用 CUDA API correlation ID 找出 `gemm00` 等 NVTX 区间发出的 GPU kernel。在并跑报告中筛选物理 GPU 2，
   可用 `case.json` 的 GPU 列表与 `rankXX-gpu2` 区间定位进程。
2. 将每个 `gemmNN` 下 GEMM 及归约 kernel 的时长（ns）相加。该次有效吞吐为 `logical_flops / (总 ns × 1000)` TFLOP/s。
3. 在并跑报告中，将各 rank 对应 `commNN` 内的 CE payload 拷贝时间区间取并集。每个源 rank 的 multicast shard
   都写入 GPU 2，校验每个源的 payload 字节数等于 `ag_shard_bytes`，有通道信息时核对 `Async Memcpy`。
   以 GEMM GPU 活动与该并集的交集计算覆盖率。用完全覆盖的样本算中位吞吐，并与独跑中位吞吐比较。
   覆盖不足的形状可调大 `--size-mib` 或调整 `--lead-us` 后补采。
