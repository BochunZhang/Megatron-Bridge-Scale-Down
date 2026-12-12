# GB200 / H800 单 CTA 的 symmetric multimem AG / RS

在单节点同一 NVLink 域的 GB200 或 H800 上运行。每卡一个进程，每个 collective 每卡一个 CTA。
默认 BF16、非原地，RS 用 SUM。**1024 MiB 指 AG 每卡输出、RS 每卡输入**，4 卡时每卡分片为 256 MiB，8 卡时为 128 MiB。

| 组 | AG | RS |
| --- | --- | --- |
| stock | STMC，SM 从本地读，再 multimem.st | LDMC，multimem.ld_reduce 后由 SM 写本地 |
| hybrid | TMA 本地读 → shared → SM 寄存器 → multimem.st | multimem.ld_reduce → SM 寄存器 → shared → TMA 本地写 |
| upstream | 原版 TmaSTMC，TMA 本地读和 multicast 写 | 与 stock 相同，省略 |

stock 使用未打补丁的 NCCL 2.32.3，固定单 CTA 和 STMC / LDMC，关闭自动选核对本次比较的影响。

[实验补丁](../../../install/patches/nccl-2.32.3-tma-ag-rs.patch) 基于 NCCL v2.32.3-1，
保留 STMC、LDMC 的内核名和 rank 偏移。每 warp 处理 4 KiB，AG 单缓冲，RS 双缓冲，
允许一组写在途。上游 TmaSTMC 用原版库，仅在 GB200 测试。NCCL 2.32.3 在 SM90 不启用该内核，H800 只测 stock 和 hybrid 的 AG、RS。实验库仅供本测试使用。

## 构建和运行

在仓库根目录使用已激活的 Linux CUDA PyTorch 环境。要求 PyTorch 可动态加载 NCCL 2.32.3、
支持 NCCL symmetric memory pool，CUDA 工具链支持目标 SM100 或 SM90，当前账号可采集 GPU 性能计数器。
默认 nsys 路径为仓库内的 `NsightSystems-2026.6.1/bin/nsys`，也可用 NSYS_BIN 指定同版本程序。

```bash
bash install/install-nccl-2.32.3.sh
bash install/install-nccl-2.32.3-tma-ag-rs.sh
bash examples/gb200/nvls-with-tma/run_nvls_with_tma.sh --dry-run
bash examples/gb200/nvls-with-tma/run_nvls_with_tma.sh --gpus 4 --mib 1024
```

H800 构建时给两条安装命令都加 `--arch sm_90`。如已编译，可将 `STOCK_NCCL` 和 `TMA_NCCL` 指向各自包含 lib/libnccl.so 的构建目录。

`--gpus` 是参与通信的卡数，默认 4。`--gpus-per-node` 是当前单节点可用卡数上限，
默认通过仓库 nvidia_gpu_info.sh 调用 nvidia-smi 并结合 CUDA_VISIBLE_DEVICES 检测。
脚本核对 CUDA UUID 与物理编号，要求参与卡数不超过节点上限和实际可见卡数，且每卡分片为 4 KiB 的整数倍。
例如八卡节点运行 `--gpus 4 --gpus-per-node 8` 或 `--gpus 8`。Slurm 只分配四卡时直接使用 `--gpus 4`。
无 nvidia-smi 的 dry-run 只预览 GB200 命令。

新安装脚本检查版本后缀及两个目标内核的 bulk copy 指令，支持 `--check-only`。
启动脚本通过 LD_PRELOAD 切换两个 build/lib 下的库。每组只启动一次 nsys + torchrun。
预热 5 次后开启采集，正式测量 5 次。两个阶段均校验输出，次数可通过
`--warmup`、`--iters` 调整。分析检查每个物理 GPU 的实际内核名、grid 和次数。

## 结果

默认写入 `results/gb200/nvls-with-tma/YYYYMMDD-HHMMSS/`，也可指定新的 `--output-dir`。
每个测试有独立子目录，如 `nvls-4gpu-1024MiB-bf16-stock-ag/` 和 `nvls-8gpu-1024MiB-bf16-hybrid-rs/`。
目录末尾的测试名同时作为文件名前缀，可选 `stock-ag`、`stock-rs`、`hybrid-ag`、`hybrid-rs`、`upstream-ag`。
每个子目录生成 `<前缀>.nsys-rep`、`<前缀>.sqlite`、`<前缀>-profile.json` 和 `<前缀>-timeseries.csv`。
`version.txt` 记录 nsys 版本和库哈希。可用以下命令重新分析已有 SQLite。

```bash
uv run --active --no-sync python examples/gb200/nvls-with-tma/analyse_nsys.py "$RESULT_DIR" --frequency 50000
```

- `comparison.csv` 给出nsys 采集期间每次取所有 rank 最大值后的中位耗时、bus_GBs 和相对同操作 stock 的增幅 delta_pct。bus_GBs 为整次通信字节数 × (N−1)/N（N 为卡数） ÷ 时间，以十进制 GB/s 表示。其余硬件指标取所有卡均值。
- `gpu_metrics.csv` 按卡汇总，仅按采样区间与目标内核重叠的时长加权。
- `*-timeseries.csv` 给出逐卡逐次的采样起止时间、重叠纳秒数及各指标的 GB/s 和百分比。
  默认 50 kHz，即约 20 µs 一点。改变 `--nsys-freq` 后，离线分析使用相同频率。
  跨过两个内核的采样在两行分别记录对应重叠时间。间隔大于预期的 1.5 倍时跳过，
  任一内核有效覆盖率低于 95% 时拒绝汇总。

HBM 读、写分别按 DRAM sector × 32 字节换算，合计读写，分母取报告的 memoryBandwidth。
NVLink 每个方向合计 request 和 response 的用户字节，单向分母为 GB200 900 GB/s 或 H800 200 GB/s，
双向分母为对应单向值的两倍。单向饱和时双向占比可能只有 50%，请同时查看方向列。
这些是采样区间内整卡的硬件流量，包括并发负载，不等同于 collective 的逻辑 busbw。
