# GB200 单 CTA 的 symmetric multimem AG / RS

在同一 NVLink 域的 4 张 GB200 上运行。每卡一个进程，每个 collective 每卡一个 CTA。
默认 BF16、非原地，RS 用 SUM。**1024 MiB 指 AG 每卡输出、RS 每卡输入**，各卡本地分片为 256 MiB。

| 组 | AG | RS |
| --- | --- | --- |
| stock | STMC，SM 从本地读，再 multimem.st | LDMC，multimem.ld_reduce 后由 SM 写本地 |
| hybrid | TMA 本地读 → shared → SM 寄存器 → multimem.st | multimem.ld_reduce → SM 寄存器 → shared → TMA 本地写 |
| upstream | 原版 TmaSTMC，TMA 本地读和 multicast 写 | 与 stock 相同，省略 |

stock 使用未打补丁的 NCCL 2.32.3，固定单 CTA 和 STMC / LDMC，关闭自动选核对本次比较的影响。

[实验补丁](../../../install/patches/nccl-2.32.3-tma-ag-rs.patch) 基于 NCCL v2.32.3-1，
保留 STMC、LDMC 的内核名和 rank 偏移。每 warp 处理 4 KiB，AG 单缓冲，RS 双缓冲，
允许一组写在途。上游 TmaSTMC 作为独立对照使用原版库。实验库仅供本测试使用。

## 构建和运行

在仓库根目录使用已激活的 Linux CUDA PyTorch 环境。要求 PyTorch 可动态加载 NCCL 2.32.3、
支持 NCCL symmetric memory pool，CUDA 工具链支持 SM100，当前账号可采集 GPU 性能计数器。
默认 nsys 路径为仓库内的 `NsightSystems-2026.6.1/bin/nsys`，也可用 NSYS_BIN 指定同版本程序。

```bash
bash install/install-nccl-2.32.3.sh
bash install/install-nccl-2.32.3-tma-ag-rs.sh
bash examples/gb200/nvls-with-tma/run_nvls_with_tma.sh --dry-run
bash examples/gb200/nvls-with-tma/run_nvls_with_tma.sh --gpus 0,1,2,3 --mib 1024
```

新安装脚本检查版本后缀及两个目标内核的 bulk copy 指令，支持 `--check-only`。
启动脚本通过 LD_PRELOAD 切换两个 build/lib 下的库。每组只启动一次 nsys + torchrun。
预热 5 次后开启采集，正式测量 5 次。两个阶段均校验输出，次数可通过
`--warmup`、`--iters` 调整。分析检查每个物理 GPU 的实际内核名、grid 和次数。

## 结果

默认写入 `results/gb200/nvls-with-tma/YYYYMMDD-HHMMSS/`，也可指定新的 `--output-dir`。
五个文件名前缀为 `stock-ag`、`stock-rs`、`hybrid-ag`、`hybrid-rs`、`upstream-ag`。
每项生成 `<前缀>.nsys-rep`、`<前缀>.sqlite`、`<前缀>-profile.json` 和 `<前缀>-timeseries.csv`。
`version.txt` 记录 nsys 版本和库哈希。可用以下命令重新分析已有 SQLite。

```bash
uv run --active --no-sync python examples/gb200/nvls-with-tma/analyse_nsys.py "$RESULT_DIR" --frequency 50000
```

- `comparison.csv` 给出nsys 采集期间每次取四卡最大值后的中位耗时、bus_GBs 和相对同操作 stock 的增幅 delta_pct。bus_GBs 为整次通信字节数 × 3/4 ÷ 时间，以十进制 GB/s 表示。其余硬件指标取四卡均值。
- `gpu_metrics.csv` 按卡汇总，仅按采样区间与目标内核重叠的时长加权。
- `*-timeseries.csv` 给出逐卡逐次的采样起止时间、重叠纳秒数及各指标的 GB/s 和百分比。
  默认 50 kHz，即约 20 µs 一点。改变 `--nsys-freq` 后，离线分析使用相同频率。
  跨过两个内核的采样在两行分别记录对应重叠时间。间隔大于预期的 1.5 倍时跳过，
  任一内核有效覆盖率低于 95% 时拒绝汇总。

HBM 读、写分别按 DRAM sector × 32 字节换算，合计读写，分母取报告的 memoryBandwidth。
NVLink 每个方向合计 request 和 response 的用户字节，RX、TX 各以 900 GB/s 为分母，
双向合计以 1800 GB/s 为分母。单向饱和时双向占比可能只有 50%，请同时查看方向列。
这些是采样区间内整卡的硬件流量，包括并发负载，不等同于 collective 的逻辑 busbw。
