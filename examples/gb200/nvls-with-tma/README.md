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

## 4 KiB RS 流水线实验

从干净的 v2.32.3-1 checkout 重新构建实验库（旧补丁版本请使用新的 --dest 并设置 TMA_NCCL）。
在四卡 H800 上运行以下命令。微基准单独使用当前可见的第一张卡。

```bash
cd examples/gb200/nvls-with-tma
nvcc -O3 -std=c++17 -arch=sm_90 tma_store.cu -o /tmp/tma_store
/tmp/tma_store > /tmp/tma-store.csv
bash run_nvls_with_tma.sh --gpus 4 --rs-sweep
```

单 CTA、BF16 SUM、1024 MiB，预热 5 次，nsys 采集 5 次。rs-cases.txt 列出 26 项。
stock-rs 是原版 16 warp。w12-s4-read-rs 表示 12 warp、每 warp 四级、仅等待源读取。
8 和 12 warp 各测 1–4 级，16 warp 测 1–3 级。每个 warp 每级 4 KiB，
16 warp 四级超出 H800 共享内存上限。full 等待完整写入，read 等待源读取，
两者均在提交后等待最多剩余 S−1 组，退出前全部排空。s0-direct 在同一实验内核中直接写回，
保持相同动态共享内存预留。comparison.csv 中 delta_pct 相对原版，vs_direct_pct 相对同 warp 直接写。
分析同时核对实际线程数和动态共享内存。运行时参数为 NCCL_TMA_RS_WARPS、NCCL_TMA_RS_STAGES 和 NCCL_TMA_RS_READ_WAIT。

tma_store.cu 固定一个 CTA，扫描 1/2/4/8/12/16 warp、128 B–8 KiB 的 2 次幂 tile、
1/2/3/4/6/8 级和两种等待。跳过超出设备动态共享内存上限的配置。每次写 128 MiB，
5 次预热和 5 次正式测量，校验最后一次的全部输出。store_GBs 包含生成数据、写共享内存、
同步及提交开销，可用于判断饱和趋势，不能直接推出硬件队列深度。

## 专用 TMA Warp 对照实验

在同一节点用三个独立的 NCCL 2.32.3 构建运行。H800 示例使用以下命令，GB200 改为 sm_100。
可用 STOCK_NCCL、TMA_NCCL、WS_NCCL 分别指定已安装的构建目录。

```bash
bash install/install-nccl-2.32.3.sh --arch sm_90
bash install/install-nccl-2.32.3-tma-ag-rs.sh --arch sm_90
bash install/install-nccl-2.32.3-tma-ag-rs.sh --ws --arch sm_90
bash examples/gb200/nvls-with-tma/run_nvls_with_tma.sh --ws-sweep --gpus 4
```

固定 1 CTA、16 warp、每个分片按 32 KiB 对齐。每组含一个专用 TMA warp，由 lane 0 发起请求，
其余 warp 共同处理当前 tile 的 16 B 数据包。每个组有独立的循环缓冲区，每个槽都有 full 和 empty 两个 barrier。

- AG 的 TMA warp 将本地数据预取到共享内存。TMA 完成后，通信 warp 用 multimem.st 广播，全部读完才能复用槽。
- RS 限定 BF16 SUM。通信 warp 用 multimem.ld_reduce 归约并写入共享内存，每个 warp 都完成后，
  专用 warp 发起 TMA Store。每次确认源读取完成后释放槽，退出前等待全部写回。
  多级缓冲允许归约与写回重叠，专用 warp 每次只等待一个请求的源读取。

| 专用 warp | 通信 warp | 每组 tile (KiB) | 每组级数 |
|---:|---:|---|---|
| 1 | 15 | 4、16、32 | 2、4 |
| 2 | 14 | 16 | 2、4 |
| 4 | 12 | 16 | 2 |

4 个组 × 4 级 × 16 KiB 超出单 CTA 共享内存容量，因此省略。4 KiB tile 只有 256 个 16 B 包，
单组时只有 8 个通信 warp 有数据，其余仍参与同步。缩小 tile 时要考虑这一点。
ws-modes.txt 列出两组基线和九组分工，各测 AG 和 RS。示例 ws-t2-k16-s4-ag 代表两个组、
16 KiB tile、四级 AG。comparison.csv 的 delta_pct 和 vs_hybrid_pct 分别相对同操作的 stock、hybrid。
该矩阵与 --rs-sweep 互斥。比较包含代码生成和资源预留差异，不单独归因于指令发射或某个 barrier。

## 原版 RS 预留 227 KiB 动态共享内存

在四张 H800 上隔离动态共享内存预留量的影响。用干净的 NCCL v2.32.3-1 单独构建对照库，
只修改 host 端 `plan->kernelDynSmem` 的赋值。设备代码仍然使用原版 LDMC 直接写回，
不访问预留空间。构建脚本用 cuobjdump 比较对照库和原版 SM90 BF16 SUM LDMC 的全部机器字。
两份库路径分别由 STOCK_NCCL、STOCK_SMEM_NCCL 指定，或使用仓库默认构建目录。

```bash
bash install/install-nccl-2.32.3.sh --arch sm_90
bash install/install-nccl-2.32.3-stock-rs-smem.sh
bash examples/gb200/nvls-with-tma/run_nvls_with_tma.sh --stock-rs-smem --gpus 4
```

先跑未修改的 `stock-rs` 作为参考，再用同一对照库依次跑 A1、B1、B2、A2，分别申请 0、227、
227、0 KiB。每组均为 1 CTA、512 线程，默认 BF16 SUM、1024 MiB、5 次预热、5 次正式测量。
记录机器字和库哈希，核对四张卡上所有 LDMC 的 grid、block、每线程 72 个寄存器、
静态共享内存 0 和指定的动态共享内存。每项都有独立 nsys 报告和结果目录。

`stock-smem-pairs.csv` 的 AB、BA 分别比较第一对和第二对 B 相对 A 的 BusBW 变化，
pooled 合并两轮，按每次最慢 rank 的耗时取中位数后换算。原有 `comparison.csv`
仍相对原版库。该测试仅衡量本配置下的资源预留效应，不能单独确定 L1 或其他硬件机制。
