# NCCL 2.32.3 adaptive pause

安装脚本基于 NCCL `v2.32.3-1`（`12df1a11afad322be5a204a2db890161cbf8131d`），默认按 GB200 的
`sm_100` 编译到 `build/`。Hopper 用 `--arch sm_90`，产物位于 `build-sm_90/`。版本横幅为
`NCCL version 2.32.3-adaptive-pause+cuda…`，版本号为 23203，soname 为
`libnccl.so.2`。见[安装脚本](install-nccl-2.32.3-adaptive-pause.sh)和[补丁](patches/nccl-2.32.3-adaptive-pause.patch)。

CUDA 模块在每个 context 中有一份初始为 0 的 32 位显存计数器。同一 context 的不同 communicator 共用该地址。
`ReduceScatter_LDMC` 每个 CTA 的 lane 0 在 opening barrier 后递增计数，等 CTA 通过 closing barrier 后递减。
`AllGather_STMC` 和 `AllGather_TmaSTMC` 的每个 warp 在第一个对齐的 4 KiB tile 之前读取计数，
随后每隔若干 tile 再由 lane 0 读取并广播。每个 tile 发出后用 `clock64()` 等待选定的周期。
读到非零就切到平衡档，读到零就恢复 AG 单独运行的档位。

| 环境变量 | 默认值 | 含义 |
| --- | ---: | --- |
| `NCCL_SYM_AG_STMC_PAUSE_CYCLES` | -1 | 无 RS 时，每个 warp 每个 4 KiB tile 的等待周期。负数选下表默认值，非负数指定实际周期 |
| `NCCL_SYM_AG_STMC_RS_PAUSE_CYCLES` | -1 | 有 RS 时的等待周期。负数选默认平衡档，0 禁用计数和轮询。正数覆盖默认值，须高于 AG 单独运行的档位才会启用轮询 |
| `NCCL_SYM_AG_STMC_PAUSE_POLL_CHUNKS` | 4 | 两次读取之间相隔的每 warp tile 数，最小为 1 |

## GB200 上的候选档位

下表取自 1 GiB BF16、约 2.05 GHz、NCCL 默认 CTA 数、`AllGather_STMC + ReduceScatter_LDMC` 的
静态 pause 扫参。单位为每 warp 每 4 KiB 的 SM cycles。AG 单跑默认档取带宽平台上沿，相对 0 cycles 的带宽变化
小于 0.4%。见[实验记录 §6.4](../documents/gb200/03-nccl-symmetric-nvls-kernel.md)。

| GPUs | AG / RS CTA | AG 单跑备选 | AG 单跑默认 | 有 RS 时轻 / 默认平衡 / RS 优先 | 平衡档静态 AG+RS (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 4 / 6 | 512 | 1024 | 2560 / **3072** / 4096 | 2.436 |
| 8 | 2 / 4 | 512 | 1024 | 2560 / **3072** / 4096 | 2.281 |
| 16 | 1 / 2 | 512 | 1024 | 2560 / **3072** / 4096 | 2.285 |
| 32 | 1 / 1 | 3072 | 4096 | 6144 / **7168** / 10240 | 2.179 |
| 64 | 1 / 1 | 8192 | 9728 | 14336 / **16384** / 18432 | 2.256 |

两档按 AG communicator 的 rank 数选择，每 GPU 一个 rank。其他规模在 AG 单跑时用 0 cycles，有 RS 时按发送 warp 数线性估算。
动态轮询开销和 TMA 档位需用新库实测。见[静态扫参 CSV](../documents/gb200/figures/03-pause-cycle/pause_sweep_summary.csv)。

## 编译与对照

在 GB200 Linux 节点的仓库根目录运行。设置 `UV_PROJECT_ENVIRONMENT`，让 benchmark 使用动态链接 NCCL 2.32.3
的 PyTorch 环境。见[PyTorch 编译说明](README-torch-2.13.0-nccl-2.32.3.md)。

```bash
bash install/install-nccl-2.32.3-adaptive-pause.sh
export UV_PROJECT_ENVIRONMENT="$PWD/.venv/python3.12-torch2.13-nccl2.32.3"
lib="$PWD/nccl/nccl-2.32.3-adaptive-pause/build/lib/libnccl.so.2"

# RS pause 0 是同库对照，-1 选择自动档。
for rs_pause in 0 -1; do
    LD_PRELOAD="$lib" NCCL_SYM_TMA_ENABLE=0 NCCL_SYM_AG_STMC_PAUSE_CYCLES=-1 \
        NCCL_SYM_AG_STMC_RS_PAUSE_CYCLES="$rs_pause" NCCL_SYM_AG_STMC_PAUSE_POLL_CHUNKS=4 \
        bash examples/gb200/nvls-collective/run_nvls_collective_benchmark.sh \
        --algos symm --symm-kernel mc --group-sizes 4 --sizes-mib 1024 --workloads ag,rs,ag+rs --nsys
done
```

核对 NCCL 日志里的版本横幅、kernel 和 CTA 数。对比 AG 单独带宽、AG+RS makespan 及两者在 Nsight Systems
中的完成顺序。用 RS 先结束且 AG 仍有剩余 tile 的档位观察恢复快档。用 `--late-join` 单独验证 AG 在 RS 已经开始后入场。
跨 tray 时每个节点都运行对应命令，并传入相同的 `--nnodes` 和 `--group-sizes`。

## 4 GiB AG 先跑，1 GiB RS 中途加入

在同一台 GB200 节点选 4 张 GPU。PyTorch 用两个独立的 NCCL communicator 和对称窗口运行 BF16。
每卡的 AG 输入为 1 GiB，输出为 4 GiB。RS 输入为 1 GiB，输出为 256 MiB。
AG 与 RS 各用一条 CUDA stream，RS 默认在共同 GPU 起跑点后延迟约 1 ms。预热在采集前完成。

```bash
bash examples/gb200/ncu-torch-all-gather/run_nsys_torch_adaptive_pause.sh --gpus 0,1,2,3
```

两轮都用同一份 adaptive-pause 库和同样的 AG 单跑档，默认 `1024` cycles。`--base-pause-cycles`
或 `NCCL_SYM_AG_STMC_PAUSE_CYCLES` 可覆盖单跑档。`--rs-pause-cycles` 或 `NCCL_SYM_AG_STMC_RS_PAUSE_CYCLES`
可覆盖 adaptive 轮的 RS 档，默认 `3072` cycles，须高于单跑档。命令行参数优先，control 轮 RS 档固定为 0。
`--rs-delay-ms` 可改变加入时间，`NCCL_SYM_AG_STMC_PAUSE_POLL_CHUNKS` 可覆盖默认的 4 tile。
用 `--nccl-lib` 和 `--nsys` 指定安装路径。

Nsight Systems 需要 GPU 性能计数器权限。每轮用一个会话对四张卡采样，设置为 **200 kHz（标称 5 µs）**，
采集 NVLink RX/TX 的 request、response、user 和 protocol 数据。每项指标的 `Bytes`、`GB/s` 和
`Throughput %` 都写入 `profile.nsys-rep`。打开报告后展开 **GPU Metrics → NVLink RX / TX**，查看
`GB/s` 和 `Throughput %` 子指标。Nsight 的原生百分比以硬件计数器的持续峰值为基准。
采集完成后会检查四张卡在 AG/RS 重叠期间都有这两类原生样本。采样分析会检查间隔，发现缺样会报错并保留原始报告。
要让旧采集也带这两类 GPU Metrics 曲线，需重新运行采集脚本。

分析使用 CUDA kernel 时间戳核对 AG 先开始以及四张卡确实同时执行两个 kernel。Adaptive 轮还要求最后一个
RS 比第一个 AG 先结束，顺序不满足时测试返回非零。根目录的 `summary.md` 并排展示两轮的整次吞吐和分阶段带宽。

- `kernel_timing.csv` 记录每卡的 kernel 时长和 algbw，AG 用 4 GiB 输出，RS 用 1 GiB 输入。
  `summary.md` 用每种操作首个 kernel 开始到最后一个结束的跨度计算整次吞吐。
- `nvlink_phase_summary.csv` 按卡、按阶段汇总 RX/TX GB/s 和占比。同方向的 request/response user/protocol
  字节速率相加，除以单卡单向峰值。GB200 NVL72 报表默认用 900 GB/s，可用 `--nvlink-peak-gb-s` 覆盖报表分母。
  RX request user 占比以 RX request 与 response 的 user 字节总量为分母。
  [GB200 NVLink 规格](https://developer.nvidia.com/blog/nvidia-gb200-nvl72-delivers-trillion-parameter-llm-training-and-real-time-inference)
- `nvlink_by_phase.csv` 保留单个计数器的速率和采样间隔。`profile.nsys-rep` 保留逐样本时间线，
  `profile.sqlite` 用于离线重算。

在 `summary.md` 的对照表中，先看 adaptive 轮的 `RX request user` 是否在 RS 重叠期间比 control 轮低，
再看 RS 完成后是否回升。重叠期间的 `RX response user` 可判断 RS 的读取应答有没有在推进。
打开 `adaptive/profile.nsys-rep` 可用 RS kernel 的起止对齐这三段，观察降速和恢复的波形。
这些指标反映流量变化，逐 warp 的切换时刻和实际等待 cycles 需要 GPU 插桩。

已有采集可直接重算。每轮可以提供 `profile.sqlite`，也可以提供旧的 `kernel_timing.csv` 和 `nvlink_by_phase.csv`。
GPU 列表使用采集时的 rank 顺序。

```bash
uv run --no-sync python "$PWD/examples/gb200/ncu-torch-all-gather/nsys_torch_adaptive_pause.py" analyse \
    --output-dir /path/to/existing-capture --gpus 0,1,2,3
```
