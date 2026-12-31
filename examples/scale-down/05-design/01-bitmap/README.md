# 多 GPU 的 bitmap 暂停响应

在同一 NVLink 域中，GPU 0 发布一个本地 flag，所有 GPU 暂停正在执行的 BF16 AllGather，清位后从原 tile 恢复。比较四种发布位置。先看 `summary.csv` 的本卡与全组 P50、P95，再看 `paired.csv` 中相同输入、抖动和周期的配对差。

| 组 | 置位位置 | 清零方式 | 额外 kernel 数 |
|---|---|---|---:|
| C | 修改前序 `waitWorkers` 源码，在正常结束前写入 | `cuStreamWriteValue32` | 0 |
| T | NVBit 在前序 `waitWorkers` 正常路径的条件 EXIT 前写入 | NVBit 在前台 EXIT 前写入 | 0 |
| N | NVBit 在前台 `pausePlaceholder` 首条指令前写入 | NVBit 在前台 EXIT 前写入 | 0 |
| D | 单独启动 `independentFlag` 写入 | `cuStreamWriteValue32` | 1 |

保留三组对照。A 使用流写置位和清零，K 各启动一个独立 kernel，L 与 K 相同并加载 NVBit，关闭插桩。C、D、T、N 都用 `st.relaxed.sys.global.u32` 发布本地 flag。T 与 N 的清零路径相同，C 与 D 的清零路径相同。跨路径比较恢复时间时要考虑清零方式。

## GB200 启动

### 两节点各四卡

在 Bridge 根目录运行。DLC 已提供每台的 `NODE_RANK` 或 `RANK`（0、1）和相同的 `MASTER_ADDR`、`MASTER_PORT` 时，两台各执行一次同一条命令，无需 torchrun。

```bash
bash examples/scale-down/05-design/01-bitmap/gb200.sh --gpu 8 --nnode 2
```

脚本自动读取本机 Bridge 的 Git HEAD，各节点必须使用同一提交。节点 0 通过项目的 [时间戳同步脚本](../../../../scripts/scale-down/common/README.md#run-id-and-log-location) 分发时间戳，结果写入 `results/scale-down/05-design/01-bitmap/gb200-dp8-<时间>`。自动同步需要 `ip`、`uv` 和可运行 `torch.distributed` 的项目环境。加 `--dry-run` 只预览拓扑，不连接其他节点或创建目录。

每台需可见 4 张 GPU，使用共享 SDK 和支持硬链接的共享结果目录。跨主机要求 IMEX 可用，所有 GPU 都能经 NCCL LSA 访问 rank 0。使用 CUDA 13.0、nvdisasm、Python 3.10+、Git、GNU Make 和支持 multicast 的 GB200。

默认复用 [Shared15 SDK 构建目录](../../04-motivation/06-ag-rs-pause/README.md) `results/gb200-pause-01`，可用 `--base` 改路径。若还没有 SDK，先在节点 0 构建一次。

```bash
bash examples/scale-down/04-motivation/06-ag-rs-pause/gb200.sh build results/gb200-pause-01
```

### CUDA 工具链与 SDK 复用

所有节点应使用同一版 NVCC，含补丁版本。脚本优先使用 `$CUDA_HOME/bin`，默认 `CUDA_HOME=/usr/local/cuda`。节点 0 会逐字节比较 SDK 与本次 `nvcc --version` 的输出。出现差异时会打印两份日志的 diff。

- 使用默认目录时，节点 0 从旧 SDK 的 Git 仓库检出固定版本的 NCCL，在本次运行目录的 `shared15/` 里重新构建并校验 SDK。其他节点等待构建结束。原 SDK 保持不变。重建日志为 `sdk-build.log`，实际使用的目录见 `sdk-base.txt`。
- 指定 `--base` 时只使用指定的 SDK。工具链不匹配会停止。要复用上次重建的 SDK，可在所有节点的命令后追加 `--base <上次运行目录>/shared15`。
- 测量前，各节点再次与本次构建的 `toolkit.log` 比较。若仍有差异，检查对应节点的 `toolkit-gpu*.log` 和 `CUDA_HOME`。保留原日志，修正环境后用新目录重试。

### 没有调度器时手动启动

在两台主机上分别执行以下准备命令。`NEW_RUN` 必须是同一个尚未创建的共享路径，重试时两台一起换名字。不要在每台机器上分别用 `date` 生成目录名。

```bash
d=examples/scale-down/05-design/01-bitmap
export NEW_RUN=results/scale-down/05-design/01-bitmap/gb200-dp8-01
```

每台只执行下面对应的一行。节点 0 会等待节点 1 加入。

```bash
# 节点 0，管理 GPU rank 0–3
NODE_RANK=0 bash "$d/gb200.sh" --gpu 8 --nnode 2
# 节点 1，管理 GPU rank 4–7
NODE_RANK=1 bash "$d/gb200.sh" --gpu 8 --nnode 2
```

仍支持 `bash "$d/gb200.sh" "$sha" "$run" --gpu 8 --nnode 2` 显式指定完整提交和目录。第二个位置参数优先于环境变量 `NEW_RUN`。两者都省略时，多机启动优先使用各节点统一设置的 `RUN_TIME`，否则同步时间戳。

### 其他卡数

单节点默认四卡。8 卡都在一台主机上时用 `--gpu 8 --nnode 1`。两卡可用 `CUDA_VISIBLE_DEVICES=0,1 bash examples/scale-down/05-design/01-bitmap/gb200.sh --gpu 2 --nnode 1`。总卡数可设 2、4、8、16、32、64，必须能均分到各节点。节点数默认读取 `NNODES`，显式指定的 `--nnode` 优先。每个节点管理本机所有可见 GPU，可见数量必须等于总卡数除以节点数。单机默认结果在 `results/scale-down/05-design/01-bitmap/gb200-dp<卡数>-<时间>`。

按每机四卡扩展时，16、32、64 卡分别用 `--nnode 4`、`--nnode 8`、`--nnode 16`。每次更换运行目录。节点 0 构建并校验共享二进制，各节点在启动前核对版本、哈希和计划。每阶段仅节点 0 加载所需的 NVBit 工具。节点 0 汇总各节点日志、全局 rank 与 UUID，采集结束后复算并生成 ZIP。只在全部阶段成功且 `status.txt` 为 `complete` 时使用整组结果。

如开发机无法下载 NVBit，可设置 `NVBIT_ARCHIVE` 指向 [NVBit 1.8.2](https://github.com/NVlabs/NVBit/releases/tag/v1.8.2) 的未修改归档。GB200 也会查找 `results/nvbit-182-c8d2459f-aarch64.tar.bz2`。所有来源均按架构校验 SHA256。

## H800 单机

按 [H800 指南](../../../../h800.md) 在 SuperPOD 共享目录中准备独立作业。用已推送的完整 Bridge SHA 从 origin 同步干净 checkout 到作业目录的 `bridge/`，配置 `SCALE_DOWN_ENV_NAME`。以下命令在新作业目录执行，`--gpu` 可选 2、4、8，默认 4。每次测试与重试都需要独立的 MCore checkout 和 allocator 构建。

```bash
bash bridge/examples/scale-down/05-design/01-bitmap/h800.sh --gpu 8 \
    "$STACK" "$HPC_ACCOUNT" "$BRIDGE_BRANCH" "$BRIDGE_SHA" \
    "$MCORE_BRANCH" "$MCORE_SHA" "$MCORE_ORIGIN"
```

[提交器](../nccl-persistent-search/h800-bitmap/submit.sh) 将 CPU 构建、normal GPU 测量和 CPU 复算按 afterok 串联。结果在作业目录的 `flag-kernel/`。H800 若有明确的 NVBit 不支持证据，状态为 `h800-unsupported-use-C`，保留已完成的组及故障日志。漏检、超时、缺少命中或错误输出都会使测试失败。

## 测量口径

- 每卡 128 MiB 分片，完整消息为卡数乘以 128 MiB。每卡 4 CTA，每 CTA 15 个 worker 加 1 个 controller，展开 8 路，Shared15 V5，256 B L2 优先保留窗口。组播 OR/AND 使用 relaxed.sys，位图采用 volatile 读，无显式 alias fence，仅用于诊断。通信采用 CUDA Graph 和 `ncclMultimemPlanRecordFirst`，保留 LSA 同步，图外控制流等全部 worker 发出首块。独立 AG 测试没有训练层或 RMSNorm，前后向 SM margin 和 FSDP3 层间 strong sync 不适用。
- 两卡在首块确认后等待 50–60 µs，降低 AG 在置位前结束的风险。四卡及以上沿用 250–300 µs。各规模的触发位置和完整消息量不同。只在同一规模、同一周期内配对比较。0、768、512、576 cycles 各测 32 对无置位和置位回放，完整七组共 896 对。无置位 BusBW 按 `(卡数 − 1) × 128 MiB` 除以每轮最慢 GPU 时长的中位数计算。
- GPU 0 的 `pre_write` 是共同起点。`local` 到本卡最后一个 worker 看到暂停，`group` 到全组最后一个 worker 看到暂停，`foreground` 到前台开始，`recovery` 从前台结束到最后一个 worker 发出续传首批。时间单位为 µs。每轮前后各做 32 次 GPU 时钟握手，以最小 RTT 对应的偏移区间做包络，报告 `group_lo`、`group_hi` 和中点估计。跨节点校时和记录汇聚放在计时区间外。
- `paired.csv` 的 `gain=X-Y` 表示每轮 X 减 Y。正的 `local_p50` 表示 Y 较快。重点比较 C−T、N−T、D−T、C−D、C−N、D−N。`local_minus_fg` 为正表示本卡晚于前台启动才停发。各阶段分进程，可能有负载漂移。
- T 在计时前验证正常与提前返回路径，检查条件 EXIT、线程 0、单次命中和 SASS 偏移。N 的入口与出口由独立编译的单线程前台 kernel 提供。前台持续约 500 µs，不等待全组暂停 ACK。各卡验证全部输出、位图和 flag 回零、暂停及恢复游标。这里仅测单个发布者与全组 worker 的响应，无法据此判断链路已经静默或一般多 CTA kernel 已全部退出。

## 下载到本地分析

在 Bridge 根目录执行，将默认结果目录下已有 `status.txt` 的各次运行合并成一个 ZIP。

```bash
bash examples/scale-down/05-design/01-bitmap/simplify.sh
```

也可以在命令后追加一个或多个运行目录，例如 `bash "$d/simplify.sh" results/gb200-dp4 results/gb200-dp8`。只需下载脚本打印的 `bitmap-simplify-*.zip`。解压后每次运行一个目录，包含 `summary.csv`、`paired.csv`、`trials.csv`、运行状态、设备及已有的拓扑和版本信息。逐 warp 复算请下载原始完整 ZIP。

## 复算

解压 ZIP 后先在解压目录执行 `sha256sum -c contents.sha256`，再从 Bridge 根目录运行 `python3 examples/scale-down/05-design/01-bitmap/measure.py analyze /path/to/extracted-copy`。复算会重写副本的 `trials.csv`、`summary.csv` 和 `paired.csv`。新包的 `topology.txt` 依次记录总卡数与节点数。兼容此前没有该文件的四卡归档。逐 warp 的 `flag.csv`、每卡的 `events.csv`、计划、日志、SASS 和哈希保留在包内。
