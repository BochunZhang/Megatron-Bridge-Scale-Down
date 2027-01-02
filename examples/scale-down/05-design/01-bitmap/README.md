# AG 和 RS 的 bitmap 暂停与恢复

在一个 NVLink 域内分别运行 BF16 AllGather STMC 和 ReduceScatter LDMC SUM。GPU 0 发布本地 flag，后台通信经 bitmap 停发，清零后从原 tile 继续。前台 kernel 仍用约 500 µs 的单线程 `pausePlaceholder` 模拟。所有路径均执行同一个前序 `waitWorkers` 和后续 `afterForeground`，只有 C 额外启动两个独立的写入 kernel。

| 方案 | set | unset |
|---|---|---|
| A | 前台前 `cuStreamWriteValue32` | 前台后 `cuStreamWriteValue32` |
| B | 前序 kernel 源码末尾 | 后续 kernel 源码入口 |
| C | 前台前独立 kernel | 前台后独立 kernel |
| D | NVBit 在前台 kernel 首条指令前 | NVBit 在前台 kernel 的 EXIT 前 |
| E | NVBit 在前序 kernel 正常出口 | NVBit 在后续 kernel 首条指令前 |

通信间隔固定 **0 cycles**。每个 CTA 总 warp 数分别为 **16、12、8、4**，其中一个 warp 控制暂停，数据 warp 数依次为 15、11、7、3。控制逻辑不单独占用通信 CTA。16 对齐 NCCL 的线程块大小，包含控制 warp，不能用作原版无探针 NCCL 性能数据。

## GB200 的每卡通信 CTA 数

| GPU | AG | RS | 完整张量大小 |
|---:|---:|---:|---:|
| 4 | 4 | 6 | 512 MiB |
| 8 | 2 | 4 | 1 GiB |
| 16 | 1 | 2 | 2 GiB |
| 32 | 1 | 1 | 4 GiB |
| 64 | 1 | 1 | 8 GiB |

[layout.cc](layout.cc) 对真实 communicator 的单项、非原地、每卡 128 MiB 工作调用 [NCCL 2.32.3-1 的 LSA 模型](https://github.com/NVIDIA/nccl/blob/12df1a11afad322be5a204a2db890161cbf8131d/src/tuning/sym_model/lsa.cc#L44-L99)。限定上述两个内核，清除 CTA 覆盖。表中是预期值，实际选型与计划不符、CUDA Graph 的 grid、block 或 cluster 不符均停止。各档保持相同 CTA 数，实际线程数为 512、384、256、128。每个节点在各阶段的 `run*.log` 记录各 rank 的 `LAYOUT`。

## GB200 启动

### 每节点四卡

在 Bridge 根目录运行。DLC 已提供每台的 `NODE_RANK` 或 `RANK`（从 0 开始）和相同的 `MASTER_ADDR`、`MASTER_PORT` 时，按当前分配选择一行，每台执行同一条命令一次，无需 torchrun。

```bash
d=examples/scale-down/05-design/01-bitmap
bash "$d/gb200.sh" --gpu 4  --nnode 1
bash "$d/gb200.sh" --gpu 8  --nnode 2
bash "$d/gb200.sh" --gpu 16 --nnode 4
bash "$d/gb200.sh" --gpu 32 --nnode 8
bash "$d/gb200.sh" --gpu 64 --nnode 16
```

脚本自动读取本机 Bridge 的 Git HEAD，各节点必须使用同一提交。节点 0 通过项目的 [时间戳同步脚本](../../../../scripts/scale-down/common/README.md#run-id-and-log-location) 分发时间戳，结果写入 `results/scale-down/05-design/01-bitmap/gb200-dp<卡数>-<时间>`。自动同步需要 `ip`、`uv` 和可运行 `torch.distributed` 的项目环境。加 `--dry-run` 只预览拓扑，不连接其他节点或创建目录。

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

单节点默认四卡。8 卡都在一台主机上时用 `--gpu 8 --nnode 1`。两卡额外支持 AG 8 CTA、RS 12 CTA，要求设备支持 12 CTA 的 cluster。两卡可用 `CUDA_VISIBLE_DEVICES=0,1 bash examples/scale-down/05-design/01-bitmap/gb200.sh --gpu 2 --nnode 1`。总卡数可设 2、4、8、16、32、64，必须能均分到各节点。节点数默认读取 `NNODES`，显式指定的 `--nnode` 优先。每个节点管理本机所有可见 GPU，可见数量必须等于总卡数除以节点数。单机默认结果在 `results/scale-down/05-design/01-bitmap/gb200-dp<卡数>-<时间>`。

按每机四卡扩展时，16、32、64 卡分别用 `--nnode 4`、`--nnode 8`、`--nnode 16`。每次更换运行目录。节点 0 构建并校验共享二进制，各节点在启动前核对版本、哈希和计划。每阶段仅节点 0 加载所需的 NVBit 工具。节点 0 汇总各节点日志、全局 rank 与 UUID，采集结束后复算并生成 ZIP。只在全部阶段成功且 `status.txt` 为 `complete` 时使用整组结果。

如开发机无法下载 NVBit，可设置 `NVBIT_ARCHIVE` 指向 [NVBit 1.8.2](https://github.com/NVlabs/NVBit/releases/tag/v1.8.2) 的未修改归档。GB200 也会查找 `results/nvbit-182-c8d2459f-aarch64.tar.bz2`。所有来源均按架构校验 SHA256。

## H800 单机

按 [H800 指南](../../../../h800.md) 在 SuperPOD 共享目录中准备独立作业。用已推送的完整 Bridge SHA 从 origin 同步干净 checkout 到作业目录的 `bridge/`，配置 `SCALE_DOWN_ENV_NAME`。以下命令在新作业目录执行，`--gpu` 可选 2、4、8，默认 4。每次测试与重试都需要独立的 MCore checkout 和 allocator 构建。

```bash
bash bridge/examples/scale-down/05-design/01-bitmap/h800.sh --gpu 8 \
    "$STACK" "$HPC_ACCOUNT" "$BRIDGE_BRANCH" "$BRIDGE_SHA" \
    "$MCORE_BRANCH" "$MCORE_SHA" "$MCORE_ORIGIN"
```

[提交器](../nccl-persistent-search/h800-bitmap/submit.sh) 将 CPU 构建、normal GPU 测量和 CPU 复算按 afterok 串联。结果在作业目录的 `flag-kernel/`。H800 若有明确的 NVBit 不支持证据，状态为 `h800-unsupported-use-B`，保留已完成的组及故障日志。漏检、超时、缺少命中或错误输出都会使测试失败。

## 测量口径

- 每个规模 2 个方向 × 4 档 warp × 5 种路径，每个组合测 32 对。每对先做无置位回放测带宽，再按相同数据做一次置位回放测暂停与恢复。共 1,280 对，另有每个组合 1 对预热。无置位 BusBW 按 `(卡数 − 1) × 128 MiB` 除以每轮最慢 GPU 时长的中位数计算。
- `native` 阶段在各布局内交错 A、B、C，`injected` 阶段测 D，`tail` 阶段测 E。后两个阶段只在节点 0 加载 NVBit。验证正常和提前返回路径、插桩目标、SASS 位置、set 和 unset 次数及时序。每次回放校验全量输出、flag 和位图清零、每个 worker 的停发与恢复游标。RS 使用 1–4 的 BF16 整数输入，64 卡部分和不超过 256。
- 后台通信通过 CUDA Graph 和 `ncclMultimemPlanRecordFirst` 先启动，保留 LSA 同步。全部 worker 发出首块后，GPU 0 再等待 250–300 µs（两卡为 50–60 µs）。展开 8 路，256 B L2 优先保留窗口。组播 OR/AND 为 relaxed.sys，位图 volatile 读，无显式 alias fence。独立通信实验没有训练层或 RMSNorm，前后向 SM margin 和 FSDP3 层间 strong sync 不适用。
- GPU 0 的 `pre_write` 是共同起点。`local` 到本卡最后一个 worker 停发，`group` 到全组最后一个 worker 停发，`foreground` 到前台开始，`recovery` 从前台结束到全组最晚的续传首批发出，单位 µs。回放前后各 32 次校时握手，保留校时范围。前台不等待全组暂停 ACK。停发记录不能证明链路已排空。
- `summary.csv` 以 `op,ctas,warps,arm` 分组，`warps` 含控制 warp。`paired.csv` 只在相同方向、CTA、warp、输入和触发时刻下比较。延迟差 `X-Y` 为正表示 Y 更早。完整结果共 40 行汇总和 80 行配对比较，不含表头。不同进程之间可能有负载漂移。
- 新包带 `protocol.txt`，内容为 `bitmap-v2`。旧包按原来的 7 组 AG 方案复算，原标签含义保持不变。不要跨版本按字母直接合并。

## 下载到本地分析

在 Bridge 根目录执行，将默认结果目录下已有 `status.txt` 的各次运行合并成一个 ZIP。

```bash
bash examples/scale-down/05-design/01-bitmap/simplify.sh
```

也可以在命令后追加一个或多个运行目录，例如 `bash "$d/simplify.sh" results/gb200-dp4 results/gb200-dp8`。只需下载脚本打印的 `bitmap-simplify-*.zip`。解压后每次运行一个目录，包含 `summary.csv`、`paired.csv`、`trials.csv`、运行状态、设备及已有的拓扑和版本信息。逐 warp 复算请下载原始完整 ZIP。

## 复算

解压 ZIP 后先在解压目录执行 `sha256sum -c contents.sha256`，再从 Bridge 根目录运行 `python3 examples/scale-down/05-design/01-bitmap/measure.py analyze /path/to/extracted-copy`。复算会重写副本的 `trials.csv`、`summary.csv` 和 `paired.csv`。新包的 `topology.txt` 依次记录总卡数与节点数。兼容此前没有该文件的四卡归档。逐 warp 的 `flag.csv`、每卡的 `events.csv`、计划、日志、SASS 和哈希保留在包内。

### 可选的四卡融合测试

GB200 入口加 `--mbarrier` 可切换到默认 10 CTA、每 CTA 8 对 AG/RS warp 和 1 个控制 warp 的融合测试。[命令、独立功能范围及带宽对照](../../05-desgin-scenario/README.md#融合-ag--rs-的---mbarrier-模式)。
