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

在 Bridge 根目录运行。使用 CUDA 13.0、nvdisasm、Python 3.10+、Git、GNU Make 和支持 multicast 的 GB200。需要已有的 [Shared15 SDK 构建目录](../../04-motivation/06-ag-rs-pause/README.md)，只依赖 build 阶段。默认读 `results/gb200-pause-01`，可用 `--base` 改路径。若已有 SDK，跳过第一条构建命令。

```bash
bash examples/scale-down/04-motivation/06-ag-rs-pause/gb200.sh build results/gb200-pause-01
d=examples/scale-down/05-design/01-bitmap
bash "$d/gb200.sh" --gpu 8 --nnode 2 --dry-run
sha=$(git rev-parse HEAD)
bash "$d/gb200.sh" "$sha" --gpu 4
```

单节点默认四卡。两卡时在已分配 GPU 中选两张可见卡，例如 `CUDA_VISIBLE_DEVICES=0,1 bash "$d/gb200.sh" "$sha" --gpu 2`。总卡数可设 2、4、8、16、32、64，必须能均分到各节点。每个节点启动一次脚本，进程管理本机所有可见 GPU，可见数量必须等于总卡数除以节点数。单机默认结果在 `results/scale-down/05-design/01-bitmap/gb200-dp<卡数>-<时间>`。

### 两节点各四卡

所有节点使用同一提交、共享 SDK、新的共享结果目录和支持硬链接的文件系统。跨主机要求 IMEX 可用，所有 GPU 都能经 NCCL LSA 访问 rank 0。以下命令在两个节点分别执行，第二个节点用 `NODE_RANK=1`。调度器已提供节点编号时直接使用 `NODE_RANK` 或 `RANK`。不需要额外的 torchrun。

```bash
d=examples/scale-down/05-design/01-bitmap
run=results/scale-down/05-design/01-bitmap/gb200-dp8-01
NODE_RANK=0 bash "$d/gb200.sh" "$(git rev-parse HEAD)" "$run" --gpu 8 --nnode 2
```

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
