# GB200 上 AG 和 RS 与背景 GEMM 的重叠

每台 GB200 host 固定使用 4 张 GPU，每卡一个 rank。通信实验要求所有 GPU 在同一 NVLink multicast 域，多机通信要求 MNNVL 和 IMEX 可用。AllGather 和 ReduceScatter 使用各自的 NCCL communicator、对称内存 window 和高优先级 CUDA stream。默认 kernel 为 `AllGather_STMC` 和 `ReduceScatter_LDMC`。 [NCCL MNNVL 设置](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html#nccl-mnnvl-enable)

每组预热后默认测 10 轮，`--rounds` 可设为任意正整数。每轮将启用的通信各执行一次，并将可选的 BF16 GEMM 排入独立的流。各流从同一个 CUDA event 放行。有 GEMM 组默认每轮执行 20 次 GEMM，可用 `--gemm-count` 调整。通信先入队，GEMM 在普通优先级流运行。各 rank 等待本轮全部工作结束后才进入下一轮。CUDA stream priority 影响 CTA 调度，实际通信和计算的重叠由 trace 校验。 [CUDA stream priority](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__STREAM.html) · [NCCL 多 communicator 并发](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/communicators.html#using-multiple-nccl-communicators-concurrently)

## 运行

在仓库根目录使用已激活的 GB200 CUDA PyTorch 环境和支持 GPU Metrics 的 Nsight Systems。通信实验还需要 PyTorch 的 NCCL symmetric memory pool 支持以及 NCCL 2.32.3 或兼容构建。默认查找仓库根目录下的 `NsightSystems-2026.6.1/bin/nsys`，可用 `--nsys` 或 `NSYS_BIN` 覆盖。启动账户要能采集 GPU 性能计数器，并能执行 `nvidia-smi --reset-gpu-clocks`。启动器在每组开始前对所选 GPU 显式解锁并保存命令输出。 [GPU Metrics 权限](https://docs.nvidia.com/nsight-systems/UserGuide/index.html#gpu-metrics)

```bash
bash examples/gb200/nvls-collective-gemm-background/run_benchmark.sh --gpus 4
```

默认依次跑无 GEMM 和有 GEMM 两组。每卡 AG 输出和 RS 输入各为 1 GiB。矩阵形状按 `M,N,K` 设置，默认 `4096,8192,7168`，对应 `[4096,7168] × [7168,8192]`。GPU 指标默认以 20 kHz 采样。下面单跑有 GEMM 组，每轮执行 32 次 GEMM，使用指定的 NCCL 及 50 kHz 采样。

```bash
bash examples/gb200/nvls-collective-gemm-background/run_benchmark.sh \
    --gpus 4 --gemm --gemm-count 32 --gemm-shape 4096,8192,7168 --size-mib 1024 --sample-khz 50 \
    --nccl-lib nccl/nccl-2.32.3/build/lib/libnccl.so.2
```

`--no-gemm` 单跑通信对照。`--dry-run` 查看对应的解锁和采集命令。`--metrics-set` 可替换默认 GB200 GPU 指标配置。

### 选择通信操作

默认同时启用 AG 和 RS。可以将下面的参数传给 `run_benchmark.sh`。

| 参数 | 负载 |
| --- | --- |
| `--no-rs --no-gemm` | 仅 AG |
| `--no-ag --no-gemm` | 仅 RS |
| `--no-rs --gemm` | AG + GEMM |
| `--no-ag --gemm` | RS + GEMM |
| `--no-ag --no-rs` | 仅 GEMM |

保留任一项通信时，省略 `--gemm` 和 `--no-gemm` 会分别运行有 GEMM 和无 GEMM 两组。`--copy-engine` 需要启用 AG。每组至少需要启用一项操作。

### 延迟操作启动

`--delay-ag US` 和 `--delay-rs US` 分别设置 AG 和 RS 的启动延时，`--delay` 是 `--delay-rs` 的别名。`--delay-gemm US` 在每轮第一条 GEMM 前等待一次。参数单位为微秒，默认值为 0。对应操作启用且延时大于 0 时，该 CUDA 流在共同放行后等待。eager 和 CUDA Graph 共用这一路径。

```bash
bash examples/gb200/nvls-collective-gemm-background/run_benchmark.sh \
    --gemm --delay-ag 25 --delay-rs 50 --delay-gemm 10
```

延时用本卡标定的 SM 时钟周期实现，实际启动间隔以 Nsight trace 为准。结果目录名和 JSON 中的 `delay_us` 记录设定值。CUDA event 的各操作 `*_ms` 从等待结束后计时，`*_completion_ms` 从本轮起跑计时，包含延时。离线分析会记录实测重叠，延时导致的零重叠可以正常出报告。

### Green Context 通信隔离

`--green-ag [SMS]` 和 `--green-rs [SMS]` 为对应通信划出独立的 SM 分区。只传开关时每卡划出 8 个 SM，也可显式指定数量。默认关闭，传 `0` 也可关闭。其余启用的操作各用独立的流，共享同一次切分得到的剩余 SM。HBM 和 NVLink 仍由各分区共享。 [CUDA Green Contexts](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-programming-guide/04-special-topics/green-contexts.html)

```bash
bash examples/gb200/nvls-collective-gemm-background/run_benchmark.sh \
    --gemm --green-ag --green-rs 16 --cuda-graph
```

启用时需要 CUDA 13.0 或更新版本的 toolkit、驱动及 C++ 编译器。启动器从 `CUDA_HOME`（默认 `/usr/local/cuda`）编译 CUDA Driver API helper。`--green-ag` 用于 SM kernel 版 AG。使用 `--copy-engine` 时可用 `--green-rs` 隔离 RS。

CUDA 13.0 使用 `cuDevSmResourceSplitByCount` 从同一次切分获得等规格 SM 组，再按请求组合出 AG 和 RS 的分区。通信的 SM 数必须符合 GPU 的分组粒度，GB200 通常是 8 个 SM 的倍数。其余操作使用该次切分返回的剩余 SM，程序会核对实际分配数量。toolkit 和驱动都支持 CUDA 13.1 的 `cuDevSmResourceSplit` 时，helper 逐分区指定 SM 数。 [CUDA 13.0 Driver API](https://docs.nvidia.com/cuda/archive/13.0.3/cuda-driver-api/group__CUDA__GREEN__CONTEXTS.html)

通信结束后，SM 分区保持到 context 销毁。剩余分区上的 GEMM 仍使用原来的 SM。要在通信结束后使用那部分 SM，可等待通信完成事件，再向拥有相应分区的 green context stream 提交新的工作。 [CUDA Green Context 生命周期](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__GREEN__CONTEXTS.html)

各 rank 的计时 JSON 记录 `green_partition_sms` 的实际 SM 数。离线分析从 Nsight SQLite 校验各操作的 green context，`summary.json` 记录各 rank 的 `green_context_ids`。

### CUDA Graph

```bash
bash examples/gb200/nvls-collective-gemm-background/run_benchmark.sh --gpu 16 --cuda-graph
```

加 `--cuda-graph` 后，每个 rank 在预热后捕获一轮中启用的操作，再按 `--rounds` 回放。每次回放结束后，各 rank 仍同步再进入下一轮。当前 NCCL 2.32.3 路径需要 CUDA driver API 12.9 或更新版本，以支持图内多个 communicator 的重叠。 [NCCL CUDA Graph 用法](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/cudagraph.html)

图回放结果的目录名与报告名带 `-cuda-graph`。Nsight 按节点采集，显示图内 kernel 和拷贝，离线分析按每轮 graph launch 归因。 [Nsight CUDA Graph Trace](https://docs.nvidia.com/nsight-systems/UserGuide/index.html#cuda-graph-trace)

### Copy-engine AllGather

```bash
bash examples/gb200/nvls-collective-gemm-background/run_benchmark.sh --gpu 16 --copy-engine
```

`--copy-engine` 让 AG 使用 NCCL 的 multicast copy-engine 路径，每卡把自己的 BF16 shard 拷贝到 multicast window。启用 RS 时仍使用 `ReduceScatter_LDMC`。有 GEMM 和无 GEMM 两组都使用相同的 AG 路径。可搭配 `--cuda-graph`，NCCL 2.32.3 在图捕获时用 `cudaMemcpyAsync` 提交 AG 数据拷贝。结果目录和报告名带 `-copy-engine`。 [仓库的 NVLS 对照配置](../nvls-collective/README.md)

离线分析会核对每个 rank 的 AG 数据拷贝量等于一个 shard，并合并该 host 采到的源 rank 数据拷贝区间，计算和 RS、GEMM 的重叠。全局 `collective_bandwidth.json` 的 AG 完成时间仍包含 NCCL 同步。Nsight trace 中的 AG 数据拷贝时长单独记入本机结果。

### 多 host

`--gpu` 和 `--gpus` 都指定总卡数。例如 `--gpu 16` 是 4 个 host。每台 host 各运行一次相同的命令，使用相同的 master 地址、端口和实验参数，并将 `--node-rank` 分别设为 0、1、2、3。

```bash
bash examples/gb200/nvls-collective-gemm-background/run_benchmark.sh --gpu 16 \
    --node-rank "$NODE_RANK" --master-addr "$MASTER_ADDR" --master-port 29500
```

启动器也读取调度器提供的 `NODE_RANK` 或 `RANK`，以及 `MASTER_ADDR` 或 `DLC_MASTER_ADDR`。`MASTER_PORT` 可设置基准端口。前一个端口用来交换统一的时间戳，无 GEMM 组和有 GEMM 组使用基准端口及其下一个端口。需要时可设置 `GLOO_SOCKET_IFNAME` 和 `NCCL_SOCKET_IFNAME`。通信量必须能均分为总卡数个 BF16 shard，例如 12 卡可用 `--size-mib 1023`。

### 按 rank 采集

`--profile-ranks all` 是默认值，每台 host 采一份包含本机全部 rank 的报告。传逗号分隔的全局 rank 编号可只采指定进程及其 GPU 指标，编号从 0 开始。多机运行时各台 host 使用同一份列表。所有 rank 继续参加通信并保存 CUDA event 计时。

以下命令在 16 卡作业中只采 host 1 上的全局 rank 5，并在有 GEMM 组测量 3 轮。

```bash
bash examples/gb200/nvls-collective-gemm-background/run_benchmark.sh --gpu 16 \
    --node-rank "$NODE_RANK" --master-addr "$MASTER_ADDR" --master-port 29500 \
    --profile-ranks 5 --rounds 3 --gemm
```

## 结果

每组在 `results/gb200/nvls-collective-gemm-background/` 下创建独立目录。目录名前缀为 `ag-rs-`、`ag-`、`rs-` 或 `gemm-only-`，并记录通信量（如有）、GEMM 次数与形状、采样率（kHz）、GPU 数和 `yymmdd-hhmmss` 时间戳。`.nsys-rep` 文件名还带 host 编号，例如 `ag-rs-1024MiB-gemm-gemms20-mnk4096x8192x7168-20kHz-gpu16-261129-190505-node0.nsys-rep`。打开报告后，各 rank 的 NVTX 时间线上都能看到覆盖采集轮次的 `nvls-gemm-case/<报告名>` 标注。

- 通信组生成 `collective_bandwidth.json`，汇总启用的通信带宽。每轮取所有 rank 从本地起跑 event 到该 collective 完成的最长时长，用每卡完整 RS 输入或 AG 输出的字节数除以该时长，单位为十进制 GB/s。
- 服务器保存原始 `.nsys-rep`、各 rank 的 CUDA event 计时、NCCL 日志和启动参数。使用显式 `--profile-ranks` 列表时，每个选中 rank 都有自己的 `<目录名>-nodeN-rankR.nsys-rep`。多机结果按 `node0/`、`node1/` 等落盘，全局带宽文件在 `node0/`。
- 默认指标集在报告的 GPU Metrics 下显示 `NVLink RX User Data` 和 `NVLink TX User Data`。每个方向的 request 和 response 都有 `Bytes`、`GB/s` 和 `Throughput %`。
- `DRAM` 轨道分别显示读、写的 `Sectors`、`GB/s` 和 `Throughput %`。每个 sector 按 32 字节换算吞吐。

## 下载后在本机分析

在 GPU 服务器上完成采集后，将整组结果下载至本机仓库的 `results/gb200/nvls-collective-gemm-background/`，保留原始报告和计时。SQLite 导出和分析在本机 Docker 中执行，无需 GPU。下面的镜像包含 Nsight Systems CLI 2026.6.1 和 Python。其他采集版本应使用兼容的 CLI。 [Nsight Dockerfile](../../../skills/ncu-report-analysis/assets/Dockerfile)

在本机仓库根目录运行，替换目录名和 host 编号。单机时将 `node_dir` 设为 `"$case_dir"`，并保留 `node=0`。

```bash
case_dir=results/gb200/nvls-collective-gemm-background/ag-rs-1024MiB-gemm-gemms20-mnk4096x8192x7168-20kHz-gpu16-261129-190505
node=0
node_dir="$case_dir/node$node"
report="$node_dir/${case_dir##*/}-node$node.nsys-rep"
image="${NSYS_DOCKER_IMAGE:-nsight-tools:cuda13.0-ncu2026.4-nsys2026.6}"

docker run --rm -v "$(pwd):/work" -w /work "$image" \
    nsys export --type=sqlite --output="$node_dir/trace.sqlite" "$report"

docker run --rm -v "$(pwd):/work" -w /work "$image" \
    python3 examples/gb200/nvls-collective-gemm-background/analyse_nsys.py \
    --sqlite "$node_dir/trace.sqlite" --output-dir "$node_dir" \
    --ranks 4 --rank-offset "$((node * 4))" --mode gemm --size-mib 1024 --frequency-hz 20000 --rounds 10
```

分析上面只采 rank 5 的报告时，将 `report` 指向 `node1/` 下以 `-node1-rank5.nsys-rep` 结尾的文件，并传 `--ranks 1 --rank-offset 5 --rounds 3`。同一 host 有多份报告时，为每份报告使用独立的 SQLite 文件和分析输出目录。

按实际实验填写 `--mode`、`--size-mib`、`--frequency-hz` 和 `--rounds`，其中 20 kHz 对应 20000 Hz。`--no-ag` 和 `--no-rs` 与采集时一致。纯 GEMM 组用 `--mode gemm --no-ag --no-rs`，可省略 `--size-mib`。GEMM 次数默认从 trace 推断，可用 `--gemm-count` 显式校验。

每份报告单独生成 `summary.json`、`rounds.csv` 和 `gpu_metrics.csv`，时间戳使用该 host 的时基。GPU 指标 CSV 给出 RS、单项 AG 或纯 GEMM 窗口，以及启用操作的重叠窗口。指标包括 HBM 读写和 NVLink 收发吞吐及带宽占比。NVLink 按方向合计 request 和 response 字节数，占比相对于 GB200 每方向 900 GB/s。计数涵盖窗口内的全部活动。
