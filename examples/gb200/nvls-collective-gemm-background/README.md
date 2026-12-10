# AG 和 RS 与背景 GEMM 的重叠

每卡运行一个 rank，默认总共使用 4 张 GPU。通信组至少需要 3 张 GPU，且所有参与 GPU 必须在同一个 NVLink multicast 域，多机通信要求 MNNVL 和 IMEX 可用。AllGather 和 ReduceScatter 使用各自的 NCCL communicator、对称内存 window 和高优先级 CUDA stream。默认 kernel 为 `AllGather_STMC` 和 `ReduceScatter_LDMC`。 [NCCL MNNVL 设置](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html#nccl-mnnvl-enable)

每组预热后默认测 10 轮，`--rounds` 可设为任意正整数。每轮将启用的通信各执行一次，并将可选的 BF16 GEMM 排入独立的流。各流从同一个 CUDA event 放行。有 GEMM 组默认每轮执行 20 次 GEMM，可用 `--gemm-count` 调整。通信先入队，GEMM 在普通优先级流运行。各 rank 等待本轮全部工作结束后才进入下一轮。CUDA stream priority 影响 CTA 调度，实际通信和计算的重叠由 trace 校验。 [CUDA stream priority](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__STREAM.html) · [NCCL 多 communicator 并发](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/communicators.html#using-multiple-nccl-communicators-concurrently)

## 运行

在仓库根目录使用已激活的 CUDA PyTorch 环境和支持 GPU Metrics 的 Nsight Systems。通信实验还需要 PyTorch 的 NCCL symmetric memory pool 支持以及 NCCL 2.32.3 或兼容构建。默认查找仓库根目录下的 `NsightSystems-2026.6.1/bin/nsys`，可用 `--nsys` 或 `NSYS_BIN` 覆盖。启动账户需要 GPU 性能计数器的采集权限。启动器默认在每组开始前执行 `nvidia-smi --reset-gpu-clocks`，并保存命令输出。节点上选中的 GPU 包含 Hopper 时，自动保留该节点的当前 GPU 时钟。也可用 `--skip-clock-reset` 手动保留当前时钟。 [GPU Metrics 权限](https://docs.nvidia.com/nsight-systems/UserGuide/index.html#gpu-metrics)

```bash
bash examples/gb200/nvls-collective-gemm-background/run_benchmark.sh --gpus 4
```

默认依次跑无 GEMM 和有 GEMM 两组。每卡 AG 输出和 RS 输入各为 1 GiB。矩阵形状按 `M,N,K` 设置，默认 `4096,8192,7168`，对应 `[4096,7168] × [7168,8192]`。GPU 指标默认以 20 kHz 采样。下面单跑有 GEMM 组，每轮执行 32 次 GEMM，使用指定的 NCCL 及 50 kHz 采样。

```bash
bash examples/gb200/nvls-collective-gemm-background/run_benchmark.sh \
    --gpus 4 --gemm --gemm-count 32 --gemm-shape 4096,8192,7168 --size-mib 1024 --sample-khz 50 \
    --nccl-lib nccl/nccl-2.32.3/build/lib/libnccl.so.2
```

`--no-gemm` 单跑通信对照。`--dry-run` 查看对应的采集命令和启用的时钟操作。默认 GPU 指标配置面向 GB200，H20 和 H800 采集时可用 `--metrics-set gh100`。 [Nsight Systems GPU 指标](https://docs.nvidia.com/nsight-systems/UserGuide/index.html#available-metrics)

### 通信对 TP=4 GEMM 的影响

| 配置 | 输入 | 每卡 BF16 权重 | 每卡输出 |
| --- | --- | --- | --- |
| 默认 | `4096 × 7168` | `7168 × 8192`，58,720,256 参数，112 MiB | `4096 × 8192` |
| TP=4 | `4096 × 7168` | `7168 × 2048`，14,680,064 参数，28 MiB | `4096 × 2048` |

TP=4 用例沿输出维 `N` 做列并行分片，每卡保持 4096 个 token 和 7168 维输入。套件复用下方的 Green Context 通信扫描。每档使用相同的 SM 配额，依次运行纯 TP=4 GEMM 和 TP=4 GEMM 加通信，分别测 AG、RS 和 AG + RS 的影响。默认每轮执行 10 次 GEMM，每项通信的每卡逻辑载荷为 4096 MiB。

```bash
bash examples/gb200/nvls-collective-gemm-background/run_gb200_comm_influence_on_tp4_gemm.sh --dry-run
```

默认 4 卡共跑 23 组，其中 `22` 与 `23` 是 AG + RS 的配对用例，可用 `--case-id NN` 单独运行。比较同一 rank 配对用例的 `gemm_ms`，并用 Nsight trace 核对实际重叠。同尺寸的归一化对照见 [RMSNorm 实验](../nvls-collective-rmsnorm-background/README.md)。

### 4 卡 AG 与 NCCL-EP

MoE dispatch/combine 与对称 AG 的四卡对照，以及 AG 的 SM 分区配置，见 [NVLS Collective QoS](../nvls-collective-qos/README.md)。

### GB200 和 Hopper 大流量 GEMM 实验

两个 GEMM 套件按相同顺序运行 13 组。GB200 的 GEMM、TMA 和 Copy Engine 套件默认在单台主机使用 4 张 GPU，可用 `--gpus N`（别名 `--gpu`）设置总卡数。Hopper 使用单机 8 卡和 Nsight 的 `gh100` 指标集，可用 `--metrics-set` 覆盖指标集。每卡的 AG 输出和 RS 输入默认均为 1024 MiB。同一次运行的各组共享一个时间戳。

```bash
bash examples/gb200/nvls-collective-gemm-background/run_gb200_gemm_influnce_on_large_flow.sh \
    --gpus 8 --log-dir ./logs/gb200-large-flow --dry-run
bash examples/gb200/nvls-collective-gemm-background/run_hopper_8gpu.sh \
    --log-dir ./logs/hopper-large-flow --dry-run
```

GB200 跨主机运行时用 `--nnodes` 指定主机数，总卡数需要能均分。下例在两台主机各运行一次，`NODE_RANK` 分别为 `0` 和 `1`，`MASTER_ADDR` 指向 rank 0 所在主机。各主机使用相同的实验参数和 rendezvous 端口，可用 `--master-port` 指定基准端口。

```bash
bash examples/gb200/nvls-collective-gemm-background/run_gb200_gemm_influnce_on_large_flow.sh \
    --gpus 8 --nnodes 2 --node-rank "$NODE_RANK" --master-addr "$MASTER_ADDR"
```

3 卡可用 `--gpus 3 --size-mib 1023` 让载荷均分。1 或 2 卡只支持纯 GEMM，GEMM 套件选 `--case-id 02`，TMA RS store 和 Copy Engine 套件选 `--case-id 01`。

各组默认写入 `results/gb200/nvls-collective-gemm-background/<套件名>/<编号>-<用例>/`。GB200 的结果目录名包含配置的总卡数，例如 32 卡 CE 套件使用 `run_gb200_32gpu_ce_influnce_on_large_flow`。终端、目录名、Nsight 报告名和 NVTX 用例标签使用相同的编号，例如 `01-ag-rs-1024MiB-no-gemm-…`。`--log-dir DIR` 指定各组目录的父目录，`--dry-run` 预览将执行的命令。

第 11 组在独立的 Green Context 中运行 AG 和 RS，第 12 组让相同的分区空闲。两组的 GEMM 都在剩余 SM 上执行，可在相同 SM 配额下比较有无通信的 GEMM 耗时。

第 13 组以第 03 组的 AG + RS + GEMM 为对照，通过 `--delay-gemm 10` 在共同放行后、每轮第一条 GEMM 前等待 10 µs。

GEMM、TMA 和 Copy Engine 套件都支持 `--case-id NN`，按各自的两位编号单跑一组。以下命令只采集 GB200 的第 13 组，可加 `--dry-run` 预览。

```bash
bash examples/gb200/nvls-collective-gemm-background/run_gb200_gemm_influnce_on_large_flow.sh --case-id 13
```

### Hopper GEMM 对通信的影响

[Hopper 启动器](run_hopper_8gpu_gemm_influence_on_comm.sh) 默认使用单节点 8 卡，也支持 `--gpus 4`。两种卡数均默认每项通信每卡 1024 MiB，AG 和 RS 各固定 2 CTA。每组测 10 轮，并跑组每轮执行 20 次 `4096,8192,7168` BF16 GEMM。Nsight Systems 用 Hopper 指标集以 2 kHz 采集 HBM 和 NVLink。上游 NCCL 2.32.3 支持该配置。计时 JSON 保存 CTA 配置，rank 0 的 NCCL 日志须核对实际发射的 `AllGather_STMC` 和 `ReduceScatter_LDMC` 及 CTA 数。

用例 `01`–`13` 沿用 GB200 的负载和编号，`14`–`17` 补齐纯通信基线。Green Context 配对的每项通信均预留相同的 SM 分区。用 `collective_bandwidth.json` 比较同一配对中最慢 rank 的通信完成时间或逻辑带宽中位数，用 CUDA 时间线核对重叠。

| 通信模式 | 无 GEMM | 有 GEMM |
| --- | ---: | ---: |
| AG + RS | `01` | `03`、`13` |
| AG | `14` | `05`–`07` |
| RS | `15` | `08`–`10` |
| AG + RS，CUDA Graph | `16` | `04` |
| AG + RS，Green Context | `17` | `11` |

```bash
bash examples/gb200/nvls-collective-gemm-background/run_hopper_8gpu_gemm_influence_on_comm.sh --gpus 4 --dry-run
```

在 SuperPOD 的 `normal` 分区申请单节点 `--gpus-per-node=4 --ntasks-per-node=1`，8 卡测试对应改为 `--gpus-per-node=8` 并省略 `--gpus 4`。加载已有 Hopper 环境后去掉 `--dry-run`，用 `--nccl-lib "$NCCL_HOME/lib/libnccl.so.2"` 固定运行时库。若改用定制 NCCL，先在 `cpu` 分区编译 `sm_90` 库，再用 `--nccl-lib` 指向共享盘上的产物。

### Green Context 下通信对 GEMM 的影响

`01` 组在整卡上单独运行 GEMM。之后依次扫描 AG 和 RS，从 1 CTA 到各自上限。每档先采集 baseline，保留通信分区并只运行 GEMM，再采集 influence，在相同分区配置上执行通信与 GEMM。最后两组使用各自上限，同时保留 AG 和 RS 分区，分别采集两项通信都空闲和两项通信都运行的情况。用各 rank 计时 JSON 的 `gemm_ms` 做同组配对比较。

这些入口默认每轮连续执行 10 次 GEMM。GB200 默认每卡 AG 输出和 RS 输入各为 4096 MiB，每组采集 10 轮，GPU Metrics 以 20 kHz 采样。4 卡的 1024 MiB 采集中，AG 4 CTA 和 RS 6 CTA 的完成时间约为 2.1 ms，10 次默认形状 GEMM 约为 2.9–3.2 ms。4096 MiB 为延长重叠窗口留出余量，覆盖率以实际 trace 为准。

Hopper 8 卡入口默认每卡 AG 输出和 RS 输入各为 8192 MiB，每组采集 3 轮。GPU Metrics 以 2 kHz 采样，只采集 DRAM 读写与 NVLink 收发的请求和响应用户数据，提供流量计数、GB/s 和吞吐占比。可用 `--size-mib N` 指定每项通信每卡的逻辑载荷，上限为 8192 MiB。CUDA 和 NVTX 时间线用于匹配实际重叠的 GEMM kernel。 [Hopper 指标配置](hopper-hbm-nvlink.config)

| 平台 | 总卡数 | AG 上限（CTA） | RS 上限（CTA） | 用例数 |
| --- | ---: | ---: | ---: | ---: |
| GB200 | 4（默认） | 4 | 6 | 23 |
| GB200 | 8 | 2 | 4 | 15 |
| GB200 | 16 | 1 | 2 | 9 |
| GB200 | 32 或 64 | 1 | 1 | 7 |
| H20（Hopper） | 8 | 2 | 2 | 11 |

GB200 套件用下方 1024 MiB CTA 模型表固定扫描上限。H20 固定 AG 和 RS 各扫描 1 和 2 CTA，便于和已有 8 卡采集比较。CUDA 按支持的粒度向上分配物理 SM。在 2 SM 粒度下，1/2 CTA 都预留 2 SM，3/4 CTA 预留 4 SM，5/6 CTA 预留 6 SM。32 卡的单通信组每卡预留 2 SM，AG + RS 组预留两个 2-SM 分区。计时 JSON 的 `green_fixed_ctas` 是配置的通信 CTA 数，`green_partition_sms` 是实际分区大小。通信组从 NCCL 日志校验实际发射的 CTA 数。 [CUDA Green Context SM 分区规则](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/green-contexts.html)

```bash
bash examples/gb200/nvls-collective-gemm-background/run_gb200_comm_influnce_on_gemm.sh --dry-run
bash examples/gb200/nvls-collective-gemm-background/run_hopper_8gpu_comm_influnce_on_gemm.sh --dry-run
```

32 卡按 8 台主机、每台 4 卡部署时，在每台主机上运行一次以下命令。`NODE_RANK` 为 `0` 到 `7`，`MASTER_ADDR` 指向 rank 0 主机，参与 GPU 位于同一个 NVLink multicast 域，且 MNNVL 和 IMEX 可用。

```bash
bash examples/gb200/nvls-collective-gemm-background/run_gb200_comm_influnce_on_gemm.sh \
    --gpus 32 --nnodes 8 --node-rank "$NODE_RANK" --master-addr "$MASTER_ADDR" --dry-run
```

可用 `--case-id NN` 选择单组。执行采集时去掉 `--dry-run`。

### AG pause 下通信对 GEMM 的影响

`run_gb200_comm_with_pause_influnce_on_gemm.sh` 扫描 AG + RS + GEMM 和 AG + GEMM 两种负载。默认 CUDA Graph、每项通信每卡 4096 MiB、每轮 10 次 GEMM。每个 CTA 配置先跑同 SM 配额的纯 GEMM，再用同一份 NCCL 库扫描 AG pause，包含 0 cycles 的并跑对照。AG + GEMM 组关闭 RS，对照和并跑都只为 AG 预留 SM。可用 `--no-cuda-graph` 采集 eager 对照。

```bash
bash install/install-nccl-2.32.3-cta.sh --with-pause
bash examples/gb200/nvls-collective-gemm-background/run_gb200_comm_with_pause_influnce_on_gemm.sh \
    --gpus 32 --nnodes 8 --node-rank "$NODE_RANK" --master-addr "$MASTER_ADDR" --dry-run
```

默认加载 `nccl/nccl-2.32.3-cta-with-pause/build/lib/libnccl.so.2`，可用 `--nccl-lib` 指定同版本的库。运行时核对 `2.32.3-cta-pause` 版本横幅和 `NCCL_SYM_AG_STMC_PAUSE_CYCLES` 的实读值。pause 是每个 warp 发完 4 KiB multicast store 后等待的 SM 周期数，结果目录和计时 JSON 均记录该值。

| GPU 数 | AG / RS CTA | 主扫描 pause（cycles） | 历史平衡档 | 近半 AG 带宽档 |
| ---: | ---: | --- | ---: | ---: |
| 4 | 4 / 6 | `0,1024,2560,3072,4096,5120` | 3072 | 5120 |
| 8 | 2 / 4 | `0,1024,2560,3072,4096,5120` | 3072 | 5120 |
| 16 | 1 / 2 | `0,1024,2560,3072,4096,5120` | 3072 | 5120 |
| 32 | 1 / 1 | `0,4096,6144,7168,8192,10240` | 7168 | 10240 |
| 64 | 1 / 1 | `0,8192,14336,16384,18432,22528` | 16384 | 22528 |

选点参考 1024 MiB 的静态扫描。相对 0 cycles 的并跑 AG，低损失档在历史数据中保留约 98%–100% 带宽。5120 cycles 用相邻实测点的 AG kernel 时长线性插值，估计保留约 47%–49%。32 和 64 卡的末档实测保留约 52% 和 51%。新用例的载荷和执行模式有变化，各档的实际平衡点及带宽保留率以本次采集为准。 [历史扫参数据](../../../documents/gb200/figures/03-pause-cycle/pause_sweep_summary.csv)

4 和 8 卡为两种负载各加一组 1 CTA 扫描，启用的通信各用一个 Green Context，每个通信分区预留 2 个物理 SM。两组都扫 `0,256,1024,1536,2048,4096`，用于定位低 CTA 配额下的变化。每组的首个用例是纯 GEMM 对照，后六个用例按该组的 pause 顺序执行。

| GPU 数 | AG + RS + GEMM 主组 | AG + RS + GEMM 1 CTA 组 | AG + GEMM 主组 | AG + GEMM 1 CTA 组 |
| --- | --- | --- | --- | --- |
| 4 或 8 | `01`–`07` | `08`–`14` | `15`–`21` | `22`–`28` |
| 16、32 或 64 | `01`–`07` | — | `08`–`14` | — |

例如，默认 4 卡的 `17` 是 AG 4 CTA 与 GEMM 并跑，AG pause 为 1024 cycles。

在每项通信每卡 4096 MiB 的全尺寸 GEMM 联合组实测中，已测档位里 4 卡在 3072 cycles、32 卡在 6144 cycles 的通信尾部最短。下表在原编号后追加 AG 开始限速和 AG/RS 完成时间交叉附近的测点。新增 case 复用上表对应组的纯 GEMM 和 0 cycles 对照。

| GPU 数 | AG + RS + GEMM 主组 | AG + RS + GEMM 1 CTA 组 | AG + GEMM 主组 | AG + GEMM 1 CTA 组 |
| --- | --- | --- | --- | --- |
| 4 | `29`–`32` 对应 `1536,2048,2816,2944` | `33` 对应 `1280` | `34`–`36` 对应 `1536,1792,2048` | `37` 对应 `1280` |
| 8 | `29` 对应 `2048` | — | `30` 对应 `2048` | — |
| 16 | `15` 对应 `2048` | — | `16` 对应 `2048` | — |
| 32 | `15`–`17` 对应 `5120,6400,6656` | — | `18` 对应 `5120` | — |
| 64 | `15`–`16` 对应 `11264,12288` | — | `17`–`18` 对应 `11264,12288` | — |

TP=4 入口沿用上述 case 编号、通信规模、SM 配额和 pause 值，每卡 BF16 GEMM 固定为 `M,N,K = 4096,2048,7168`。结果默认保存到 `run_gb200_<卡数>gpu_comm_with_pause_influence_on_tp4_gemm/`。在仓库根目录执行，采集时去掉 `--dry-run`。

```bash
bash "$PWD/examples/gb200/nvls-collective-gemm-background/run_gb200_comm_with_pause_influence_on_tp4_gemm.sh" \
    --case-id 35 --dry-run
```

默认 4 卡的 AG 4 CTA + TP=4 GEMM 低 pause 扫描可依次运行 `15 16 17 34 35 36 18`，覆盖纯 GEMM 对照和 `0,1024,1536,1792,2048,2560` cycles。

新入口在单机和多机上都按 `<用例>/nodeN/` 保存。用 `simplify.py` 复制共用结果路径下的 `node0`，保留用例目录层级，并在源目录旁生成 `-simplify` 目录供下载。

```bash
python examples/gb200/nvls-collective-gemm-background/simplify.py \
    results/gb200/nvls-collective-gemm-background/run_gb200_32gpu_comm_with_pause_influnce_on_gemm
```

### TMA 与 Copy Engine 大流量对照

这些套件默认单机运行，每卡 AG 输出或 RS 输入为 1024 MiB，共 10 个计时轮，采样率为 20 kHz。启用 GEMM 时每轮执行 20 次 `4096,8192,7168` BF16 GEMM。各组用 eager 模式从同一个 CUDA event 放行，不加启动延时或 SM 分区。可用 `--dry-run` 预览各组的参数、库路径和结果目录。

| 平台 | TMA AG | TMA RS store | Copy Engine |
| --- | --- | --- | --- |
| GB200（默认 4 卡） | [4 组](run_gb200_tma_influnce_on_large_flow.sh) | [5 组](run_gb200_tma_rs_store_influnce_on_large_flow.sh) | [5 组](run_gb200_ce_influnce_on_large_flow.sh) |
| 8 卡 Hopper（含 H20） | — | [5 组](run_hopper_8gpu_tma.sh) | [5 组](run_hopper_8gpu_ce.sh) |

TMA AG 运行 `06`–`09`。GB200 和 Hopper 的 TMA RS store 入口都使用 `01`–`05`。比较 TMA AG 对 GEMM 耗时的影响时，使用相同配置的 TMA RS store `01` 作为纯 GEMM 基线。

| 套件 | 组号 | 负载 | 对照目的 |
| --- | --- | --- | --- |
| TMA RS store、CE | `01` | 纯 GEMM | 基准 GEMM 耗时 |
| TMA RS store | `02` / `03` | stock LDMC / TMA-store LDMC，纯 RS | 各实现的独跑带宽 |
| TMA RS store | `04` / `05` | stock LDMC / TMA-store LDMC + GEMM | 加入 GEMM 后的 RS 带宽及其保留比例 |
| TMA AG | `06` / `07` | STMC / TmaSTMC，纯 AG | TMA 对独跑 AG 带宽的影响 |
| TMA AG | `08` / `09` | STMC / TmaSTMC + GEMM | TMA 对并发 AG 带宽的影响 |
| CE | `02` / `03` | STMC / multicast CE，纯 AG | 两种 AG 各自的持续时间与流量 |
| CE | `04` / `05` | STMC / multicast CE AG + GEMM | 比较 AG 对 GEMM 的减速 |

TMA RS store 套件的 `03` 和 `05` 加载 `2.32.3-rs-tma-store`，其余通信组默认加载原版 NCCL 2.32.3。两个安装脚本在 GB200 使用 `--arch sm_100`，在 H20 使用 `--arch sm_90`。`--nccl-lib PATH` 或 `NCCL_LIB` 指定对照库，TMA RS store 的 `--tma-rs-nccl-lib PATH` 指定 RS 补丁库。原版 NCCL 的 `AllGather_TmaSTMC` 要求 Blackwell 或更新的 GPU。 [原版 NCCL 构建](../../../install/install-nccl-2.32.3.sh) · [TMA RS 构建](../../../install/install-nccl-2.32.3-rs-tma-store.sh)

- **RS 带宽保留率**用 `04/02` 和 `05/03` 的逻辑带宽比值，`05/04` 给出并发时的速度比。以实测 `RS ∩ GEMM` 窗口覆盖至少 90% 的 RS kernel 时长作为充分重叠的判据。用纯 RS 的 512 / 1024 / 2048 MiB 校准带宽。若 1024 和 2048 MiB 的独跑带宽相差不超过 5%，并发达到同版独跑带宽的 95% 可视为接近独跑上限。NVLink RX/TX 和 HBM 读写分别看时序及持续吞吐，并按各机实际可用链路解释物理利用率。
- **AG 带宽**比较 TMA AG 套件的 `07/06` 和 `09/08`，使用 `collective_bandwidth.json` 中完整 AG 输出除以最慢 rank 的完成时间，同时观察 GEMM 耗时和实际重叠时长。
- **CE 对 GEMM 的影响**把 `04` 和 `05` 的 `gemm_ms` 分别与 `01` 配对，报告完整 GEMM 序列的减速。用全 rank 的 Nsight trace 核对 CE 数据拷贝覆盖了哪些 GEMM，以及拷贝结束后 GEMM 的 kernel 时长。AG 的完整完成时间包含同步，CE payload 区间用于标记 GEMM 所处的带宽压力窗口。H20 用 `gh100` 采集并查看原始 Nsight 计数和计时 JSON。

每个对照在同一台机器、同一组 GPU 上复跑至少三次，报告每次中位数、配对差值和 rank 间离散程度。启动前确认 GPU 在同一个 NVLink multicast 域，结果中用 NCCL 日志和 trace 核对库版本、kernel 或 CE 拷贝路径、实际 CTA 数及重叠时间。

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

`--green-ag [SMS]` 和 `--green-rs [SMS]` 为对应通信划出独立的 SM 分区。只传开关时，各 rank 读取本卡的 CUDA compute capability 并通过 Gloo 求通信组的最小值。脚本用原版 NCCL 2.32.3 的单项通信代价模型，根据设备、总卡数和 `--size-mib` 为 AG 和 RS 分别选择 CTA 数。它从小到大比较候选，选第一个预测耗时在上限方案的 1.025 倍以内的候选。对应 communicator 的 `min_ctas` 和 `max_ctas` 均使用选出的值。每个 CTA 预算 1 SM，再按 CUDA 支持的粒度向上取整。 [CTA 选择规则](https://github.com/NVIDIA/nccl/blob/v2.32.3-1/src/tuning/sym_model/lsa.cc#L44-L95) · [AG 模型](https://github.com/NVIDIA/nccl/blob/v2.32.3-1/src/tuning/sym_model/lsa_a2a.cc) · [基础模型](https://github.com/NVIDIA/nccl/blob/v2.32.3-1/src/tuning/sym_model/lsa_base.cc)

每卡 AG 输出和 RS 输入各 1024 MiB 时，模型得到以下 CTA 数。两种通信同在各自的 communicator 上，每次 launch 只有一项工作。

| 总 GPU 数 | GB200 的 AG / RS CTA | SM90 的 AG / RS CTA |
| --- | --- | --- |
| 4 | 4 / 6 | 4 / 4 |
| 8 | 2 / 4 | 2 / 2 |
| 16 | 1 / 2 | 1 / 1 |
| 32 | 1 / 1 | 1 / 1 |
| 64 | 1 / 1 | 1 / 1 |

显式传入 SM 数时按指定数量分配，传 `0` 或省略开关时关闭对应分区。启用隔离后，GEMM 使用每卡总 SM 数减去 AG 和 RS 专用 SM 数后的分区。其他没有专用分区的操作也使用剩余分区，各自使用独立的流。HBM 和 NVLink 由各分区共享。

`--green-ag-ctas N` 和 `--green-rs-ctas N` 将对应 communicator 的 `min_ctas` 和 `max_ctas` 都设为 N，并按 CUDA 的分配粒度保留至少 N 个 SM。使用 `--no-ag` 或 `--no-rs` 时，对应的分区可在 GEMM 对照中保持空闲。

需要同配额的纯 GEMM 对照时，使用 `--gemm --no-ag --no-rs --green-ag --green-rs`。两个通信分区仍按相同的 GPU 数和设备信息分配，GEMM 在剩余分区执行。

```bash
bash examples/gb200/nvls-collective-gemm-background/run_benchmark.sh \
    --gemm --green-ag --green-rs 16 --cuda-graph
```

启用时需要 CUDA 13.0 或更新版本的 toolkit、驱动及 C++ 编译器。启动器从 `CUDA_HOME`（默认 `/usr/local/cuda`）编译 CUDA Driver API helper。`--green-ag` 用于 SM kernel 版 AG。使用 `--copy-engine` 时可用 `--green-rs` 隔离 RS。

toolkit 和驱动都支持 CUDA 13.1 的 `cuDevSmResourceSplit` 时，按 2 SM 向上取整，1 CTA 对应最小的 2 SM 分区。CUDA 13.0 使用 `cuDevSmResourceSplitByCount`。请求超出普通分组的粒度时，helper 放宽协同调度约束，查询驱动可提供的最小 SM 组，再按该粒度切分。该路径可能限制大线程块集群，benchmark 将 NCCL 通信器的 CGA cluster size 设为 0。两种路径都核对实际分区大小与剩余 SM 数。 [CUDA 13.0 Driver API](https://docs.nvidia.com/cuda/archive/13.0.3/cuda-driver-api/group__CUDA__GREEN__CONTEXTS.html) · [CUDA 13.1 Driver API](https://docs.nvidia.com/cuda/archive/13.1.1/cuda-driver-api/group__CUDA__GREEN__CONTEXTS.html)

通信结束后，SM 分区保持到 context 销毁。剩余分区上的 GEMM 仍使用原来的 SM。要在通信结束后使用那部分 SM，可等待通信完成事件，再向拥有相应分区的 green context stream 提交新的工作。 [CUDA Green Context 生命周期](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__GREEN__CONTEXTS.html)

各 rank 的计时 JSON 记录本卡 compute capability 和总 SM 数、通信组最小 compute capability、模型选出的 `green_auto_ctas`，以及实际分配的 `green_partition_sms`。`green_relaxed_coscheduling` 表示是否放宽 CUDA 13.0 的协同调度约束。离线分析从 Nsight SQLite 校验各操作的 green context，`summary.json` 记录各 rank 的 `green_context_ids`。

### CUDA Graph

```bash
bash examples/gb200/nvls-collective-gemm-background/run_benchmark.sh --gpus 16 --cuda-graph
```

加 `--cuda-graph` 后，每个 rank 在预热后捕获一轮中启用的操作，再按 `--rounds` 回放。每次回放结束后，各 rank 仍同步再进入下一轮。当前 NCCL 2.32.3 路径需要 CUDA driver API 12.9 或更新版本，以支持图内多个 communicator 的重叠。 [NCCL CUDA Graph 用法](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/cudagraph.html)

图回放结果的目录名与报告名带 `-cuda-graph`。Nsight 按节点采集，显示图内 kernel 和拷贝，离线分析按每轮 graph launch 归因。 [Nsight CUDA Graph Trace](https://docs.nvidia.com/nsight-systems/UserGuide/index.html#cuda-graph-trace)

### Copy-engine AllGather

```bash
bash examples/gb200/nvls-collective-gemm-background/run_benchmark.sh --gpus 16 --copy-engine
```

`--copy-engine` 让 AG 使用 NCCL 的 multicast copy-engine 路径，每卡把自己的 BF16 shard 拷贝到 multicast window。启用 RS 时仍使用 `ReduceScatter_LDMC`。有 GEMM 和无 GEMM 两组都使用相同的 AG 路径。可搭配 `--cuda-graph`，NCCL 2.32.3 在图捕获时用 `cudaMemcpyAsync` 提交 AG 数据拷贝。结果目录和报告名带 `-copy-engine`。 [仓库的 NVLS 对照配置](../nvls-collective/README.md)

离线分析会核对每个 rank 的 AG 数据拷贝量等于一个 shard，并合并该 host 采到的源 rank 数据拷贝区间，计算和 RS、GEMM 的重叠。全局 `collective_bandwidth.json` 的 AG 完成时间仍包含 NCCL 同步。Nsight trace 中的 AG 数据拷贝时长单独记入本机结果。

### TMA AllGather 和 ReduceScatter

`--tma-ag` 在 Blackwell 或更新的 GPU 上选择 NCCL 2.32.3 自带的 `AllGather_TmaSTMC`。它用 TMA 从 HBM 读取数据，再将数据从 shared memory 写入 multicast window。`--tma-ag` 与 `--copy-engine` 互斥。

`--tma-rs` 加载 `2.32.3-rs-tma-store`。该版本的 `ReduceScatter_LDMC` 继续使用 `multimem.ld_reduce`，将对齐的规约结果写入 shared memory，再由 TMA 批量写回本卡 HBM。两种开关可独立使用，也可同时使用。启动器默认预加载 `nccl/nccl-2.32.3-rs-tma-store/build/lib/libnccl.so.2`，可用 `--nccl-lib PATH` 或 `NCCL_LIB` 指定另一个构建位置。

```bash
bash install/install-nccl-2.32.3-rs-tma-store.sh
bash examples/gb200/nvls-collective-gemm-background/run_benchmark.sh \
    --gpus 4 --gemm --tma-ag --tma-rs
```

大流量套件只在包含对应通信的用例中启用 TMA。Hopper 用 `bash install/install-nccl-2.32.3-rs-tma-store.sh --arch sm_90` 构建 RS 补丁库。`run_hopper_8gpu.sh --tma-rs` 会使用 `build-sm_90/lib/libnccl.so.2`。直接调用 `run_benchmark.sh` 时，用 `--nccl-lib` 传入该库路径。TMA 用例的 Green Context 自动分区采用 STMC 和 LDMC 的 CTA 模型，便于在同一 SM 配额下对照。

目录名带 `-tma-ag` 或 `-tma-rs`。各 rank 检查加载的 RS 库版本标记，rank 0 核对 NCCL 的通信路由。计时和分析 JSON 用 `ag_transport: tma-stmc` 和 `rs_transport: ldmc-tma-store` 记录相应路径。

### GPU 数量和多 host

`--gpus N` 指定总卡数，`--gpu` 是别名。默认按每台最多 4 卡推算 host 数，可用 `--nnodes` 或 `NNODES` 指定 host 数。总卡数需能均分。例如 `--gpus 16` 默认是 4 台各 4 卡，`--gpus 8 --nnodes 4` 是 4 台各 2 卡。只有 1 或 2 张卡时，可加 `--no-ag --no-rs` 运行纯 GEMM。

各 host 在启动 Nsight 和重设时钟前通过 Gloo 汇总 CUDA 可见 GPU。启动器从每台 host 的可见设备中按 `nvidia-smi` 索引选卡，卡数不足或选中同一 GPU 两次时报告错误。每台 host 各运行一次相同的命令，使用相同的 master 地址、端口和实验参数。下面 16 卡配置的 `--node-rank` 分别设为 0、1、2、3。

```bash
bash examples/gb200/nvls-collective-gemm-background/run_benchmark.sh --gpus 16 \
    --node-rank "$NODE_RANK" --master-addr "$MASTER_ADDR" --master-port 29500
```

启动器也读取调度器提供的 `NODE_RANK` 或 `RANK`，以及 `MASTER_ADDR` 或 `DLC_MASTER_ADDR`。`MASTER_PORT` 可设置基准端口。前一个端口用于 GPU 检查和统一时间戳，无 GEMM 组和有 GEMM 组使用基准端口及其下一个端口。需要时可设置 `GLOO_SOCKET_IFNAME` 和 `NCCL_SOCKET_IFNAME`。通信量必须能均分为总卡数个 BF16 shard，例如 3、6 或 12 卡可用 `--size-mib 1023`。

### 按 rank 采集

`--profile-ranks all` 是默认值，每台 host 采一份包含本机全部 rank 的报告。传逗号分隔的全局 rank 编号可只采指定进程及其 GPU 指标，编号从 0 开始。多机运行时各台 host 使用同一份列表。所有 rank 继续参加通信并保存 CUDA event 计时。

以下命令在 16 卡作业中只采 host 1 上的全局 rank 5，并在有 GEMM 组测量 3 轮。

```bash
bash examples/gb200/nvls-collective-gemm-background/run_benchmark.sh --gpus 16 \
    --node-rank "$NODE_RANK" --master-addr "$MASTER_ADDR" --master-port 29500 \
    --profile-ranks 5 --rounds 3 --gemm
```

## 结果

直接运行 `run_benchmark.sh` 时，每组默认在 `results/gb200/nvls-collective-gemm-background/` 下创建独立目录。`--log-dir DIR` 可将各组的日志、计时 JSON 和 Nsight 报告保存到指定根目录。相对路径以启动时的工作目录为基准。目录名前缀为 `ag-rs-`、`ag-`、`rs-` 或 `gemm-only-`，并记录通信量（如有）、GEMM 次数与形状、采样率（kHz）、GPU 数和 `yymmdd-hhmmss` 时间戳。`.nsys-rep` 文件名还带 host 编号，例如 `ag-rs-1024MiB-gemm-gemms20-mnk4096x8192x7168-20kHz-gpu16-261129-190505-node0.nsys-rep`。打开报告后，各 rank 的 NVTX 时间线上都能看到覆盖采集轮次的 `nvls-gemm-case/<报告名>` 标注。

- 通信组生成 `collective_bandwidth.json`，汇总启用的通信带宽。每轮取所有 rank 从本地起跑 event 到该 collective 完成的最长时长，用每卡完整 RS 输入或 AG 输出的字节数除以该时长，单位为十进制 GB/s。
- 服务器保存原始 `.nsys-rep`、各 rank 的 CUDA event 计时、NCCL 日志和启动参数。使用显式 `--profile-ranks` 列表时，每个选中 rank 都有自己的 `<目录名>-nodeN-rankR.nsys-rep`。多机结果按 `node0/`、`node1/` 等落盘，全局带宽文件在 `node0/`。
- GB200 指标集在报告的 GPU Metrics 下显示 `NVLink RX User Data` 和 `NVLink TX User Data`。每个方向的 request 和 response 都有 `Bytes`、`GB/s` 和 `Throughput %`。
- `DRAM` 轨道分别显示读、写的 `Sectors`、`GB/s` 和 `Throughput %`。每个 sector 按 32 字节换算吞吐。

## 下载后在本机分析

在 GPU 服务器上完成采集后，将整组结果下载至本机仓库的 `results/gb200/nvls-collective-gemm-background/`，保留原始报告和计时。下方 SQLite 分析要求 GB200 的带宽元数据。Hopper 可通过原始 Nsight 报告和计时 JSON 对照。SQLite 导出和分析在本机 Docker 中执行，无需 GPU。下面的镜像包含 Nsight Systems CLI 2026.6.1 和 Python。其他采集版本应使用兼容的 CLI。 [Nsight Dockerfile](../../../skills/ncu-report-analysis/assets/Dockerfile)

在本机仓库根目录运行，替换目录名、host 编号和每台主机的 rank 数。单机时将 `node_dir` 设为 `"$case_dir"`，并保留 `node=0`。

```bash
case_dir=results/gb200/nvls-collective-gemm-background/ag-rs-1024MiB-gemm-gemms20-mnk4096x8192x7168-20kHz-gpu16-261129-190505
node=0
local_ranks=4
node_dir="$case_dir/node$node"
report="$node_dir/${case_dir##*/}-node$node.nsys-rep"
image="${NSYS_DOCKER_IMAGE:-nsight-tools:cuda13.0-ncu2026.4-nsys2026.6}"

docker run --rm -v "$(pwd):/work" -w /work "$image" \
    nsys export --type=sqlite --output="$node_dir/trace.sqlite" "$report"

docker run --rm -v "$(pwd):/work" -w /work "$image" \
    python3 examples/gb200/nvls-collective-gemm-background/analyse_nsys.py \
    --sqlite "$node_dir/trace.sqlite" --output-dir "$node_dir" \
    --ranks "$local_ranks" --rank-offset "$((node * local_ranks))" \
    --mode gemm --size-mib 1024 --frequency-hz 20000 --rounds 10
```

分析上面只采 rank 5 的报告时，将 `report` 指向 `node1/` 下以 `-node1-rank5.nsys-rep` 结尾的文件，并传 `--ranks 1 --rank-offset 5 --rounds 3`。同一 host 有多份报告时，为每份报告使用独立的 SQLite 文件和分析输出目录。

按实际实验填写 `--mode`、`--size-mib`、`--frequency-hz` 和 `--rounds`，其中 20 kHz 对应 20000 Hz。`--no-ag` 和 `--no-rs` 与采集时一致。纯 GEMM 组用 `--mode gemm --no-ag --no-rs`，可省略 `--size-mib`。GEMM 次数默认从 trace 推断，可用 `--gemm-count` 显式校验。

每份报告单独生成 `summary.json`、`rounds.csv` 和 `gpu_metrics.csv`，时间戳使用该 host 的时基。GPU 指标 CSV 给出 RS、单项 AG 或纯 GEMM 窗口，以及启用操作的重叠窗口。指标包括 HBM 读写和 NVLink 收发吞吐及带宽占比。NVLink 按方向合计 request 和 response 字节数，占比相对于 GB200 每方向 900 GB/s。计数涵盖窗口内的全部活动。
