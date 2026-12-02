# GB200 AG、RS 与 NCCL-EP

两个 NCCL-EP 入口默认使用同一台 GB200 的四张 NVLink GPU。每卡用固定 seed 生成 4096 个 BF16 token 的路由，每卡 16 个专家，top-k=10。专家执行 hidden=8192、FFN=2048 的 grouped SwiGLU 前向。每个用例复用相同的输入、路由和权重。

| 用例 | 在同一个 CUDA event 放行的操作 |
| --- | --- |
| `moe-only` | MoE 前向单跑 |
| `ag-dispatch`、`rs-dispatch`、`ag-rs-dispatch` | AG、RS 或 AG+RS 与 dispatch |
| `ag-combine`、`rs-combine`、`ag-rs-combine` | 专家计算结束后，AG、RS 或 AG+RS 与 combine |

NCCL-EP 先在独立 communicator 上完成初始化，使用普通优先级流。启动器为初始化中使用未注册缓冲区的普通 collective 保留 Ring 回退。随后 AG 和 RS 各创建独立 communicator、注册对称窗口并使用高优先级流。计时前校验 AG 命中指定的路径，RS 命中 `ReduceScatter_LDMC`。

## 运行与版本选择

激活 PyTorch 2.13、启用了 NCCL-EP 的 TE 2.21 和 NCCL 2.32.3 环境，从仓库根目录运行。

```bash
qos=examples/gb200/nvls-collective-qos
bash "$qos/run_gb200_nccl_ep_v2.sh" --gpus 4 --nnodes 1 --profile none
bash "$qos/run_gb200_nccl_ep_v3.sh" --gpus 4 --nnodes 1 --profile none
```

`run_gb200_nccl_ep_v2.sh` 默认使用 TE 2.21 附带的 NCCL-EP 0.2.0。`run_gb200_nccl_ep_v3.sh` 使用 NCCL-EP 0.3.0，优先读取已设置的 `NCCL_EP_HOME`，默认从 `nccl/nccl-extensions-v0.2.0/build/nccl-2.32.3.*` 中选择最近的完整构建。两者均可用 `--nccl-ep-home DIR` 指向指定的安装前缀。每个 rank 通过 `ncclEpGetVersion` 校验实际加载的库，记录版本和路径。为版本对照使用同一份 NCCL 2.32.3 库，可通过 `--nccl-lib PATH` 指定。[0.3.0 安装脚本](../../../install/install-nccl-2.32.3-ep-0.3.0.sh)

### 编号用例

默认依次启动下面 7 组，也可显式传 `--suite`。编号在两种 EP 版本和三种 AG 路径中通用。`--case-id NN` 可单跑一组。每组只运行自己的用例，`01` 提供独立的 `moe-only` 对照。

| 编号 | 用例 |
| --- | --- |
| `01` | `moe-only` |
| `02` | `ag-dispatch` |
| `03` | `ag-combine` |
| `04` | `rs-dispatch` |
| `05` | `rs-combine` |
| `06` | `ag-rs-dispatch` |
| `07` | `ag-rs-combine` |

v2 和 v3 的编号结果都保存在 `results/gb200/nvls-collective-qos/` 下。以 32 卡为例，STMC、Copy Engine 和 TMA 分别使用 `nccl-ep-suite-32gpu/`、`nccl-ep-suite-32gpu-copy-engine/` 和 `nccl-ep-suite-32gpu-tma/`。可用 `--log-dir DIR` 自定义父目录。一次套件运行共享一份时间戳。目录名和 Nsight 文件名以同一编号和用例名开头，并标出 EP 版本及所选 AG 路径。`command.txt` 记录该组的具体命令，`summary.json` 记录 `case_id` 和 `case`。

```bash
bash "$qos/run_gb200_nccl_ep_v2.sh" --case-id 06 --copy-engine --profile nsys --dry-run
```

### EP 调用模式

默认直接调用 TE 的 `ep_dispatch` 和 `ep_combine`，按表中的时点放行背景通信。`--fused` 使用相同入口，并在各 rank 设置 `NVTE_EP_FUSED_PREPARE_DISPATCH=1`。融合模式要求 EP group 位于同一个 NVLink 域内。预先设置该环境变量也会选中融合模式。

`--wait` 把 dispatch 拆成 `ep_prepare` 和 `_ep_dispatch_raw`。对 AG 与 dispatch 的用例，每个 rank 在元数据 AG 和接收布局完成后放行背景通信，再用 NCCL 的 AG 启动完成事件放行 token dispatch。对 AG 与 combine 的用例，背景通信在专家计算完成后放行，combine 等待 AG 启动事件。无背景 AG 的用例也记录拆分后的 dispatch 时长，可用 `01 --wait` 做配对对照。有背景 AG 的 `--wait` 用例支持 STMC 和 TMA STMC，需要 CUDA 12.3 或更新版本的启动事件支持。实际 kernel 重叠以 trace 为准。

```bash
bash "$qos/run_gb200_nccl_ep_v2.sh" --case-id 02 --fused --profile nsys
bash "$qos/run_gb200_nccl_ep_v2.sh" --case-id 02 --wait --profile nsys
```

`--fused` 和 `--wait` 互斥。结果目录和 Nsight 报告名分别以 `-fused` 或 `-wait` 结尾，JSON 记录 `ep_mode`。在 `--wait` 中，`dispatch_ms` 覆盖 prepare 到 token dispatch 的完整阶段，`prepare_ms` 和 `dispatch_payload_ms` 记录各段时长。dispatch 的重叠和同轮慢速比使用 `dispatch_payload` 区间。Nsight 里可用 `prepare`、`ag` 和 `dispatch_payload` 的 NVTX 区间定位对应 kernel。

### AllGather 路径对照

两个版本都支持以下三种 AG 路径。固定 EP 版本、GPU 数、数据量和 SM 分区，分别运行三种路径，再按用例比较各组的 `summary.json`。

| 参数 | AllGather | `ag_transport` |
| --- | --- | --- |
| 默认 | `AllGather_STMC` | `stmc` |
| `--copy-engine` | Multicast Copy Engine AG | `ce-multicast` |
| `--tma-ag` | `AllGather_TmaSTMC` | `tma-stmc` |

```bash
bash "$qos/run_gb200_nccl_ep_v2.sh" --profile none --copy-engine
bash "$qos/run_gb200_nccl_ep_v2.sh" --profile none --tma-ag
```

两种可选路径都要求所有 rank 具有至少 10.0 的 compute capability。Copy Engine AG 可配合 `--green-rs`，`--green-ag` 用于 CUDA kernel 版 AG。结果目录和 Nsight 报告名带 `copy-engine` 或 `tma-ag`。

## 多主机运行

`--gpus` 指全局 GPU 数。超过 4 卡时默认每个 host 用 4 卡，`--gpus 32` 对应 8 个 host、每个 host 4 个 rank。可用 `--nnodes` 或 `NNODES` 指定其他等分方式。各 host 选取 `CUDA_VISIBLE_DEVICES` 中的前若干张卡，未设置时从本机设备 0 起选。AG 和 RS 至少需要 3 张 GPU，并要求 `--size-mib` 能按全局卡数等分 BF16 分片。

32 卡示例使用同一个 NVLink multicast 域内的 8 台 host，每台可见 4 张 GPU。每台各启动一次，`NODE_RANK` 分别为 `0` 到 `7`，`MASTER_ADDR` 为所有 host 可访问的 rank 0 地址。所有 host 使用同一 EP 版本、AG 路径和用例编号。将 `LOG_DIR` 设为共享结果目录。

```bash
qos=examples/gb200/nvls-collective-qos
bash "$qos/run_gb200_nccl_ep_v2.sh" --gpus 32 --nnodes 8 \
    --node-rank "$NODE_RANK" --master-addr "$MASTER_ADDR" --master-port 29500 \
    --profile none --log-dir "$LOG_DIR"
```

加上 `--case-id 06` 即可单跑第 6 组。将 `--profile none` 换为 `--profile nsys` 可在每台 host 采集报告。启动器也读取 `RANK` 和 `DLC_MASTER_ADDR`，命令行参数可覆盖环境变量。多机套件用起始端口减 1 同步时间戳，7 组从起始端口依次使用 7 个端口。上面的命令使用 `29499` 至 `29506`。所有 host 设置相同的 `RUN_TIME` 时可省去时间戳同步。

Gloo 网卡由仓库的 [网卡选择脚本](../../../scripts/scale-down/common/gloo_socket_ifname.sh) 检查。优先使用 IPv4 可用的 `GLOO_SOCKET_IFNAME`，也接受 `GLOO_IFNAME`。自动选择时单机优先 `eth0`，多机优先 `bond1`，另一个作为备选。`NCCL_SOCKET_IFNAME` 默认使用同一接口。多主机运行启用 NCCL MNNVL 和 cuMem，并校验 AG 和 RS 实际使用的 multicast 路径。

## Green Context

`--green-ag [SMS]` 和 `--green-rs [SMS]` 分别为 AG 和 RS 划出独立 SM 分区。MoE 使用剩余分区，每组都保留相同配额。未启用分区的 collective 也使用剩余 SM。裸开关按 NCCL CTA 模型自动选分区，显式数值使用驱动支持的 SM 数。专家 GEMM 使用 PyTorch 的 BF16 grouped GEMM，在当前 CUDA stream 上发起。

```bash
bash "$qos/run_gb200_nccl_ep_v2.sh" --profile nsys --green-ag --green-rs
bash "$qos/run_gb200_nccl_ep_v3.sh" --profile nsys --green-ag 8 --green-rs 8
```

Green Context 复用 GEMM 对照的 CUDA helper，需 CUDA 13.0 或更新的 toolkit 和驱动以及 C++ 编译器。可用 `CUDA_HOME` 和 `CXX` 指定工具链。每个 rank 的 `green_partition_sms` 记录实际分区。各分区共享 HBM 和 NVLink。[Green Context 实现说明](../nvls-collective-gemm-background/README.md#green-context-通信隔离)

## 结果

每组默认测 10 轮，完整 AG 输出和完整 RS 输入都是每卡 1024 MiB。使用 `--rounds` 和 `--size-mib` 调整，`--dry-run` 可预览命令。显式传 `--all-cases` 可在一次启动的每轮分别计时全部 7 个用例，默认结果位于 `results/gb200/nvls-collective-qos/nccl-ep-<版本>/`。可用 `--output-dir` 指定单次启动的目录。

`summary.json` 的 `median_max_rank_ms` 汇总各组最慢 rank 的阶段耗时。默认套件可用重叠组的阶段耗时除以 `01` 组对应阶段的耗时，比较独立作业的中位数。`ep_comparison` 记录实测重叠次数。AG+RS 用例要求 AG、RS 和目标 EP 阶段三方相交。`--all-cases` 还会用有重叠的样本与同 rank、同轮的 MoE 单跑配对，计算 `median_paired_slowdown`。`timings.rank*.json` 保存逐轮耗时、路由计数和 SM 分区。

以 `--profile none` 比较耗时。`--profile nsys` 在每个 host 为本组采集一份报告，编号用例的报告名形如 `06-ag-rs-dispatch-nccl-ep-0.2.0-1024MiB-10rounds-copy-engine-gpu32-node0.nsys-rep`。启用 Green Context 时，名称还会带上分区选项。多机运行的各 host 资料在编号目录的 `node<N>` 子目录，全局汇总写到该组的 `node0/summary.json`。按 `nvls-moe/<case>/<rank>/<round>/<op>` 的 NVTX 区间核对目标用例和对照。

## 4 卡 AG、RS 与 P2P push/pull

`run_gb200_p2p.sh` 分别启动 push 和 pull。每个 rank 都与另外三个 rank 交换数据，默认每条有向边传 64 MiB BF16。push 由发送端 SM 发起 NVLink 写，pull 由接收端 SM 发起 NVLink 读。两组都使用 NCCL SIMPLE P2P，并逐 rank 检查实际连接的传输方向。AG 和 RS 继续使用 `AllGather_STMC` 和 `ReduceScatter_LDMC`。[P2P 读写基准](../nvls-collective/p2p_push_pull_benchmark.py)

每个方向跑 P2P、AG、RS、AG+RS 的单独对照，以及 AG+P2P、RS+P2P、AG+RS+P2P。并发操作由同一个 CUDA event 放行。完整 AG 输出和 RS 输入默认每卡 1024 MiB，可用 `--size-mib` 调整。每条 P2P 边的负载由 `--p2p-size-mib` 设置。

```bash
p2p=examples/gb200/nvls-collective-qos/run_gb200_p2p.sh
bash "$p2p" --profile none --green-ag --green-rs
bash "$p2p" --profile nsys --workload pull --green-ag --green-rs
```

`--green-ag` 和 `--green-rs` 用当前负载在未分区的 NCCL 2.32.3 上预跑，以 TUNING 日志里**实际 launch** 的 `nchannels` 为 CTA 数，再按驱动粒度划分 SM。4 卡 GB200、1024 MiB 的 GEMM 背景参考运行记录了 AG 4 CTA、RS 6 CTA。新脚本在分区后和计时后都核对实际 CTA 数，记录 `unpartitioned_collective_ctas`、`collective_ctas` 和 `green_partition_sms`。P2P 使用剩余 SM，所有单跑和并发用例保留相同分区。[参考基准](../nvls-collective-gemm-background/README.md#green-context-通信隔离)

结果写入 `results/gb200/nvls-collective-qos/p2p/` 下对应运行的 `push/` 和 `pull/`。`summary.json` 的慢速比用同 rank、同轮的样本配对，AG+RS+P2P 要求三个 CUDA event 区间相交。使用 `--profile none` 的时间比较性能。`--profile nsys` 的报告名带有方向，形如 `p2p-pull-ag-rs-1024MiB-64MiB-per-peer-10rounds.nsys-rep`，用于核对 kernel 重叠、分区和 NVLink 计数。
