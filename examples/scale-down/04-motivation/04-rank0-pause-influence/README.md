# GB200 和 H800 上单卡 AG、RS pause 对 GEMM 和 RMSNorm 的影响

用 **`--pause-rank N --base-pause 0`** 只给全局 rank N 的 SM 通信 kernel 加 pause。两项默认值都是 0。其他卡照常计算和通信，仍可能在集合通信同步点等待目标卡。

例如单机 4 卡只把 rank 2 的 AG、RS pause 设为 4096 SM cycles，rank 0、1、3 始终为 0。脚本会先测全卡 0 的对照。加 `--dry-run` 可以只预览配置。

```bash
d=examples/scale-down/04-motivation/04-rank0-pause-influence
bash "$d/run_gb200_rank0_pause_influence_on_gemm.sh" --gpu 4 \
    --pause-rank 2 --base-pause 0 --pause 4096
```

`--pause-rank` 的范围是 0 到总卡数减一。单机按 CUDA 可见顺序从 0 编号，物理卡可查 `run.json` 中的 UUID。多机使用 `节点编号 × 每节点卡数 + local rank`，所有节点传同一个值。例如每节点 4 卡时，`--pause-rank 5` 只选 node1 的 local rank 1。结果中查看 `pause_rank` 和各卡的 `ag_cycles`、`rs_cycles`，核对实际编码的周期。

沿用 [02 的五个 BF16 算子](../02-comm-influence-on-kernels/README.md)。各 rank 在自己的 GPU 上执行相同形状的算子。采集节点固定为 node0，`rank0-summary.csv` 始终观察全局 rank 0。若目标在其他节点，node0 报告只能观察它对本节点的影响。

各入口共用 [suite.sh](suite.sh) 和 [benchmark.py](benchmark.py)。常规 pause 扫描依次测独跑、1 CTA 占位、SM STMC AllGather、SM LDMC ReduceScatter SUM，最后单独跑一组 **1 MiB CE multicast AllGather**。每次正式测量回放前所有 rank 做一次图外 AllReduce。通信组在同一张 CUDA Graph 中将一种通信与计算并发执行，组末等两者完成。CE 对照与 SM 扫描分开回放。

GB200 和 H800 的 `.nsys-rep` 都在 GPU Metrics 下记录 `NVLink TX User Data` 和 `NVLink RX User Data`。展开后可按采样区间查看请求和响应的 `Bytes`、`GB/s` 和 `Throughput %`（相对计数器持续峰值）。默认 `--metric 100000`，约每 10 µs 一次。H800 默认只采 rank 0 的计数器，用 `--all-rank-metrics` 覆盖所有可见卡。

## Nsight Systems 文件名与时间线

每份报告对应一个基础暂停值，包含该次运行的所有请求档位。文件名保留平台、通信方向和算子，统一加上 `rank0-pause` 和 `base-pause-<周期数>`。例如 `gb200-rank0-pause-ag-rs-gemm-base-pause-0.nsys-rep` 和 `gb200-rank0-pause-ag-rs-gemm-base-pause-1024.nsys-rep`。选择非零目标卡或只同步模式时追加 `-pause-rank-N` 或 `-sync-only`。完整文件名保存在 `run.json` 的 `nsys_report` 中。旧报告仍可打包和分析。

在 NVTX 时间线上，每组回放显示目标卡的实际周期、其他卡的基础周期、方向和原始请求值。例如 `rank0-pause-1024 / base-pause-1024 / ag / requested-512` 表示请求 512，因基础暂停为 1024，实际所有卡均为 1024 SM cycles。目标卡编号随 `--pause-rank` 变化。只同步时显示 `rank2-sync-only / base-pause-0 / ag`。内层保留逐次回放的 `rank0_comm` 标记。

## 目标 rank 只同步的极端对照

加 **`--sync-only`** 后，`--pause-rank` 选中的卡保留通信 CTA、进入和结束两次 LSA 同步以及并发计算，跳过本卡的数据循环。其余卡按原分片大小通信，全部卡的 pause 均为 0。以下两条命令分别演示 GB200 单机运行和 H800 预览。

```bash
d=examples/scale-down/04-motivation/04-rank0-pause-influence
bash "$d/run_gb200_rank0_pause_influence_on_gemm.sh" --gpu 4 --op ag --pause-rank 2 --sync-only
bash "$d/h800.sbatch" --dry-run profile-margin1 --pause-rank 2 --sync-only
```

| 方向 | 目标卡的行为 | 输出校验 |
|---|---|---|
| `--op ag` | 不发起 STMC 广播，仍接收其他卡的广播 | 所有卡的目标分片保持初值 −1，其他分片逐一检查发送方的值 |
| `--op rs` | 不发起 LDMC 归约读取，也不写回本卡输出。硬件仍会响应其他卡的 LDMC 请求 | 目标卡的输出保持 −1，其他卡仍按全部输入求和 |

若要观察一张卡不发送分片的效果，选 `--op ag`。同步本身仍有控制流量。RS 下目标卡仍可能有大量 TX Responses。两种对照都刻意缺少一个输出分片，仅用于算子干扰实验，不能用于训练或验证完整集合通信的数值正确性。

默认 `--op both` 时依次测独跑、1 CTA 占位、一次 AG 配置和一次 RS 配置。只同步模式不接受非零 pause，跳过 CE 初始化和 CE 对照。回放前用 Gloo barrier 对齐进程，省去 GPU AllReduce。CUDA Graph、通信先启动和 SM margin 保持原设置。比较常规扫描时需考虑两种图外对齐方式的差别。

沿用 V5 after-STG 库。捕获后先检查原始 Plan 的类型、长度、pause 和 QoS，仅将目标卡的 `task.work.nElts` 清零，上传后逐字节回读核对。预热和正式测量分别检查输出。`run.json` 中 `sync_only=true`，各 rank 的 `plan_nelts` 记录 AG 字节数和 RS 的 BF16 元素数。NVTX 用 `sync-only-r2` 标识本例，避免与正常发数的 0 cycles 档混淆。

运行目录带 `-sync-only`。自动打包时同样加 `--sync-only`，例如 `bash "$d/simplify.sh" --gpu 4 --pause-rank 2 --sync-only`。常规扫描默认不选这些目录。`analyse.py` 和 `ag_analysis.py` 均支持该模式。AG 计数器预期每卡 RX 为 N−1 个分片，目标卡 TX 为 0，其余卡各发一个分片。TX 容差按单个分片的 1% 计算。没有全员发数的基线，相关变化率留空。`ag_analysis.py --plot` 生成 `ag-sync-only.png` 和 `ag-sync-only.svg`，展示各卡的实际耗时。

## 常规扫描的基础暂停和 CE 对照

`--base-pause B` 对 SM AG、RS 共用，单位为 SM cycles，默认 0，范围 0–4294967295。每个请求值 P 对应一张图。目标 rank 使用 `max(P, B)`，其他 rank 使用 `B`。脚本会补齐请求值 0 作为全卡暂停 B 的基线。多个请求值落到相同周期时保留各自的回放和统计。

```bash
d=examples/scale-down/04-motivation/04-rank0-pause-influence
bash "$d/run_gb200_rank0_pause_influence_on_gemm.sh" --gpu 4 \
    --base-pause 1024 --pause 0,512,2048 --dry-run
```

这个例子中，每个 SM 方向的 rank 0 实际暂停 1024、1024、2048 cycles，rank 1–3 始终暂停 1024 cycles。独跑、占位和 CE 都不应用 SM pause。多节点启动时所有节点必须传相同的基础值。

- `--op` 只选择 SM 方向。每个算子始终有一组 `ce_ag`，沿用相同的计算、预热和测量次数。每个 rank 调用一次 `ncclMultimemCeAllGather` 发送本地 BF16 分片。NCCL 按 1,048,576 B 拆分，最后一块按剩余大小发送。每卡分片至少 1 MiB，即 `--size-mib` 不小于总卡数。默认 DP32 每卡 256 块，DP8 每卡 1024 块。
- CE 使用 ZERO CTA 和 `NCCL_CE_MC_SELF_IMPORT=1`。图外先用相同粒度初始化两次同步窗口。捕获时复用 [02 的就绪检查](../02-comm-influence-on-kernels/ce_ready.cc)，计算与第一块拷贝共用 ready 依赖，末尾等待 complete。所有配置保持同一算子的 SM margin。

## 算子和 SM 设置

| 启动脚本 | 算子 | 形状 | SM 设置 |
|---|---|---|---|
| [run_gb200_rank0_pause_influence_on_gemm.sh](run_gb200_rank0_pause_influence_on_gemm.sh) | B1 FC2 dX | 4096 × 17408 × 5120 | 不设外部 margin |
| [run_gb200_rank0_pause_influence_on_gemm_more_wave.sh](run_gb200_rank0_pause_influence_on_gemm_more_wave.sh) | B9 O dX | 4096 × 6144 × 5120 | 不设外部 margin |
| [run_gb200_rank0_pause_influence_on_gemm_more_wave_with_margin.sh](run_gb200_rank0_pause_influence_on_gemm_more_wave_with_margin.sh) | B9 O dX | 4096 × 6144 × 5120 | `NVTE_EXT_MARGIN_SM=1`，TE 请求 151 SM |
| [run_gb200_rank0_pause_influence_on_rmsnorm.sh](run_gb200_rank0_pause_influence_on_rmsnorm.sh) | Q RMSNorm 前向 | 98304 × 256 | 默认 margin 1 |
| [run_gb200_rank0_pause_influence_on_rmsnorm_hidden.sh](run_gb200_rank0_pause_influence_on_rmsnorm_hidden.sh) | 主干 RMSNorm 前向 | 4096 × 5120 | 默认 margin 1 |

GEMM 按 M/N/K 列出，采用 TE `general_gemm`、NN 布局。151 SM 是选核提示，需结合实际 kernel 和 grid 比较。RMSNorm 按行数和行宽列出，采用 TE `rmsnorm_fwd`、epsilon 1e-6、zero-centered gamma。前反向环境变量均设为选中方向最大的 CTA 数，前向调用显式传入该值，所有对照保持一致。只执行前向，不测反向。

## H800 单机运行

### DP8 全卡采集，统一预留 1 SM

本轮用 `profile-margin1`。只测 FC2 dX（[带 margin 入口](run_h800_rank0_pause_influence_on_gemm_with_margin.sh)）、O dX（`gemm_more_wave_with_margin`）、Q RMSNorm 和 Hidden RMSNorm 四种形状。两个 GEMM 都设置 `NVTE_EXT_MARGIN_SM=1`，向 TE 请求 131 SM。RMSNorm 前后向 margin 均为 1，只执行前向。独跑和占位也用同一配置。沿用完整 CUDA Graph、通信先启动和计算流等待启动事件的依赖，无训练层边界。八卡保留系统时钟。

每个算子先测独跑、1 CTA placeholder，再分别测 1 CTA AG、1 CTA RS 和一组 CE AG。两个 SM 方向各请求 **0、4096、8192、16384 SM cycles**，默认基础暂停为 0。共 44 组配置，每组预热 2 次、回放 5 次，每次 10 个串行计算 kernel。每卡完整通信缓冲区为 8192 MiB。

```bash
bash examples/scale-down/04-motivation/04-rank0-pause-influence/h800.sbatch --dry-run profile-margin1 --pause-rank 2
```

`--all-rank-metrics` 在所有可见卡以 100 kHz 采集 [NVLink 用户字节与 DRAM sector](h800-user-data.config)。用下文的 SuperPOD 命令提交，打包时限定本次作业目录。下载后运行 `analyse.py`，每个 node0 目录另存两张表。

- `all-rank-replays.csv` 按 UUID 匹配各卡，记录每个 rank 每次回放的计算均值和带宽。耗时计全部 10 个计算 kernel。带宽只用完整落在 rank 0 第 2–10 个计算 kernel 内的采样区间，保留零流量，按总字节数除以总时间换算 GB/s。AG 比较 `tx_requests_gbps`（TX Requests User Data），不计协议字节，RS 的响应单独列出。
- `all-rank-summary.csv` 分别汇总 rank 0（`rank0_*`）、目标卡（`target_*`）和目标以外的七卡（`peers_*`），每卡和每次回放等权。每次 SM AG 按各卡自身 Plan 时间积分，检查 TX 1 GiB 和 RX 8 GiB。任一卡偏差超过 1% 时该档 `ag_volume_ok=False`，保留明细和耗时，留空该档带宽汇总。缺失某卡计数器时停止分析。

### 原始单卡计数器扫描

将表中入口的 `run_gb200_` 换为 `run_h800_`。H800 支持单机 4 卡和 8 卡，默认 8 卡。五个算子的形状、通信方向和输出校验与 GB200 相同。DP8 每卡完整缓冲区为 8192 MiB，分片为 1024 MiB。每个入口测独跑、1 CTA 占位、下表 10 个 SM 配置（默认基础暂停 0）和一组 CE AG。每个配置预热 2 次，测 5 组，每组 10 个串行计算 kernel。

| 方向 | 目标 rank 的 pause（SM cycles） | 其余 7 卡 |
|---|---|---|
| STMC AG | 0、512、1024、1536、3072 | 0 |
| LDMC RS，写回后 pause | 0、1024、2048、2560、3072 | 0 |

H800 检查 SM90 和 132 SM。带 margin 的 B9 请求 131 SM，其余 GEMM 清除外部 margin。两个方向各 1 CTA、分开测量，RMSNorm 前后向 margin 均为 1，只执行前向。每组回放完整 CUDA Graph，SM 通信使用 `PlanRecordFirst` 和启动事件建立计算依赖。独立算子没有训练层边界，`fsdp3_strong_sync` 不适用。

H800 保留集群时钟设置，记录每卡前后频率与 `clocks.csv`，比较时检查频率和功耗变化。以 PCI 顺序使用数字设备编号，核对 CUDA rank 0 的 UUID 后仅在该卡以 100 kHz 采集 [GH100 计数器](../../../gb200/nvls-collective-gemm-background/hopper-hbm-nvlink.config)。八个进程都参与 CUDA 和 NVTX 跟踪。GPU 节点只采集报告。

```bash
d=examples/scale-down/04-motivation/04-rank0-pause-influence
bash "$d/run_h800_rank0_pause_influence_on_gemm.sh" --gpu 8 --dry-run
```

### SuperPOD

先在 CPU 分区用 `bash install/install-nccl-2.32.3-persistent-multimem-ag-rs.sh --arch sm_90 --rs-pause-position after-stg --jobs 8` 构建 SDK。将 `NCCL_PREFIX` 指向该安装的 `build-sm_90` 绝对路径，保存 `sha256sum "$NCCL_PREFIX/include/nccl.h" "$NCCL_PREFIX/lib/libnccl.so.2" > sdk.sha256`。启动时检查 V5 标记，进程内检查唯一加载的库。

每次在共享盘新建独立作业目录，放入 `sdk.sha256` 和从 origin 检出的干净 `bridge/`、`mcore/` 工作树。提交前核对两者的目标提交和独立的 `mcore/megatron/core/build` 路径。将 `sources.txt` 写成两行，每行依次为工作树绝对路径、origin 上的分支名和完整 SHA，空格分隔。导出 `NCCL_PREFIX`、`SCALE_DOWN_ENV_NAME`，将 `HOPPER_ENV` 指向加载 CUDA 13.0.3、PyTorch 2.13、TE 2.21、Nsight Systems 2026.6.1 和 uv 的共享环境脚本。从该作业目录提交以下作业。

```bash
job=bridge/examples/scale-down/04-motivation/04-rank0-pause-influence/h800.sbatch
cpu=$(sbatch --parsable -A "$HPC_ACCOUNT" -p cpu -N1 -n1 -c8 -t 00:20:00 "$job" "$HOPPER_ENV" build)
sbatch -A "$HPC_ACCOUNT" -p normal -N1 -n1 -c32 --gpus-per-node=8 --mem=256G -t 00:15:00 \
    --dependency="afterok:$cpu" --kill-on-invalid-dep=yes "$job" "$HOPPER_ENV" profile-margin1 --pause-rank 2 --base-pause 0
```

[h800.sbatch](h800.sbatch) 在 CPU 上预编译 allocator、占位和 CE 就绪扩展。上例只扫描 rank 2，其余七卡的 pause 始终为 0。第二个进程和 GPU 作业启动时均要求 Ninja 复用，检查 SDK、扩展和 Ninja 构建日志的哈希。`profile-margin1` 执行四个入口，`profile` 执行五个入口。逐次复核并保存报告校验值。完成后在登录节点打包并下载，在本地执行下文的 `analyse.py`。

```bash
bash bridge/examples/scale-down/04-motivation/04-rank0-pause-influence/simplify.sh \
    --platform h800 --gpu 8 --pause-rank 2 --base-pause 0 --results-root "run-$gpu_job" -o "h800-dp8-pause-rank-2-$gpu_job.zip"
```

## GB200 运行

从 Bridge 根目录执行。先预览 DP32、每节点 4 卡的配置，预览不访问 GPU。

```bash
d=examples/scale-down/04-motivation/04-rank0-pause-influence
bash "$d/run_gb200_rank0_pause_influence_on_rmsnorm.sh" --gpu 32 --nnode 8 --dry-run
```

实际运行需在每个节点配置相同的 `MASTER_ADDR`、`MASTER_PORT`、可硬链接的共享结果目录和不同的 `NODE_RANK`（0 至 7）。在所有节点同时运行同一命令。**五个入口都只在 node0 采集 Nsight Systems 报告，GPU 节点不导出或分析 SQLite。** 旧命令中的 `--report-only` 仍可使用，省略它也只采集报告。

```bash
for variant in gemm gemm_more_wave gemm_more_wave_with_margin rmsnorm rmsnorm_hidden; do
    bash "$d/run_gb200_rank0_pause_influence_on_${variant}.sh" --gpu 32 --nnode 8 || break
done
```

DP32 默认每个方向各 13 档，单位为 SM cycles。含独跑、占位和一组 CE，每个入口共 29 组配置，每组预热 2 次、测量 5 次，每次 10 个串行计算 kernel。

```text
AG  0,512,1024,1536,2048,2560,3072,3584,4096,5120,6144,7168,7680
RS  0,256,512,768,1024,1280,1536,1792,2048,3072,3584,4096,4608
```

五个入口均默认 `--op both`，也可指定 `--op ag` 或 `--op rs`。可分别传 `--ag-pause` 和 `--rs-pause`，或用 `--pause` 为所选方向设置同一列表。列表未包含 0 时会补上全卡使用基础暂停的对照。以下为单机 4 卡短测。

```bash
bash "$d/run_gb200_rank0_pause_influence_on_gemm.sh" --gpu 4 --op ag --ag-pause 0,2048,4096 --groups 2
bash "$d/run_gb200_rank0_pause_influence_on_rmsnorm_hidden.sh" --gpu 4 --op rs --rs-pause 0,1024,2048 --groups 2
```

- 支持总卡数 4、8、16、32、64。默认 `--cta 1 --size-mib 8192 --warmup 2 --groups 5 --kernels 10 --metric 100000`。`--ag-cta` 和 `--rs-cta` 可单独覆盖。大小按每卡 AG 完整输出或 RS 完整输入计，DP32 的分片为 256 MiB。两方向使用独立缓冲区。每个 rank 按目标卡的请求值标记回放，校验本地 Plan 中编码的集合通信类型、pause 和 QoS。测量前检查每档全部 AG 分片、RS 归约输出和每次算子的输出样本。
- 每次计算用独立输入输出。所有配置捕获 CUDA Graph，两个 SM 方向均使用 `PlanRecordFirst`，计算流等通信启动事件，最后才等通信结束。相邻计算使用 external event 串行化。独立微基准没有 FSDP3 训练层边界，逐层强同步开关不适用。
- 需要同一 NVLS 域的 152 SM GB200、PyTorch 2.13、TE 2.21、Ninja、CUDA Toolkit、GPU metrics 和锁频权限。跨节点还需 IMEX。使用专用 GPU，脚本锁定 SM 1800 MHz，退出时重置本次所用设备的频率锁，已有自定义锁频不会恢复。检查各节点 `clocks.csv`。
- 固定加载 `nccl/nccl-2.32.3-persistent-multimem-ag-rs-v5-after-stg/build/lib/libnccl.so.2`，覆盖外部同名环境设置，不搜索其他安装。[V5 补丁](../../../../install/patches/nccl-2.32.3-persistent-multimem-ag-rs-v5-after-stg.patch) 将 RS 主循环的 pause 放到每 8 个 pack 的 STG 写回指令之后。启动前检查版本标记，进程内核对实际加载路径，各节点的库 SHA256 必须一致。缺库时按[构建说明](../../../../install/README-nccl-2.32.3-persistent-multimem-ag-rs.md)执行 `bash install/install-nccl-2.32.3-persistent-multimem-ag-rs.sh --arch sm_100 --rs-pause-position after-stg`。
- 使用带 `MultimemGraphBatch`、`SMPlaceholder` 的 MCore，例如 `core_v0.19.0_scale_down` 的 `b5c7b6db81927c2bff48b41617f144f43564ce91`。可用 `MEGATRON_LM_DIR`、`NSYS_BIN` 指定路径。推荐 Nsight Systems 2026.6.1。

## 只打包 node0

等全部节点退出后，在共享结果目录可见的任一节点执行一次。默认对每个有匹配结果的算子取最近修改的一个批次，打印选中的路径和 ZIP 路径。可指定一个或多个明确的运行目录或其 `node0` 子目录。不同算子保留各自目录，即使批次时间戳相同也能一起打包。仅跑部分入口时请确认所选路径，避免混入以前的批次。

```bash
bash "$d/simplify.sh" --gpu 32 --ag-cta 1 --rs-cta 1
# 只选 rank 2 扫描，其他卡为 0 的批次
bash "$d/simplify.sh" --gpu 4 --pause-rank 2 --base-pause 0
# 只选基础暂停为 1024 SM cycles 的批次
bash "$d/simplify.sh" --gpu 32 --ag-cta 1 --rs-cta 1 --base-pause 1024
# 分开运行时可明确选择两次实验
bash "$d/simplify.sh" "$ag_run" "$rs_run" -o rank0-node0.zip
```

默认结果根目录为 `results/scale-down/04-motivation/04-rank0-pause-influence/`。运行目录在时间戳前标注基础暂停的 SM 周期数，默认值也写成 `base-pause-0`。例如 `--base-pause 1024` 对应 `gb200/rank0_pause_influence_on_gemm/dp32-ag1-rs1-base-pause-1024-20261226-120000/node0/`。

目标 rank 非零时，运行目录和默认 ZIP 文件名增加 `-pause-rank-N`，旧目录按 rank 0 处理。用 `--pause-rank` 筛选目标。自动选择的批次若包含不同目标，脚本会提示指定一个 rank。

打包默认选 `gb200`，H800 传 `--platform h800`。运行和打包时均可用 `--results-root DIR` 更换根目录。打包时可用 `--base-pause` 筛选带对应标记的目录，省略时也能选择旧目录。若所有选中目录都有相同的基础暂停标记，默认 ZIP 文件名会包含该标记。指定 `-o` 时沿用指定文件名。

ZIP 保留原运行目录名，只收集每次选定运行 `node0/` 下对应的 `.nsys-rep`、`run.json`，以及存在的 `command.txt`、`clocks.csv`、`benchmark.log` 和 `rank0-summary.csv`。另附 `manifest.json`。其他节点目录、扩展、SQLite、NCCL 日志、逐核 CSV 均不打包。全局各 rank 的 pause 核验值在 node0 的 `run.json` 中。

## 下载到本地后分析

在本地 Bridge 仓库根目录执行。可直接传 ZIP，首次在旁边解压到同名目录。再次分析请传已解压的目录。若单独下载 `.nsys-rep`，请同时下载对应的 `run.json` 并放在同一目录。只有手动调用 `analyse.py` 时才会在本地临时导出 SQLite 并生成分析 CSV。

```bash
d=examples/scale-down/04-motivation/04-rank0-pause-influence
uv run --no-sync python "$d/analyse.py" /path/to/gb200-rank0-pause-simplify-YYYYMMDD-HHMMSS.zip
```

新报告的 `analyse.py` 还要读取原始 `.nsys-rep`，使用与 nsys 配套的 DumpTimeline，可用 `DUMP_TIMELINE` 指定路径。传入 SQLite 时，将同名原始报告放在旁边。对 node0 各 rank 的每次 CE 回放核对分块、每块的 `Async Memcpy` 通道和首尾两次 4 B 同步写。缺少通道证据时停止，不计同步写入的数据量。旧版无 CE 的报告仍可直接分析。

### 比较 node0 上各卡的 SM AG 耗时

用 [ag_analysis.py](ag_analysis.py) 直接分析一个 simplify ZIP。脚本临时解压、导出 SQLite，结束后只保留分析结果。已解压的目录、单个 `.nsys-rep` 或 `.sqlite` 也可以作为输入。单文件旁需要对应的 `run.json`。这个入口不依赖先运行 `analyse.py`。

```bash
d=examples/scale-down/04-motivation/04-rank0-pause-influence
uv run --no-sync python "$d/ag_analysis.py" gb200-rank0-pause-simplify-20261226-225859.zip --plot
```

文件输入默认输出到同级的 `<文件名去后缀>-ag-analysis/`，目录输入默认输出到其下的 `ag-analysis/`。用 `-o DIR` 改位置，`--nsys-bin PATH` 或 `NSYS_BIN` 指定 Nsight Systems。省略 `--plot` 只生成表格和元数据。绘图需要 Matplotlib 和中文字体，之后可以单独执行 `uv run --no-sync python "$d/plot_ag.py" DIR` 重绘。

- **实际覆盖范围**　通过运行记录中的 UUID、Nsys 设备表和 NVTX 回放核对本节点的全局 rank。DP32 每节点 4 卡的 node0 只统计 rank 0–3。批次内目标 rank 必须一致。`peers` 只汇总采集到的非目标卡。目标在其他节点时，趋势图展示 rank 0 和 node0 全体卡的统计。要求至少一张其他卡，且每张参与比较的卡都有计数器。H800 仅采集 rank 0 计数器的报告仍用 `analyse.py`。
- **输入批次**　可只传部分算子。每个算子限一次运行。常规扫描需包含请求值 0 和至少一档非零 AG 请求值。只同步模式单独分析，不与常规扫描混用。脚本核对各算子的 DP、实际采集的 rank、通信大小和 CTA、计时配置、基础暂停、AG 档位及 NCCL 库哈希。支持 AG 单方向和 AG/RS 分开扫描的报告，逐卡比较只统计 AG、独跑和占位。
- **统计方法**　每张卡使用自己的计算窗口、流量和全卡使用基础暂停的基线。保留所有计算 kernel 的均值与中位数，另按下文的 RX 活跃条件计算筛选后中位数。其他卡先各自统计，再按卡等权平均。百分比为两档统计值之比减一再乘 100，负数表示更快。每卡每次回放核对 AG Plan 的 TX 分片和 RX 完整数据量。偏差超过 1% 时保留计时并标记，留空该卡该档的汇总带宽。

| 文件 | 用途 |
|---|---|
| `ag-report.json`、`ag-sweep.csv` | 运行来源、实际 rank、pause 配置和逐档横向对比。每个算子每档一行，`rN` 表示全局 rank，`peers` 仅含采集到的其他卡 |
| `rank-summary.csv`、`replays.csv`、`kernels.csv` | 逐卡、逐回放和逐核数据。时间单位 µs，原始时间戳单位 ns。`first5_us` 和 `last5_us` 分别取每次回放开头和末尾至多五个 kernel |
| `ag-by-rank`、`ag-by-rank-mean`、`ag-trends` | 活跃期中位数热图、完整均值热图、计算变化及 AG Plan 时长曲线，均输出 PNG 和 SVG |
| `q-positions.csv`、`q-positions.png`、`q-positions.svg` | 有 Q RMSNorm 时，按回放内 kernel 序号比较其他卡的耗时和 RX，包含低流量样本 |

图表横轴使用请求值。用 `--compare-pause N` 选择热图标记和 Q RMSNorm 位置图的请求档。默认优先选取高于基础值的 4096 cycles 档，否则取最大请求值。汇总表始终保留全部档位。

## 读结果

先看 `rank0-summary.csv`，每行一个配置，仅含全局 rank 0。逐核时间、采样数及筛选原因在 `rank0-kernels.csv`。两张表都以同一次回放的 NVTX 和 CUDA Graph 相关 ID 关联 GPU 时间线。

| 字段 | 含义 |
| --- | --- |
| `variant`、`kernel`、`grid` | 脚本指定的算子、实际内核和网格。两个 B9 入口形状相同，按 `variant` 和 `gemm_margin` 区分 |
| `kernel_us`、`tflops` | 入选算子的时间中位数，排除相邻 kernel 间隙和通信尾部等待。GEMM 按 2MNK 换算吞吐，RMSNorm 的 TFLOPS 留空 |
| `logical_gbps` | 逻辑字节数除以算子耗时。GEMM 计 BF16 输入、权重和输出。RMSNorm 计 BF16 输入、权重和输出及每行一个 FP32 rsigma |
| `pause_rank`、`requested_pause`、`target_pause` | 全局目标 rank、SM 请求值和目标实际周期。非 SM 配置请求值留空 |
| `rank0_pause`、`other_pause` | 全局 rank 0 实际周期、非目标卡实际周期。目标非零时这两列相等 |
| `vs_sm_base_pct`、`vs_solo_pct` | 分别相对本方向请求值 0、同卡独跑的耗时变化百分比。负数表示更快。`vs_ag0_pct` 和 `vs_rs0_pct` 仅在基础暂停为 0 时填写对应方向 |
| `ce_granularity_bytes`、`ce_chunks`、`ce_payload_us` | CE 分块字节数、本卡数据块数、首块起点到末块终点的时间跨度，含块间空隙 |
| `tx_requests_gbps`、`rx_requests_gbps` | 本卡发出的请求数据、收到的请求数据。检验目标卡调速是否改变本卡发射速率以及其余卡送达的流量 |
| `rx_responses_gbps`、`tx_responses_gbps` | RS 时本卡收到的归约响应数据、为其他卡发出的响应数据 |
| `dram_read_gbps`、`dram_write_gbps` | 整卡 DRAM 读和写，含计算与通信，按 32 B/sector 换算 |
| `kept`、`total`、`kept_groups` | 入选数、总数、有入选 kernel 的回放组数。同组 kernel 为相关样本 |
| `all_kernel_us`、`ag_us`、`rs_us` | 未筛选的算子耗时中位数、包含同步和等待的对应 Plan 时长中位数 |

沿用 02 的逐核筛选。SM 通信 Plan 或 CE 首末块时间跨度必须完整覆盖计算 kernel，CE 还要求与实际数据拷贝相交，且至少有一个完整落在该 kernel 内的采样区间。AG 看 RX Requests，RS 看 TX Responses，所有完整区间的对应带宽都须严格大于 10 GB/s。带宽先逐核取区间中位数，再跨入选核取中位数。保留未入选记录。若某档零入选，输出明细并报错。图缺失、选核或网格变化、计算相交、计数器采样断档均停止分析。

**解释限制**　其他卡固定基础暂停只能控制参数。AG 对照 RX Requests 相近时的 TX Requests，RS 对照 TX Responses 相近时的 RX Responses，同时检查入选比例和未筛选时间。仅凭本实验无法分离 SM 指令、L2、HBM、组播反压或功耗的独立贡献，也不能把计算增益直接视作训练加速。
