# GB200 和 H800 上 rank 0 的 AG、RS pause 对 GEMM 和 RMSNorm 的影响

沿用 [02 的五个 BF16 算子](../02-comm-influence-on-kernels/README.md)。每个 rank 在自己的 GPU 上执行同一形状的算子，参加完整集合通信。**只有全局 rank 0 扫描 pause**，其他 rank 始终为 0，包括其他节点上的 local rank 0。按 `run.json` 的 rank 0 UUID 识别计算卡，CUDA 设备顺序可能与 nvidia-smi 序号不同。

五个入口共用 [suite.sh](suite.sh) 和 [benchmark.py](benchmark.py)，启动、测量、分析和结果目录独立于 02 和 03。每个入口先测算子独跑和 1 CTA 占位，再分别测 STMC AllGather 和 LDMC ReduceScatter SUM。**每次通信回放只执行一个方向**，AG 和 RS 各自有全卡零 pause 对照。不启动 CE 或延迟探针。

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

每个算子先测独跑、1 CTA placeholder，再分别测 1 CTA AG 和 1 CTA RS。每个方向 rank 0 扫描 **0、4096、8192、16384 SM cycles**，rank 1–7 全程为 0。共 40 组配置，每组预热 2 次、回放 5 次，每次 10 个串行计算 kernel。每卡完整通信缓冲区为 8192 MiB。

```bash
bash examples/scale-down/04-motivation/04-rank0-pause-influence/h800.sbatch --dry-run profile-margin1
```

`--all-rank-metrics` 在所有可见卡以 100 kHz 采集 [NVLink 用户字节与 DRAM sector](h800-user-data.config)。用下文的 SuperPOD 命令提交，打包时限定本次作业目录。下载后运行 `analyse.py`，每个 node0 目录另存两张表。

- `all-rank-replays.csv` 按 UUID 匹配各卡，记录每个 rank 每次回放的计算均值和带宽。耗时计全部 10 个计算 kernel。带宽只用完整落在 rank 0 第 2–10 个计算 kernel 内的采样区间，保留零流量，按总字节数除以总时间换算 GB/s。AG 比较 `tx_requests_gbps`（TX Requests User Data），不计协议字节，RS 的响应单独列出。
- `all-rank-summary.csv` 分别汇总 rank 0 与其他七卡，每卡和每次回放等权。每次 AG 按各卡自身 Plan 时间积分，检查 TX 1 GiB 和 RX 8 GiB。任一卡偏差超过 1% 时该档 `ag_volume_ok=False`，保留明细和耗时，留空该档带宽汇总。缺失某卡计数器时停止分析。

### 原始单卡计数器扫描

将表中入口的 `run_gb200_` 换为 `run_h800_`。H800 支持单机 4 卡和 8 卡，默认 8 卡。五个算子的形状、通信方向和输出校验与 GB200 相同。DP8 每卡完整缓冲区为 8192 MiB，分片为 1024 MiB。每个入口测独跑、1 CTA 占位和以下 10 个通信配置。每个配置预热 2 次，测 5 组，每组 10 个串行计算 kernel。

| 方向 | 全局 rank 0 的 pause（SM cycles） | rank 1–7 |
|---|---|---|
| STMC AG | 0、512、1024、1536、3072 | 0 |
| LDMC RS，写回后 pause | 0、1024、2048、2560、3072 | 0 |

H800 检查 SM90 和 132 SM。带 margin 的 B9 请求 131 SM，其余 GEMM 清除外部 margin。两个方向各 1 CTA、分开测量，RMSNorm 前后向 margin 均为 1，只执行前向。每组回放完整 CUDA Graph，通信使用 `PlanRecordFirst` 和启动事件建立计算依赖。独立算子没有训练层边界，`fsdp3_strong_sync` 不适用。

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
    --dependency="afterok:$cpu" --kill-on-invalid-dep=yes "$job" "$HOPPER_ENV" profile-margin1
```

[h800.sbatch](h800.sbatch) 在 CPU 上预编译 allocator 和占位扩展。第二个进程和 GPU 作业启动时均要求 Ninja 复用，检查 SDK、扩展和 Ninja 构建日志的哈希。`profile-margin1` 执行四个入口，`profile` 复现原始五个入口。逐次复核并保存报告校验值。完成后在登录节点打包并下载，在本地执行下文的 `analyse.py`。

```bash
bash bridge/examples/scale-down/04-motivation/04-rank0-pause-influence/simplify.sh \
    --platform h800 --gpu 8 --results-root "run-$gpu_job" -o "h800-dp8-$gpu_job.zip"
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

DP32 默认每个方向各 13 档，单位为 SM cycles。每个入口含 28 组配置，每组预热 2 次、测量 5 次，每次 10 个串行计算 kernel。

```text
AG  0,512,1024,1536,2048,2560,3072,3584,4096,5120,6144,7168,7680
RS  0,256,512,768,1024,1280,1536,1792,2048,3072,3584,4096,4608
```

五个入口均默认 `--op both`，也可指定 `--op ag` 或 `--op rs`。可分别传 `--ag-pause` 和 `--rs-pause`，或用 `--pause` 为所选方向设置同一列表。列表未包含 0 时会补上全卡零 pause 对照。以下为单机 4 卡短测。

```bash
bash "$d/run_gb200_rank0_pause_influence_on_gemm.sh" --gpu 4 --op ag --ag-pause 0,2048,4096 --groups 2
bash "$d/run_gb200_rank0_pause_influence_on_rmsnorm_hidden.sh" --gpu 4 --op rs --rs-pause 0,1024,2048 --groups 2
```

- 支持总卡数 4、8、16、32、64。默认 `--cta 1 --size-mib 8192 --warmup 2 --groups 5 --kernels 10 --metric 100000`。`--ag-cta` 和 `--rs-cta` 可单独覆盖。大小按每卡 AG 完整输出或 RS 完整输入计，DP32 的分片为 256 MiB。两方向使用独立缓冲区。每个 rank 按 rank 0 的扫描值标记回放，校验本地 Plan 中编码的集合通信类型、pause 和 QoS。测量前检查每档全部 AG 分片、RS 归约输出和每次算子的输出样本。
- 每次计算用独立输入输出。所有配置捕获 CUDA Graph，两个方向均使用 `PlanRecordFirst`，计算流等通信启动事件，最后才等通信结束。相邻计算使用 external event 串行化。独立微基准没有 FSDP3 训练层边界，逐层强同步开关不适用。
- 需要同一 NVLS 域的 152 SM GB200、PyTorch 2.13、TE 2.21、Ninja、CUDA Toolkit、GPU metrics 和锁频权限。跨节点还需 IMEX。使用专用 GPU，脚本锁定 SM 1800 MHz，退出时重置本次所用设备的频率锁，已有自定义锁频不会恢复。检查各节点 `clocks.csv`。
- 固定加载 `nccl/nccl-2.32.3-persistent-multimem-ag-rs-v5-after-stg/build/lib/libnccl.so.2`，覆盖外部同名环境设置，不搜索其他安装。[V5 补丁](../../../../install/patches/nccl-2.32.3-persistent-multimem-ag-rs-v5-after-stg.patch) 将 RS 主循环的 pause 放到每 8 个 pack 的 STG 写回指令之后。启动前检查版本标记，进程内核对实际加载路径，各节点的库 SHA256 必须一致。缺库时按[构建说明](../../../../install/README-nccl-2.32.3-persistent-multimem-ag-rs.md)执行 `bash install/install-nccl-2.32.3-persistent-multimem-ag-rs.sh --arch sm_100 --rs-pause-position after-stg`。
- 使用带 `MultimemGraphBatch`、`SMPlaceholder` 的 MCore，例如 `core_v0.19.0_scale_down` 的 `b5c7b6db81927c2bff48b41617f144f43564ce91`。可用 `MEGATRON_LM_DIR`、`NSYS_BIN` 指定路径。推荐 Nsight Systems 2026.6.1。

## 只打包 node0

等全部节点退出后，在共享结果目录可见的任一节点执行一次。默认对每个有匹配结果的算子取最近修改的一个批次，打印选中的路径和 ZIP 路径。可指定一个或多个明确的运行目录或其 `node0` 子目录。不同算子保留各自目录，即使批次时间戳相同也能一起打包。仅跑部分入口时请确认所选路径，避免混入以前的批次。

```bash
bash "$d/simplify.sh" --gpu 32 --ag-cta 1 --rs-cta 1
# 分开运行时可明确选择两次实验
bash "$d/simplify.sh" "$ag_run" "$rs_run" -o rank0-node0.zip
```

默认结果根目录为 `results/scale-down/04-motivation/04-rank0-pause-influence/`，下分 `<platform>/rank0_pause_influence_on_<variant>/dpN-agA-rsR-时间/node0/`。打包默认选 `gb200`，H800 传 `--platform h800`。运行和打包时均可用 `--results-root DIR` 更换根目录。ZIP 只保留每次选定运行 `node0/` 下对应的 `.nsys-rep`、`run.json`，以及存在的 `command.txt`、`clocks.csv`、`benchmark.log` 和 `rank0-summary.csv`。另附 `manifest.json`。其他节点目录、扩展、SQLite、NCCL 日志、逐核 CSV 均不打包。全局各 rank 的 pause 核验值在 node0 的 `run.json` 中。

## 下载到本地后分析

在本地 Bridge 仓库根目录执行。可直接传 ZIP，首次在旁边解压到同名目录。再次分析请传已解压的目录。若单独下载 `.nsys-rep`，请同时下载对应的 `run.json` 并放在同一目录。只有手动调用 `analyse.py` 时才会在本地临时导出 SQLite 并生成分析 CSV。

```bash
d=examples/scale-down/04-motivation/04-rank0-pause-influence
uv run --no-sync python "$d/analyse.py" /path/to/gb200-rank0-pause-simplify-YYYYMMDD-HHMMSS.zip
```

## 读结果

先看 `rank0-summary.csv`，每行一个配置，仅含全局 rank 0。逐核时间、采样数及筛选原因在 `rank0-kernels.csv`。两张表都以同一次回放的 NVTX 和 CUDA Graph 相关 ID 关联 GPU 时间线。

| 字段 | 含义 |
| --- | --- |
| `variant`、`kernel`、`grid` | 脚本指定的算子、实际内核和网格。两个 B9 入口形状相同，按 `variant` 和 `gemm_margin` 区分 |
| `kernel_us`、`tflops` | 入选算子的时间中位数，排除相邻 kernel 间隙和通信尾部等待。GEMM 按 2MNK 换算吞吐，RMSNorm 的 TFLOPS 留空 |
| `logical_gbps` | 逻辑字节数除以算子耗时。GEMM 计 BF16 输入、权重和输出。RMSNorm 计 BF16 输入、权重和输出及每行一个 FP32 rsigma |
| `vs_ag0_pct`、`vs_rs0_pct`、`vs_solo_pct` | 分别相对本方向全零 pause、同卡独跑的耗时变化百分比，负数表示更快。跨方向项留空 |
| `tx_requests_gbps`、`rx_requests_gbps` | 本卡发出的请求数据、收到的请求数据。检验 rank 0 调速是否改变本卡发射速率以及其余卡送达的流量 |
| `rx_responses_gbps`、`tx_responses_gbps` | RS 时本卡收到的归约响应数据、为其他卡发出的响应数据 |
| `dram_read_gbps`、`dram_write_gbps` | 整卡 DRAM 读和写，含计算与通信，按 32 B/sector 换算 |
| `kept`、`total`、`kept_groups` | 入选数、总数、有入选 kernel 的回放组数。同组 kernel 为相关样本 |
| `all_kernel_us`、`ag_us`、`rs_us` | 未筛选的算子耗时中位数、包含同步和等待的对应 Plan 时长中位数 |

沿用 02 的逐核筛选。通信 Plan 必须完整覆盖计算 kernel，且至少有一个完整落在该 kernel 内的采样区间。AG 看 RX Requests，RS 看 TX Responses，所有完整区间的对应带宽都须严格大于 10 GB/s。带宽先逐核取区间中位数，再跨入选核取中位数。保留未入选记录。若某档零入选，输出明细并报错。图缺失、选核或网格变化、计算相交、计数器采样断档均停止分析。

**解释限制**　其他卡固定零 pause 只能控制参数。AG 对照 RX Requests 相近时的 TX Requests，RS 对照 TX Responses 相近时的 RX Responses，同时检查入选比例和未筛选时间。仅凭本实验无法分离 SM 指令、L2、HBM、组播反压或功耗的独立贡献，也不能把计算增益直接视作训练加速。
