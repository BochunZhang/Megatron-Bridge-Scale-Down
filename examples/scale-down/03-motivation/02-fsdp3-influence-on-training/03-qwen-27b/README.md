# Qwen3.5 27B 通信干扰实验

[09 · AG/RS mbarrier 对照](mbarrier.md) 使用独立 NCCL 构建，固定 strong sync 和零 pause，比较串行、分 CTA 并发、同 CTA 8+8、6+6、4+4 warp 各自独立推进和读后同步。

沿用 02 的 8 层、全注意力、BF16、序列 4096、MBS 1、GBS 4×DP 和第 7–8 步 Nsys 窗口。需要 Megatron-LM core_v0.19.0_scale_down 的 e41927b00 或兼容版本。默认使用训练环境安装的 Megatron-LM，可显式设置 `MEGATRON_LM_DIR` 指定源码目录。00 组的层间 AG/RS 由 persistent NCCL 负责，已有支持图启动等待的 v4-wait 库可以直接复用。占位操作由 MCore 的独立 PyTorch CUDA Extension 执行。首次开启占位时，在捕获前通过 `torch.utils.cpp_extension.load` 编译，需要 CUDA Toolkit、Ninja、C++ 编译器和可写的扩展缓存。无占位的 case 不加载扩展。

每个占位 CTA 使用 512 个线程和 128 KiB 动态共享内存。计算流先清零计数和退出标志，独立流发射占位 kernel。所有 CTA 到达后计算流才能继续。前向和反向各自在层计算结束时写退出标志并等待占位 kernel 退出。每个 SM 最多驻留一个占位 CTA，其他资源需求较小的 kernel 仍可能与它共享 SM。验证时在 Nsys 中检查 `fsdpPlaceholder` 的时序和驻留，确认没有跨层残留。

00 组双 SM 占位（`--placeholder-sms 2` 或 H800 的 `--gemm-margin 2`）自动导出 `NCCL_CGA_CLUSTER_SIZE=2`。需配合读取此变量的 MCore `sm_placeholder.cu`，旧版独立占位扩展不会自动继承 NCCL 的启动属性。检查 Nsys 中 `fsdpPlaceholder` 的 grid 和 cluster 均为 `(2,1,1)`，与历史两个独立 CTA 的结果分开统计。

01 组的 6+6 CTA 另需带 `ncclMultimemMaxSplitCtas` 标记的 NCCL。早期补丁即使支持 6+6 CTA 也可能没有标记。仅在需要更新通信库时，在仓库根目录选择新的空目录编译，保留已有安装。

```bash
bash install/install-nccl-2.32.3-persistent-multimem-ag-rs.sh --arch sm_100 --dest "$PWD/nccl/qwen03-split6"
export FSDP3_PERSISTENT_NCCL_LIB="$PWD/nccl/qwen03-split6/build/lib/libnccl.so.2"
```

H800 使用 `--arch sm_90` 和 `build-sm_90/lib/libnccl.so.2`。显式指定的 `FSDP3_PERSISTENT_NCCL_LIB` 优先，其次是 `-qwen03` 目录，最后是原安装目录。00、01 的 6 CTA 组以及 06 在启动训练前用 nm 检查符号。06 可直接复用支持 16 warp 拆分和图启动等待的旧版 `v4-wait`，无需 placeholder 符号。要求所有 rank 在同一 NVLS 域中。

在本目录执行下列命令。多节点在各节点指定 NODE_RANK、同一 MASTER_ADDR 和共享结果根目录。--gpu/--gpus 为总卡数，--nnode/--nnodes 为节点数。--dry-run 仍检查可见 GPU。

```bash
bash run_gb200_01_fsdp_ag_rs_overlap_benefit.sh --gpu 16 --nnode 4 --dry-run
bash run_gb200_03_fsdp_rs_slow_down_benefit.sh --gpu 32 --nnode 8
bash run_h800_00_fsdp_no_overlap_baseline.sh --gpu 4 --placeholder-sms 1
```

### 入口 AG 和反向末尾 RS

配套使用 `core_v0.19.0_scale_down` 中支持 `MCORE_FSDP_PERSISTENT_CTAS` 和 `launch_standard` 的版本。每个微批次按本地 FSDP unit 的顺序选择前向入口和反向入口。以 8 层为例，L1 前向和 L8 反向的参数使用标准 `ncclAllGather`。同一 hook 的下一层预取单独记录完成事件，继续使用原有策略。L1 的梯度和随后排空的非层梯度使用标准 `ncclReduceScatter`，完成后累加。与 L1 计算重叠的上一层 RS 保留原有策略。AG-only 组保持本地梯度累加，ZeRO-2 不增加参数 AG。

`--persistent` 启动时把外层 `NCCL_SYM_CTAS` 转为 worker 的 `MCORE_FSDP_PERSISTENT_CTAS`，让 NCCL 自行选择独立调用的算法和 CTA 数。标准调用不生成 persistent 队列、图描述符或搜索目标。直接启动 MCore 时请使用新变量并取消全局 NCCL 选核和 CTA 限制。

在 Nsys 中按首层权重的就绪事件区分入口 AG 和同一 hook 的预取。用最后一个反向层的计算结束时间区分上一层 RS 和末尾 RS。比较各档时固定 CTA、margin 和同步配置，分别检查入口等待、内层通信暴露、末尾完成和梯度一致性。历史的首层 Plan 可能合并了两个层的 AG，不能直接与新的单次标准 AG 比较。

所有组开启 full_iteration、逐层强同步和 comm-first。强同步包含小型 all-reduce。下表 C 为每方向 CTA 数，margin 按计算期间并发的通信或占位 CTA 设置。

| 组 | 对照 | 前向 / 反向 margin |
|---|---|---|
| 00 | ZeRO-3 通信及累加先完成，第二次加入空转 CTA，等待所有 CTA 就绪后计算 | 0/0，默认 1/1 |
| 01 | 串行、双向并发、并发加 AG pause | C/C，C/2C，C/2C |
| 02、03 | ZeRO-2 反向 RS，优化器更新后仍需同步复制权重 | 0/C |
| 04、05 | AG-only 只累加本地梯度分片，禁止用于收敛或精度评估 | C/C |
| 06 | 混合批次用单 CTA，AG/RS 分别 8/8、6/10、4/12（共 16 warp，512 线程），各跑无 pause 和 AG pause | 1/1 |

GB200 4/8/16/32/64 卡在 02、04 依次扫描 6/4/2/1、4/2/1、2/1、1、1。H800 4/8 卡扫描 4/2/1、2/1。01 默认每组首值。6+6 需要设备允许 12 CTA 非便携 cluster，启动时检查上限和驻留能力，失败时不降级。00 默认 1 CTA。03、05、06 固定 1 CTA。

本目录的 03 组在 GB200 32 卡上默认依次扫描 RS pause `0,5120,6144,8192,10240,12288`（SM cycles），AG pause 固定为 0。其他规模的 03 组仍取同规模 05 组默认周期的一半。05 在 16/32/64 卡以 3072/7168/16384 SM cycles 为中心。默认扫描包含 0 对照，显式 `--pause` 替换整组。01、06 可指定单个正值。默认值供探索，未做硬件校准。

默认根目录为 `results/scale-down/03-motivation/02-fsdp3-influence-on-training/03-qwen-27b`。`--results-root DIR` 只替换根目录，下面仍按 `gb200` 或 `h800` 和实验名分组。以 GB200 的 00 组为例，原始结果和 node0 精简副本使用相同的运行名和 case 名。

```text
gb200/00_fsdp_no_overlap_baseline/dp4-cta1-00-YYMMDD-HHMMSS/<case>/
gb200/00_fsdp_no_overlap_baseline_simplify/dp4-cta1-00-YYMMDD-HHMMSS/<case>/
```

验收检查第 10 步无跳步、无 NaN，并在 Nsys 核对逐层等待、方向、CTA 数、占位就绪和生命周期。先验证这些条件再比较相同规模的反向耗时。

### H800 双 CTA 放置对照

使用 MCore 3b02cefe3 或兼容版本，运行 `bash run_h800_00_fsdp_no_overlap_baseline.sh --gpu 4 --gemm-margin 2 --compare-clusters`（Slurm `profile-qwen 4 cluster:2`）。固定 GEMM 和正反向 RMSNorm margin 为 2、NCCL_CGA_CLUSTER_SIZE=2、no-overlap、full_iteration、comm-first、strong sync。依次无占位、两个 CTA 组成一个 cluster、两个独立 CTA。最后一组仅用 FSDP3_PLACEHOLDER_CLUSTER_SIZE=1 覆盖占位扩展。验收时核对 Nsys 的占位 grid、cluster、GEMM 配置和重叠区间。

### H800 默认 GEMM margin

TE 的 `NVTE_EXT_MARGIN_SM` 对整个训练进程生效，每个 case 取上表前反向并发 SM 数的最大值。00 无占位为 0，指定 `--placeholder-sms N` 时占位组为 N。01 串行为 C，并发及并发加 pause 为 2C。02–05 为 C，06 为 1。因而 01 并发和 02、03 的前向 GEMM 也按反向峰值预留。RMSNorm 仍分前反向设置。可在 node0/command.txt 核对三个环境变量。SM target 是给 TE GEMM 的调度目标，实际 grid 需通过 Nsys 核实。

00 的 `--gemm-margin 1|2` 只跑对应占位组，配合 `--compare-clusters` 时三组固定为 2。显式 Triton 对照不使用 TE GEMM margin。

### GB200 07 / 08 · 完整 FSDP-3

两组都启用参数、梯度、优化器分片，BF16 梯度通信，persistent multimem，反向 AG/RS 分 CTA 并发，full_iteration、comm-first、逐层 strong sync。沿用 8 层配置。前向只有 AG，反向混合批次 AG 和 RS 各用 B 个 CTA。RMSNorm 的前向和反向 margin 分别为 F 和 2B。CTA 数是启动配置，实际驻留以时间线为准。

使用包含本次前向配置改动的 MCore `core_v0.19.0_scale_down`，预检和训练使用同一 Python 环境。原版 e41927b00 不够。启动前检查 `fsdp3_communication.py` 中的 `MCORE_FSDP_FWD_CTAS` 和 `MCORE_FSDP_FWD_AG_PAUSE_CYCLES`。前者控制纯前向 AG 宽度，后者允许它单独限速。原有 overlap 路径只对混合批次的 AG 应用 pause。反向仍使用 `NCCL_SYM_CTAS` 和 NCCL 两个方向的 pause。末层计算期间的上一层独立 RS 沿用 B 和 RS pause，入口 AG 和末尾梯度 RS 使用上文的标准调用。6+6 仍需支持 split 6 的 NCCL。

| DP | 07 零 pause 顺序 F / (AG+RS) | 08 默认 F / (AG+RS) | RMSNorm F/B（08） | 08 前向 AG、反向 AG、反向 RS（SM cycles） |
|---:|---|---|---|---|
| 4 | 6/(6+6) → 4/(4+4) → 4/(2+2) | 4/(2+2) | 4/4 | 1024,1024,512 |
| 8 | 4/(4+4) → 2/(2+2) → 2/(1+1) | 2/(1+1) | 2/2 | 1024,1536,1024 |
| 16 | 2/(2+2) → 1/(1+1) | 1/(1+1) | 1/2 | 2560,3072,1536 |
| 32 | 1/(1+1) | 1/(1+1) | 1/2 | 6144,7168,3584 |
| 64 | 1/(1+1) | 1/(1+1) | 1/2 | 8192,8192,4096 |

依据为 2026-12-23 本地 `gb200/analysis/cases.csv`，每方向 node0 四卡共 96 个内层窗口。01 并发零 pause 在各 DP 的首档均观测到前反向 0/96 暴露。04 中 DP4 前向 2 CTA 暴露 71/96，4 CTA 为 0/96。DP8 前向 1 CTA 暴露 75/96，2 CTA 为 0/96。02 中 DP4 反向 RS 1 CTA 暴露 96/96，2 CTA 为 0/96。DP8 反向 AG、RS 独立各 1 CTA 均为 0/96。DP16 及以上单方向 1 CTA 均为 0/96。32、64 卡已达每方向 1 CTA 下限，07 仅复测。

08 固定宽度，依次跑全零、仅前向 AG、再加反向 AG、最后加 RS。05 中 DP16/32/64 在 2560/6144/8192 时前向均为 0/96，中位余量约 626/707/897 µs。03 中同规模的表列 RS 值均为 0/96。4、8 卡的 03、05 固定 1 CTA，与完整组合宽度或负载不同，表中周期为试探值。所有组合都需实测，独立测量不能证明并发时零暴露。

```bash
bash run_gb200_07_fsdp_ag_rs_reduce_sm.sh --gpu 8 --nnode 2 --nsys all
bash run_gb200_08_fsdp_ag_rs_slow_down.sh --gpu 8 --nnode 2 --nsys all
# 若 07 的 1+1 暴露，改用通过验收的 2+2，单独试反向 AG
bash run_gb200_08_fsdp_ag_rs_slow_down.sh --gpu 8 --nnode 2 --cta 2 --pauses 0,1024,0 --nsys all
```

两组的 `--cta B` 指定反向每方向宽度，F 取表中最低前向宽度与 B 的较大值。08 的 `--pauses` 按表列顺序覆盖三个周期，重复组合自动合并。结果目录中 `cta` 表示 B，case 名记录 F、B 和三个周期。多节点环境与上文相同。

先验收 07，再用通过的最小宽度运行 08。核对 command.txt、config.yaml、图启动等待和 Nsys grid，检查第 10 步 skipped/nan 为 0/0。按每个 rank、microbatch、执行序第 2–7 层检查通信结束不晚于计算结束，前反向 exposed_count 均须为 0。反向使用混合 kernel 的结束时间覆盖两个方向，另查梯度累加和消费者等待。首尾层、层外通信、强同步单列。只采 node0 时仅能报告该节点。若零 pause 已暴露，增加宽度。若限速后才暴露，回退对应周期。仅在通过的组合间比较同 DP 层耗时和非采集步耗时。

### H800 07 · 完整 FSDP-3 零 pause 扫描

沿用上方 07 的 8 层、full_iteration、comm-first、strong sync、MCore 前向控制和验收方式。下表 F 是前向 AG，B 是反向 AG 和 RS 各自的 CTA 数。RMSNorm 前反向分别预留 F、2B，TE GEMM 预留两者最大值。

| DP | F / (AG+RS) | GEMM margin |
|---|---|---|
| 4 | 4/(4+4) → 2/(2+2) → 2/(1+1) | 8 → 4 → 2 |
| 8 | 2/(2+2) → 1/(1+1) | 4 → 2 |

前向下限参考已有 H800 04 单向扫描。4 卡单 CTA 前向通信平均耗时超过计算，8 卡单 CTA 则低于计算。完整并发下的暴露仍需实测。可用 `--cta` 选取表中一个 B 值。

默认 `model.kv_channels=256`。与历史 128 维 00–06 对齐时运行 `bash run_h800_07_fsdp_ag_rs_reduce_sm.sh --gpu 4 --kv-channels 128`，8 卡替换为 `--gpu 8`。Slurm 的 profile-qwen 对应 `suite-kv128:07`，默认维度用 `suite:07`。比较时同时记录 Bridge 和 MCore 版本。
