# Qwen3.5 27B 通信干扰实验

沿用 02 的 8 层、全注意力、BF16、序列 4096、MBS 1、GBS 4×DP 和第 7–8 步 Nsys 窗口。需要 Megatron-LM core_v0.19.0_scale_down 的 e41927b00 或兼容版本。设置 MEGATRON_LM_DIR 指向该 checkout。00 组仍由 persistent NCCL 负责 AG/RS，已有支持图启动等待的 v4-wait 库可以直接复用。占位操作由 MCore 的独立 PyTorch CUDA Extension 执行。首次开启占位时，在捕获前通过 `torch.utils.cpp_extension.load` 编译，需要 CUDA Toolkit、Ninja、C++ 编译器和可写的扩展缓存。无占位的 case 不加载扩展。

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
bash run_gb200_03_fsdp_rs_slow_down_benefit.sh --gpu 32 --nnode 8 --pause 0,2048,3584
bash run_h800_00_fsdp_no_overlap_baseline.sh --gpu 4 --placeholder-sms 1
```

所有组开启 full_iteration、逐层强同步和 comm-first。强同步包含小型 all-reduce。下表 C 为每方向 CTA 数，margin 按计算期间并发的通信或占位 CTA 设置。

| 组 | 对照 | 前向 / 反向 margin |
|---|---|---|
| 00 | ZeRO-3 通信及累加先完成，第二次加入空转 CTA，等待所有 CTA 就绪后计算 | 0/0，默认 1/1 |
| 01 | 串行、双向并发、并发加 AG pause | C/C，C/2C，C/2C |
| 02、03 | ZeRO-2 反向 RS，优化器更新后仍需同步复制权重 | 0/C |
| 04、05 | AG-only 只累加本地梯度分片，禁止用于收敛或精度评估 | C/C |
| 06 | 混合批次用单 CTA，AG/RS 分别 8/8、6/10、4/12（共 16 warp，512 线程），各跑无 pause 和 AG pause | 1/1 |

GB200 4/8/16/32/64 卡在 02、04 依次扫描 6/4/2/1、4/2/1、2/1、1、1。H800 4/8 卡扫描 4/2/1、2/1。01 默认每组首值。6+6 需要设备允许 12 CTA 非便携 cluster，启动时检查上限和驻留能力，失败时不降级。00 默认 1 CTA。03、05、06 固定 1 CTA。05 在 16/32/64 卡以 3072/7168/16384 SM cycles 为中心，03 取一半。各组均包含 0 对照。自定义 --pause 替换整组。01、06 可指定单个正值。默认值供探索，未做硬件校准。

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
