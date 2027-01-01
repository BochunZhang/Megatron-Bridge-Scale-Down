# GB200 · SM 和 CE 通信对 GEMM 和 RMSNorm 的影响

固定 SM 频率 1800 MHz。五个入口默认依次跑独跑、单 CTA 占位、SM AllGather 和 ReduceScatter 的 pause 扫描、**CE multicast AllGather 的分块粒度扫描**（`mode=ce_ag`）。每组在同一张 CUDA Graph 内串行运行 10 次相同形状的计算，前一个计算 kernel 结束后再启动下一个。AG 或 RS 组只发一次集合通信。默认每个配置预热 2 组、采集 2 组。采集节点保存含 GPU metrics 的 `.nsys-rep`，不自动导出 SQLite 或运行 CSV 分析。

## Qwen3.5-27B 算子与对照

从 [03 的 Qwen3.5 27B 实验](../../03-motivation/02-fsdp3-influence-on-training/03-qwen-27b/README.md) 中选取。BF16、8 层全注意力、序列 4096、MBS 1、TP 1。下表是 **旧训练 trace 的中位数**，未锁频。各取 node0 的 4 张卡、4 个 microbatch、每方向执行序第 2–7 层，共 96 个相关观测，不能视为 96 次独立运行。

| 入口后缀 | 位置与形状 | 旧训练证据 | 目的 |
|---|---|---|---|
| `gemm` | B1，FC2 dX，M/N/K = 4096/17408/5120 | DP8 无占位 408.63 µs，单 CTA 占位 408.36 µs，−0.07% | 对少一个 SM 较不敏感的对照 |
| `gemm_more_wave` | B9，O dX，4096/6144/5120 | DP8 同一对照从 157.04 到 168.26 µs，+7.14% | 接近 wave 容量边界 |
| `gemm_more_wave_with_margin` | 同一 B9，固定 `NVTE_EXT_MARGIN_SM=1` | 待实测 | 比较选核、grid、独跑代价与占位增量 |
| `rmsnorm` | F4，Q RMSNorm 前向，98304 × 256 | DP64 单 CTA 占位 23.44 µs，AG pause 0 为 133.28 µs，8192 为 27.36 µs | 对 AG 带宽敏感，三组均为 1208 CTA |
| `rmsnorm_hidden` | 主干 RMSNorm 前向，4096 × 5120 | 待实测 | 每个 token 沿完整隐状态归一化，与逐头 Q RMSNorm 对照 |

核对依据为 `results/scale-down/03-motivation/02-fsdp3-influence-on-training/03-qwen-27b/` 下的 `placeholder-kernels.csv`、`placeholder-waves.csv`、`gb200/analysis/compute-kernels.csv` 和以下原始报告。B1/B9 用 00 组 `dp8-cta1-00-261223-150350` 两个 case，F4 用 00 组 `dp64-cta1-00-261223-150302` 占位和 05 组 `dp64-cta1-05-261223-125504` 的 AG 0、8192。配置中的 `num_attention_heads=24`、`kv_channels=256` 给出 O dX 输出宽度 6144 和 Q 的 4096×24 行。这里修正了旧分析文字中的 3072。位置由执行顺序、配置和几何推断。

- 两个 GEMM 复用 TE `general_gemm(W, dY, layout="NN", grad=True)`。原 GB200 组不设置外部 margin。margin 组在所有场景下都向 TE 请求 151 SM。TE 2.21.0 的 `pytorch/csrc/extensions/gemm.cpp` 和 `common/gemm/cublaslt_gemm.cu` 将该请求传给 cuBLASLt 的 `CUBLASLT_MATMUL_DESC_SM_COUNT_TARGET`。选核可能保持不变，这个参数不强制限制实际驻留。
- B1 的 `128x256_64x6_2x1_2cta_v_bz_NNT` 和 B9 的 `128x192_64x7_2x1_2cta_v_bz_NNT` 分别为 2176 和 1056 CTA。按双 CTA cluster、76→75 并发槽位的等长模型，1088 个 cluster 仍需 15 波，528 个由 7 波变 8 波，末波溢出 3 个。Nsys 未测量每个 cluster 的执行波次，动态调度也可能吸收尾部。
- 主干形状沿用 [03-memory-latency-detect](../03-memory-latency-detect/README.md) 的设置，取 [Qwen3.5-27B 配置](../../../../src/megatron/bridge/recipes/qwen/gb200/qwen35.py#L493) 的 `hidden_size=5120`。主干每个 token 一行，单份 BF16 输入为 40 MiB。Q 每个 token 有 24 行，单份输入为 48 MiB。比较时应同时考虑行数、行宽和总访存量的差异。
- 两种 RMSNorm 共用 TE BF16 `rmsnorm_fwd`，epsilon 为 1e-6，zero-centered gamma，每次计算使用独立输入和输出。这里只测前向，未执行反向。本实验没有延迟探针，所有场景的前向 margin 固定为 `max(AG CTA, RS CTA)`，默认 1，不额外预留探针的 2 个 SM。比较时保持通信配置相同，分别计算相对各自独跑基线的耗时增幅。

## 启动

沿用 [03 的环境](../../03-motivation/02-fsdp3-influence-on-training/03-qwen-27b/README.md)，需要 152 SM GB200、PyTorch 2.13、TE 2.21、CUDA Toolkit、Ninja、锁频及 GPU metrics 权限。所有 rank 必须在同一个支持 NVLS 的域中，跨节点需要 IMEX。使用专用 GPU，退出时通过 `--reset-gpu-clocks` 解除本次参与卡的锁频，已有自定义锁频不会恢复。

1. 使用包含 `SMPlaceholder`、`MultimemGraphBatch` 和 `bind_multimem_plan(..., launch_first=True)` 的 Megatron-LM，例如 `core_v0.19.0_scale_down` 的 `b5c7b6db81927c2bff48b41617f144f43564ce91`。未设置 `MEGATRON_LM_DIR` 时，脚本从 Bridge 仓库根目录依次检查 `../megatron-lm`、`3rdparty/Megatron-LM`、`../Megatron-LM-Scale-Down`，选择第一个包含所需文件和接口的目录。若明确设置了该变量，只检查指定目录。所有节点应使用相同版本。
2. 标准库模式见下方「标准 NCCL 2.32.3」。默认的 persistent 模式按 [NCCL 2.32.3 构建说明](../../../../install/README-nccl-2.32.3-persistent-multimem-ag-rs.md#rs-写回前后对照) 安装。默认 `--rs-pause-position after-stg` 使用 V5，在 Bridge 根目录执行 `bash install/install-nccl-2.32.3-persistent-multimem-ag-rs.sh --arch sm_100 --rs-pause-position after-stg`。用 `--rs-pause-position before-stg` 切回 V4。两版均支持 PlanRecordFirst 和直接 CE AG。优先使用 `FSDP3_PERSISTENT_NCCL_LIB`，其次在选定版本中依次找 `-qwen03` 和默认安装路径。版本不符会在锁频前停止。Nsight Systems 优先使用 `NSYS_BIN`，其次是仓库的 `NsightSystems-2026.6.1/bin/nsys` 和 PATH。
3. 在本目录运行。每节点可见卡数应为总卡数除以节点数。多节点在每个节点设置相同的 `MASTER_ADDR`、`MASTER_PORT`、结果根目录和不同的 `NODE_RANK`，各自执行同一命令。默认仅 node0 采集 Nsys，`--nsys all` 逐节点采集。

多节点运行需要所有节点能读写同一个支持硬链接的共享结果目录。时间戳同步服务与 `torchrun` 沿用同一个 `MASTER_PORT`。node0 退出时间戳同步后，在本轮目录的 `.sync/before` 核对所有节点的准备状态和实验参数。全部通过才启动 `torchrun`。退出时各节点先解除锁频，再在 `.sync/after` 汇总结果，任一节点失败则全组返回失败。

GB200 锁频后、启动 torchrun 前，每个节点按 CUDA 可见 UUID 读取实际 SM 频率。最多查询 5 次，间隔 200 ms，每次查询限时 5 秒。只有同一次查询中所有参与卡均为 1800 MHz 才能通过。读数缺失、重复、无效或查询失败会立即停止。任一节点失败，整组退出并释放锁频。检查异常节点的 `benchmark.log`，搜索 `stage=clock-check` 和 `Clock diagnostics`，查看驱动报告的频率限制原因、功耗上限和温度。预热结束和正式采样结束时仍严格检查 1800 MHz，所有 rank 通过 Gloo 交换检查结果后共同决定是否继续。

要在同一 DLC 任务中依次跑五个 persistent 和五个 stock 用例，在每个节点的 Bridge 根目录执行下方命令。不要预设 `RUN_TIME`，让每组单独同步时间戳。任一组失败即停止。独立逐行执行十条命令时，外层 Shell 仍需自行处理失败退出。

```bash
bash examples/scale-down/04-motivation/02-comm-influence-on-kernels/run_gb200_sweep.sh \
    --gpu 32 --nnode 8 --ag-cta 1 --rs-cta 1
```

每次屏障等待默认最多 1800 秒，可用 `FSDP3_SYNC_TIMEOUT_SECONDS` 调整。这个值只限制节点间等待。即使指定了 `RUN_TIME`，多节点仍会同步。重试需使用新的时间戳或结果目录。单节点和 `--dry-run` 跳过屏障。

```bash
bash run_gb200_comm_influence_on_gemm.sh --gpu 4 --dry-run
bash run_gb200_comm_influence_on_gemm.sh --gpu 4
bash run_gb200_comm_influence_on_gemm_more_wave.sh --gpu 4
bash run_gb200_comm_influence_on_gemm_more_wave_with_margin.sh --gpu 4
bash run_gb200_comm_influence_on_rmsnorm.sh --gpu 4
bash run_gb200_comm_influence_on_rmsnorm_hidden.sh --gpu 4

# 保留独跑、占位、无 pause 的 SM AG 和 SM RS，扫描 CE 整片及三种分块粒度
bash run_gb200_comm_influence_on_gemm.sh --gpu 4 --pause 0 \
    --ce-granularity 0,1MiB,256KiB,64KiB

# 8 节点，每节点 4 卡。逐节点执行，保留 DP32 默认的短、长 pause 扫描
bash run_gb200_comm_influence_on_rmsnorm.sh --gpu 32 --nnode 8 --nsys all \
    --ag-cta 2 --rs-cta 4
```

- `--ag-cta N` 和 `--rs-cta N` 分别指定每张卡的通信 CTA 数，默认均为 1。也可用 `--cta N` 同时设置，单方向参数优先。当前 NCCL 单方向 Plan 支持 1、2、4、6、8。每个方向的所有 pause 共用该方向的 CTA 数。占位对照始终保留 1 SM，GEMM margin 组仍为 1 SM。
- `--gpu` 支持总卡数 4、8、16、32、64。默认 pause 见 [suite.sh](suite.sh)，每方向包含 0，单位为 SM cycles。`--pause 0,1024,2048` 同时替换两个方向，或按方向分别替换。自定义列表需显式写入 0。
- DP32 的 SM AG 从 0 到 4096 cycles 每 512 取一点，之后测 `5120,6144,7168,7680`。SM RS 从 0 到 2048 cycles 每 256 取一点，之后测 `3072,3584,4096,4608`。两个方向各 13 个配置，CE 分块扫描独立执行。
- `--size-mib 8192` 是每个 rank 的 AG 完整输出、RS 完整输入大小，分片为其 1/DP。AG 与 RS 分配独立缓冲。默认 `--kernels 10 --warmup 2 --groups 2 --metric 100000`，采样频率单位为 Hz。
- **缩小 trace** 可用 `--groups 1`，每个配置只采集一次，无法比较组间波动。与旧批次对照时可用 `--groups 5` 恢复原采集次数。预热在采集窗口外。DP32 默认 34 个配置，每个 rank 的采集回放从 170 次减至 68 次，每组的计算、通信和 GPU 采样频率不变。`--dry-run` 只预览计划和命令，不访问 GPU。
- 每个 rank 使用 `register_mem_pool(..., symm=True)`，默认模式为 AG 和 RS 分别捕获 STMC 和 LDMC SUM 的 HBM Plan。每张图在捕获时指定 CTA 数和 pause。计算流等待整个通信 cluster 就绪，末尾等待通信完成。占位沿用 512 线程、128 KiB 动态共享内存的 `fsdpPlaceholder`，就绪后才开始计算，最后一个计算结束后释放。对轻量 kernel 仍可能同 SM 共驻。
- 每对相邻计算之间在计算流上记录并等待一个独立的 `torch.cuda.Event(external=True)`，捕获为显式的 record 和 wait 节点。默认 10 个计算 kernel 有 9 个这样的间隔。`--kernels 1` 时没有额外事件。后台通信流不等待这些事件，仍可与整组计算重叠。
- 这是独立算子实验。每组前在图外执行单元素 GPU AllReduce，计算计时排除组前同步、预热和通信尾部。没有训练层的 FSDP3 hooks 或层间强同步。预热后逐配置检查 BF16 通信结果和计算输出抽样。通信注册失败或 Plan 不可用时停止。

### 标准 NCCL 2.32.3

五个入口加 `--stock-nccl` 即可切换。沿用同一份 MCore、对称注册缓冲区、锁频、计算图和 GPU metrics。每个入口只跑独跑、占位、标准 SM AG、标准 SM RS 四个配置。默认每个配置采集 2 组，GPU 端不导出 SQLite。

在 Bridge 根目录用 `bash install/install-nccl-2.32.3.sh --arch sm_100` 构建原版 `v2.32.3-1`。默认使用 `nccl/nccl-2.32.3/build/lib/libnccl.so.2`，也可用 `NCCL_STOCK_LIB` 指定已有原版库。启动脚本替换 `LD_PRELOAD` 中的 NCCL，忽略 `FSDP3_PERSISTENT_NCCL_LIB`。各 rank 核对实际加载的库路径和版本。

```bash
# 在本目录预览。去掉 --dry-run 执行
bash run_gb200_comm_influence_on_gemm.sh --gpu 4 --stock-nccl --dry-run

# DP32，每个节点按相同顺序运行两轮，第一轮结束后再启动第二轮
bash run_gb200_comm_influence_on_rmsnorm.sh --gpu 32 --nnode 8 --cta 1 --stock-nccl
bash run_gb200_comm_influence_on_rmsnorm.sh --gpu 32 --nnode 8 --cta 1 --stock-nccl --stock-sync launch-event
```

[stock_nccl.py](stock_nccl.py) 调用 `ncclAllGatherConfig` 和 `ncclReduceScatterConfig`，逐次指定 `SYMK_STMC` 和 `SYMK_LDMC`，RS 为 BF16 SUM。两种同步方式都先在高优先级通信流提交集合通信，保留计算之间的 external event，在最后一个计算后汇合。图外的单元素 AllReduce 是组前屏障，检查重叠时只看图内的 STMC 或 LDMC。

- **默认 `--stock-sync fork-join`**。通信与计算使用独立缓冲区。同一张图从组首分出两条分支，所有 rank 传入空的 `launchCompletionEvent`，首个计算没有来自通信 kernel 的依赖。GPU 可以并发调度，也可能先执行计算。仅适用于计算不读取本次通信结果的场景。
- **原路径 `--stock-sync launch-event`**。首个计算额外等待 `launchCompletionEvent`，脚本要求 CUDA 驱动 API ≥ 12.9。NCCL 将该事件传给 [CUDA 的启动属性](https://docs.nvidia.com/cuda/archive/13.0.3/cuda-driver-api/group__CUDA__EXEC.html)。CUDA 只尽力在所有 block 开始执行时放行，允许下游等到整个 kernel 完成。persistent Plan 在 cluster 同步后主动写 ready，原版 STMC/LDMC 没有这个信号。

**对照时先看 `groups.csv`。** `compute_start_minus_comm_end_us >= 0` 表示通信已结束才开始计算，`compute_start_minus_comm_start_us < 0` 表示计算先启动。两列都取同卡同次回放首个计算的起点。只有 `overlap_pct=100` 且主方向有流量才通过通信覆盖验收。若只在 `launch-event` 下串行，支持启动等待导致串行的解释。若两者均串行，还需核对实际图依赖和资源调度。两种模式分目录分析，保留失败回放。

- 标准库模式仅接受零 pause，不执行定制 CE 分块。传非零 pause、`--rs-pause-position` 或 `--ce-granularity` 会报错。要与默认模式比较，可在默认模式加 `--pause 0`，单独比较相同计算、通信量和 CTA 配置下的 AG、RS 行。
- 两个方向 CTA 数相同时，用 `NCCL_SYM_CTAS` 固定为 `--cta N`。不同时，按原版 GB200 LSA 调优规则，两个值均须不超过 `ceil(32 / DP)`。例如 DP8 支持 `--ag-cta 2 --rs-cta 4`，DP32 可用 `--cta 4` 让两方向各用 4 CTA。
- 报告名含 `stock-2.32.3` 和同步方式。清单和四张 CSV 记录 `comm_variant=stock-2.32.3`、`stock_sync`、`rs_pause_position=none`。未写 `stock_sync` 且记录了 `launch_event=launchCompletionEvent` 的旧报告按 `launch-event` 分析。本地 `analyse.py` 逐回放核对 `ncclSymkDevKernel_AllGather_STMC`、`ncclSymkDevKernel_ReduceScatter_LDMC_sum_bf16` 和实际 CTA 数，不接受方向错误、其他算法或 persistent Plan。标准库采用 NCCL 原生 cluster 策略。

### CE AllGather 分块与 GPU 0 验收

- GB200 使用 V4 的直接路径。每个 rank 在自己的进程内调用 `ncclMultimemCeAllGather`，包括 GPU 0。无需 proxy 进程、额外的通信器或设备重排。CE 使用 ZERO CTA 策略，沿用 SM AG 的 BF16 源分片、完整输出、计算输入及 margin。
- `--ce-granularity` 指定**每个 rank 单次拷贝的字节数**，逗号分隔，支持整数字节或 `KiB`、`MiB`、`GiB`。默认 `0,16MiB,4MiB,1MiB,256KiB,64KiB`，默认列表会跳过不小于本地分片的非零粒度。`0` 表示整片，单独指定 `--ce-granularity 0` 可只跑整片对照。自定义列表可以省略 0，粒度不得大于本地分片。`--pause`、`--ag-pause` 和 `--rs-pause` 只作用于 SM 对照。
- 每种粒度单独捕获图，每次回放只有一次 AG。V4 在同一通信流中先做一次 ready，按粒度连续提交 multicast 拷贝，尾块只拷剩余字节，最后做一次 complete。**块间不插入同步、pause 或独立的集合通信**。例如 DP32、`--size-mib 8192` 时，每卡发送 256 MiB，64 KiB 对应 4096 个拷贝节点。更小的块会进一步增加图节点、Nsys 采集开销和报告体积。
- 所有进程在创建通信器前设置 `NCCL_CE_MC_SELF_IMPORT=1`。multicast 创建者 rank 0 重新导入自己导出的句柄，再用导入的句柄建映射。node0 会在 `nccl-*.log` 中核对 `CE multicast rank 0 self-imported FABRIC handle` 或对应的 `POSIX_FD` 记录，并将匹配行保存在 `benchmark.log`。缺少接口、self-import 记录或 CE 调用失败时停止。
- 扫描前只执行两次图外整片 CE AG，初始化同步窗口并将 ready/complete 序号推进到 3/4，避免第一次回放误读同步值 1。捕获时，[ce_ready.cc](ce_ready.cc) 在主机上核对所有块的源偏移、大小及两个同步节点。计算与第一块共享 ready 依赖，组末等待 complete。两个分支的实际启动先后由 GPU 调度。
- **硬件通道逐卡验收**。分析器按进程、回放、图、设备和流关联 Nsys 记录，逐块核对数量、字节数和 DumpTimeline 的 `Channel type`。只剔除首尾两个 4 B 同步写，恰为 4 B 的尾块仍须验收。每张采集卡（含 node0 的 GPU 0）所有数据块都必须为 `Async Memcpy`。发现 `Compute`、缺少通道证据、出现额外通信 kernel 或没有 NVLink RX 请求流量时验收失败。通道验收在本地运行 `analyse.py` 时执行。要验收整个多节点作业，请在运行和打包时都加 `--nsys all`。

## 压缩下载包，在本地分析

五个测试入口默认都使用 `--export=none --stats=false`。旧命令中的 `--report-only` 和 `--nsys-report-only` 仍可保留。已有 `.nsys-rep` 的实验无需重跑。

**在 GPU 端压缩。** 等所有节点结束后，在共享结果目录所在的任一节点执行一次。以下命令从 Bridge 仓库根目录运行，打包五个入口中匹配 DP32、AG 1 CTA、RS 1 CTA 的所有批次。

```bash
d=examples/scale-down/04-motivation/02-comm-influence-on-kernels
bash "$d/simplify.sh" --gpu 32 --ag-cta 1 --rs-cta 1
```

- `simplify.sh` 只筛选和压缩文件。默认在结果根目录生成 `gb200-comm-simplify-<时间>.zip`，终端的 `Download:` 行给出路径和大小。只需下载该 ZIP。原始文件保持不变，指定 `-o FILE.zip` 时也不会覆盖已有文件。
- 不带参数会收集所有规模。与测试入口共用 `--results-root DIR` 或 `RESULTS_ROOT`。也可直接传一个实验目录、`dp…` 目录或 `nodeN` 目录，例如 `bash "$d/simplify.sh" "$run_dir"`。
- 默认收集各批次的 `node0/*.nsys-rep` 及所有节点的 `rank*.json`、`command.txt`、`clocks.csv`、`benchmark.log`。全节点采集的实验可加 `--nsys all`，明确指定单个节点目录时只收该节点。ZIP 保留目录层次和时间戳，`manifest.json` 列出报告及不完整的节点。不打包 SQLite、扩展构建目录或可重新生成的四张 CSV。

**在本地分析。** 下载后，在本地 Bridge 仓库运行以下命令，将文件名换成实际 ZIP。需要能读取该报告的 Nsight Systems CLI，无需 GPU。

```bash
d=examples/scale-down/04-motivation/02-comm-influence-on-kernels
uv run --no-sync python "$d/analyse.py" ~/Downloads/gb200-comm-simplify-YYYYMMDD-HHMMSS.zip
```

`analyse.py` 在 ZIP 旁解压到同名目录，按报告依次导出所需的表，分析后自动清理临时 SQLite。四张 CSV 写在各自的 `nodeN/`。再次运行时直接传解压目录，也支持单个 `.nsys-rep` 或 `.sqlite`。本机 CLI 按 `--nsys-bin`、`NSYS_BIN`、仓库的 2026.6.1、macOS 应用、PATH 的顺序查找。含 `ce_ag` 的 SQLite 须保留同目录同名的 `.nsys-rep`。若找不到 Nsight Systems 的 DumpTimeline，可用 `DUMP_TIMELINE` 指定可执行文件路径。旧报告无需通道检查。

## 结果与验收

实际启动时，每个节点在检查 MCore、GPU、NCCL 和同步时间戳之前就会打印 `Startup log` 并开始记录。若在这些步骤失败，查看 `gb200/comm_influence_on_<入口后缀>/startup/nodeN-<时间>-<随机串>/benchmark.log` 末尾的 `stage`、`rc` 和前面的错误信息。结果目录建立后，同一份日志移至下方的 `nodeN/benchmark.log`，继续记录锁频、运行和采集输出。`--dry-run` 不检查 MCore 或硬件，也不写日志。

如果看到 `stage=mcore`，按日志列出的路径检查缺失的文件或接口。目录存在并不代表版本兼容。若之前的训练使用了已更新的子模块，可在 Bridge 仓库根目录执行 `export MEGATRON_LM_DIR="$PWD/3rdparty/Megatron-LM"`，再运行原命令。脚本不修改子模块。

结果在 `results/scale-down/04-motivation/02-comm-influence-on-kernels/gb200/comm_influence_on_<入口后缀>/dpN-agA-rsR-<时间>/nodeN/` 下。`--results-root DIR` 替换 `gb200/` 之前的根目录。每个节点保存命令、版本与哈希、rank 配置、锁频前后核验值和每 100 ms 的 `clocks.csv`。确认采集期间频率稳定。采集节点另存 `.nsys-rep`。在本地运行 `uv run --no-sync python analyse.py REPORT.nsys-rep` 后，报告所在目录会生成下列四张 CSV。

| 文件 | 统计口径 |
|---|---|
| `kernels.csv` | 每次计算的起止 ns、耗时 µs、TFLOP/s、逻辑 GB/s、实际 kernel、grid、cluster、共享内存和通信或占位覆盖率 |
| `samples.csv` | 每卡从首个计算开始到末个计算结束之间的完整采样区间。跨算子边界的区间保留，index 留空。含 SM Active、DRAM 读写、NVLink RX/TX、C2C 的字节数、GB/s 和标称峰值占比 |
| `groups.csv` | 每组计算跨度除以次数（`us`）、单个 kernel 的平均耗时（`mean_kernel_us`）、采样时间加权带宽、后台时长、换算的 bus GB/s 和验收标记 |
| `summary.csv` | 每个 rank 各配置的组中位数、相对同入口独跑的耗时增幅与吞吐损失。先按卡比较，跨 rank 不能当作独立重复 |

**计算顺序验收。** 新报告标记 `compute_sync=external_event`，逐次回放检查每个后继计算的 `start_ns >=` 前一个计算的 `end_ns`，有交叠就报错。这项检查由本地 `analyse.py` 执行。未记录该设置的旧报告标记为 `legacy`，保留原有的时间交叠统计。两种报告应分别比较。看单个 kernel 耗时用 `mean_kernel_us`，看包含事件间隙的平均耗时用 `us`。`gap_us` 为每组计算之间的空隙总时长，包含事件和调度开销。

**在 Nsys 时间线上看 NVLink 带宽。** 打开新采集的 `.nsys-rep`，在每张采集卡的 GPU Metrics 下展开 `NVLink TX User Data` 和 `NVLink RX User Data`。每个方向的 Requests、Responses 都提供区间用户字节数（`Bytes`）、带宽（`GB/s`）和相对该计数器持续峰值的占比（`Throughput %`）。默认 `--metric 100000`，约每 10 µs 一次。查看同一方向的用户数据总带宽时，将同一采样区间内的请求和响应 GB/s 相加，不含协议开销。

分析脚本仍按 [GB200 计数器配置](../../../gb200/nvls-collective-gemm-background/gb200-hbm-nvlink.config) 的区间计数除以实测间隔，兼容仅含原始计数的旧报告。`samples.csv` 的 `nvlink_tx_user_gbps`、`nvlink_rx_user_gbps` 已按方向合计。对应的 `*_pct_of_nominal` 按单向标称 900 GB/s、双向合计 1800 GB/s 换算，与 Nsys 的 `Throughput %` 分开解读。DRAM 每 sector 32 B，读写共用 8000 GB/s 分母。上述流量覆盖整张卡，无法按 kernel 精确分摊。

GEMM 用 2MNK FLOP 和 2(MK+KN+MN) B。RMSNorm 的逻辑字节计 BF16 输入、权重、输出和 FP32 rsigma。看 AG 优先用 `rx_requests_gbps`，RS 用 `tx_responses_gbps`。`comm_bus_gbps` 按完整字节数 × (DP−1)/DP ÷ `comm_us` 换算，SM 与 CE 的时间区间见下文。

四张 CSV 都记录配置的 `ag_ctas`、`rs_ctas` 和 Nsys 观测到的 `background_ctas`。独跑和 CE 为 0，占位为 1。两种 SM 模式都核对通信 grid 和每个 CTA 的 512 个线程。仅 persistent Plan 要求 cluster 大小等于该方向的 CTA 数。`background_kernel` 和 `background_cluster` 记录实测后台 kernel 名和 cluster 大小。CE 行的 `pause` 留空，`ce_granularity_bytes`、`ce_chunks`、`ce_channel`、`ce_payload_bytes` 分别记录分块粒度、数据块数、实测通道和整片字节数。`waves_minus_one_slot_model` 只用于单槽位损失的敏感性分析，不能据此推断多 CTA 下的实际波次。

**先检查覆盖，再比较速度。** 每组要求计算被对应后台 kernel 或 CE payload 完整覆盖，AG 或 RS 主方向有流量，跨配置同一入口的选核和 grid 一致。缺回放、缺采样或采样间隙超过 1.5 个周期会报错。覆盖不足时保留明细、该配置汇总速度留空。若通信提前结束，可增大 `--size-mib` 后整组重跑。对照两个 B9 入口时，同时看独跑绝对耗时、占位增量、实测 kernel 名称和 `waves_model` / `waves_minus_one_slot_model`。模型不适用时留空。仅凭减速缩小无法确认波次变化。

比较同一 rank 的 `ce_ag` 和 `ag` 时，先看 `slowdown_pct` 与计算期间的 `rx_requests_gbps`。CE 的 `comm_us` 和 `comm_bus_gbps` 取本卡首块开始到末块结束的跨度，包含块间空隙，排除首尾同步。SM 的对应值包含整个通信 kernel 的同步和尾部。实际带宽不同时，计算耗时差还包含带宽争用的影响。

CE 的 `overlap_pct` 按上述跨度验收完整覆盖。`ce_gap_us` 统计这次 AG 内的块间空隙总长，`ce_payload_overlap_pct` 用所有数据块时间区间的并集计算实际拷贝覆盖率。分块越小，两种覆盖率可能相差越大。计算窗口必须与实际数据拷贝有交集。
