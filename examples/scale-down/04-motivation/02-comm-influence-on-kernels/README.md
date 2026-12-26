# GB200 · 通信 CTA 数量和带宽对 GEMM 和 RMSNorm 的影响

固定 SM 频率 1800 MHz。每个入口依次跑独跑、单 CTA 占位、AllGather 扫描、ReduceScatter 扫描。每组在同一张 CUDA Graph 内连续运行 10 次相同形状的计算，AG 或 RS 组只发一次大通信。默认每个配置预热 2 组、采集 5 组。

## 为什么选这三个位置

从 [03 的 Qwen3.5 27B 实验](../../03-motivation/02-fsdp3-influence-on-training/03-qwen-27b/README.md) 中选取。BF16、8 层全注意力、序列 4096、MBS 1、TP 1。下表是 **旧训练 trace 的中位数**，未锁频。各取 node0 的 4 张卡、4 个 microbatch、每方向执行序第 2–7 层，共 96 个相关观测，不能视为 96 次独立运行。

| 入口后缀 | 位置与形状 | 旧训练证据 | 目的 |
|---|---|---|---|
| `gemm` | B1，FC2 dX，M/N/K = 4096/17408/5120 | DP8 无占位 408.63 µs，单 CTA 占位 408.36 µs，−0.07% | 对少一个 SM 较不敏感的对照 |
| `gemm_more_wave` | B9，O dX，4096/6144/5120 | DP8 同一对照从 157.04 到 168.26 µs，+7.14% | 接近 wave 容量边界 |
| `gemm_more_wave_with_margin` | 同一 B9，固定 `NVTE_EXT_MARGIN_SM=1` | 待实测 | 比较选核、grid、独跑代价与占位增量 |
| `rmsnorm` | F4，Q RMSNorm 前向，98304 × 256 | DP64 单 CTA 占位 23.44 µs，AG pause 0 为 133.28 µs，8192 为 27.36 µs | 对 AG 带宽敏感，三组均为 1208 CTA |

核对依据为 `results/scale-down/03-motivation/02-fsdp3-influence-on-training/03-qwen-27b/` 下的 `placeholder-kernels.csv`、`placeholder-waves.csv`、`gb200/analysis/compute-kernels.csv` 和以下原始报告。B1/B9 用 00 组 `dp8-cta1-00-261223-150350` 两个 case，F4 用 00 组 `dp64-cta1-00-261223-150302` 占位和 05 组 `dp64-cta1-05-261223-125504` 的 AG 0、8192。配置中的 `num_attention_heads=24`、`kv_channels=256` 给出 O dX 输出宽度 6144 和 Q 的 4096×24 行。这里修正了旧分析文字中的 3072。位置由执行顺序、配置和几何推断。

- 两个 GEMM 复用 TE `general_gemm(W, dY, layout="NN", grad=True)`。原 GB200 组不设置外部 margin。margin 组在独跑、占位和两种通信下都向 TE 请求 151 SM。TE 2.21.0 的 `pytorch/csrc/extensions/gemm.cpp` 和 `common/gemm/cublaslt_gemm.cu` 将该请求传给 cuBLASLt 的 `CUBLASLT_MATMUL_DESC_SM_COUNT_TARGET`。选核可能保持不变，这个参数不强制限制实际驻留。
- B1 的 `128x256_64x6_2x1_2cta_v_bz_NNT` 和 B9 的 `128x192_64x7_2x1_2cta_v_bz_NNT` 分别为 2176 和 1056 CTA。按双 CTA cluster、76→75 并发槽位的等长模型，1088 个 cluster 仍需 15 波，528 个由 7 波变 8 波，末波溢出 3 个。Nsys 未测量每个 cluster 的执行波次，动态调度也可能吸收尾部。
- RMSNorm 用 TE `rmsnorm_fwd`，epsilon 为 1e-6，zero-centered gamma。四种场景的前向 margin 固定为 `max(AG CTA, RS CTA)`，默认为 1。AG 和 RS 分开扫描。反向未执行。跨运行改变最大 CTA 数也会改变 RMSNorm 的 SM 预算，比较时使用各自的独跑基线。每次计算使用独立输入和输出，避免连续复用单份 Q 数据。

## 启动

沿用 [03 的环境](../../03-motivation/02-fsdp3-influence-on-training/03-qwen-27b/README.md)，需要 152 SM GB200、PyTorch 2.13、TE 2.21、CUDA Toolkit、Ninja、锁频及 GPU metrics 权限。所有 rank 必须在同一个支持 NVLS 的域中，跨节点需要 IMEX。使用专用 GPU，退出时通过 `--reset-gpu-clocks` 解除本次参与卡的锁频，已有自定义锁频不会恢复。

1. 使用包含 `SMPlaceholder`、`MultimemGraphBatch` 和 `bind_multimem_plan(..., launch_first=True)` 的 Megatron-LM，例如 `core_v0.19.0_scale_down` 的 `b5c7b6db81927c2bff48b41617f144f43564ce91`。未设置 `MEGATRON_LM_DIR` 时，脚本从 Bridge 仓库根目录依次检查 `../megatron-lm`、`3rdparty/Megatron-LM`、`../Megatron-LM-Scale-Down`，选择第一个包含所需文件和接口的目录。若明确设置了该变量，只检查指定目录。所有节点应使用相同版本。
2. 使用[仓库的 NCCL 2.32.3 persistent 补丁](../../../../install/README-nccl-2.32.3-persistent-multimem-ag-rs.md)，须有 `ncclMultimemPlanRecordFirst`。优先使用 `FSDP3_PERSISTENT_NCCL_LIB`，其次为仓库内的 `-qwen03` 和默认安装路径。Nsight Systems 优先使用 `NSYS_BIN`，其次是仓库的 `NsightSystems-2026.6.1/bin/nsys` 和 PATH。
3. 在本目录运行。每节点可见卡数应为总卡数除以节点数。多节点在每个节点设置相同的 `MASTER_ADDR`、`MASTER_PORT`、结果根目录和不同的 `NODE_RANK`，各自执行同一命令。默认仅 node0 采集 Nsys，`--nsys all` 逐节点采集。

```bash
bash run_gb200_comm_influence_on_gemm.sh --gpu 4 --dry-run
bash run_gb200_comm_influence_on_gemm.sh --gpu 4
bash run_gb200_comm_influence_on_gemm_more_wave.sh --gpu 4
bash run_gb200_comm_influence_on_gemm_more_wave_with_margin.sh --gpu 4
bash run_gb200_comm_influence_on_rmsnorm.sh --gpu 4

# 8 节点，每节点 4 卡。逐节点执行
bash run_gb200_comm_influence_on_rmsnorm.sh --gpu 32 --nnode 8 --nsys all \
    --ag-cta 2 --rs-cta 4 --ag-pause 0,4096,6144,7168 --rs-pause 0,2048,3584
```

- `--ag-cta N` 和 `--rs-cta N` 分别指定每张卡的通信 CTA 数，默认均为 1。也可用 `--cta N` 同时设置，单方向参数优先。当前 NCCL 单方向 Plan 支持 1、2、4、6、8。每个方向的所有 pause 共用该方向的 CTA 数。占位对照始终保留 1 SM，GEMM margin 组仍为 1 SM。
- `--gpu` 支持总卡数 4、8、16、32、64。默认 pause 见 [suite.sh](suite.sh)，每方向包含 0，单位为 SM cycles。`--pause 0,1024,2048` 同时替换两个方向，或按方向分别替换。自定义列表需显式写入 0。
- `--size-mib 8192` 是每个 rank 的 AG 完整输出、RS 完整输入大小，分片为其 1/DP。AG 与 RS 分配独立缓冲。`--kernels 10 --warmup 2 --groups 5 --metric 100000` 可调。采样频率单位 Hz。`--dry-run` 只预览计划和命令，不访问 GPU。
- 每个 rank 使用 `register_mem_pool(..., symm=True)`，为 AG 和 RS 分别捕获 STMC 和 LDMC SUM 的 HBM Plan。每张图在捕获时指定 CTA 数和 pause。计算流等待整个通信 cluster 就绪，末尾等待通信完成。占位沿用 512 线程、128 KiB 动态共享内存的 `fsdpPlaceholder`，就绪后才开始计算，最后一个计算结束后释放。对轻量 kernel 仍可能同 SM 共驻。
- 这是独立算子实验。用完整组捕获、Plan 的启动就绪边和每组前的单元素 GPU AllReduce 实现同步。AllReduce 在图外，计时排除同步、预热和通信尾部。没有调用训练层的 FSDP3 hooks。预热后逐配置检查 BF16 通信结果和计算输出抽样。通信注册失败或 Plan 不可用时停止。

## 压缩下载包，在本地分析

已有 `.nsys-rep` 的实验无需重跑。以后只在本地分析时，四个测试入口都可加 `--report-only`，在 GPU 端保留 Nsys 报告，跳过 SQLite 导出和 CSV 分析。

**在 GPU 端压缩。** 等所有节点结束后，在共享结果目录所在的任一节点执行一次。以下命令从 Bridge 仓库根目录运行，打包四个入口中匹配 DP32、AG 1 CTA、RS 1 CTA 的所有批次。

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

`analyse.py` 在 ZIP 旁解压到同名目录，按报告依次导出所需的 7 张表，分析后自动清理临时 SQLite。四张 CSV 写在各自的 `nodeN/`。再次运行时直接传解压目录，也支持单个 `.nsys-rep` 或 `.sqlite`。本机 CLI 按 `--nsys-bin`、`NSYS_BIN`、仓库的 2026.6.1、macOS 应用、PATH 的顺序查找。

## 结果与验收

实际启动时，每个节点在检查 MCore、GPU、NCCL 和同步时间戳之前就会打印 `Startup log` 并开始记录。若在这些步骤失败，查看 `gb200/comm_influence_on_<入口后缀>/startup/nodeN-<时间>-<随机串>/benchmark.log` 末尾的 `stage`、`rc` 和前面的错误信息。结果目录建立后，同一份日志移至下方的 `nodeN/benchmark.log`，继续记录锁频、运行和分析输出。`--dry-run` 不检查 MCore 或硬件，也不写日志。

如果看到 `stage=mcore`，按日志列出的路径检查缺失的文件或接口。目录存在并不代表版本兼容。若之前的训练使用了已更新的子模块，可在 Bridge 仓库根目录执行 `export MEGATRON_LM_DIR="$PWD/3rdparty/Megatron-LM"`，再运行原命令。脚本不修改子模块。

结果在 `results/scale-down/04-motivation/02-comm-influence-on-kernels/gb200/comm_influence_on_<入口后缀>/dpN-agA-rsR-<时间>/nodeN/` 下。`--results-root DIR` 替换 `gb200/` 之前的根目录。每个节点保存命令、版本与哈希、rank 配置、锁频前后核验值和每 100 ms 的 `clocks.csv`。确认采集期间频率稳定。采集节点另存 `.nsys-rep`、SQLite 和四张 CSV，可用 `uv run --no-sync python analyse.py REPORT.sqlite` 重新分析。

| 文件 | 统计口径 |
|---|---|
| `kernels.csv` | 每次计算的起止 ns、耗时 µs、TFLOP/s、逻辑 GB/s、实际 kernel、grid、cluster、共享内存和通信或占位覆盖率 |
| `samples.csv` | 每卡从首个计算开始到末个计算结束之间的完整采样区间。跨算子边界的区间保留，index 留空。含 SM Active、DRAM 读写、NVLink RX/TX、C2C 的字节数、GB/s 和标称峰值占比 |
| `groups.csv` | 每组计算 kernel 耗时之和除以次数、包含空档的跨度、采样时间加权带宽、通信全长、算法换算的 bus GB/s 和验收标记 |
| `summary.csv` | 每个 rank 各配置的组中位数、相对同入口独跑的耗时增幅与吞吐损失。先按卡比较，跨 rank 不能当作独立重复 |

GEMM 用 2MNK FLOP 和 2(MK+KN+MN) B。RMSNorm 的逻辑字节计 BF16 输入、权重、输出和 FP32 rsigma。物理带宽按 [GB200 计数器配置](../../../gb200/hbm-conflict/gb200-ce-hbm-metrics.config) 的区间计数除以实测间隔，DRAM 每 sector 32 B，读写共用 8000 GB/s 分母，NVLink 请求与响应的用户字节分 RX/TX 各 900 GB/s、双向合计 1800 GB/s。此处是设备总流量，无法按 kernel 精确分摊。看 AG 优先用 `rx_requests_gbps`，RS 用 `tx_responses_gbps`。全通信的 `comm_bus_gbps` 按完整字节数 × (DP−1)/DP ÷ 通信时长计算，包含等待和尾部。

四张 CSV 都记录配置的 `ag_ctas`、`rs_ctas` 和 Nsys 观测到的 `background_ctas`。独跑为 0，占位为 1。通信的 grid 和 cluster 必须与该方向的配置一致。`waves_minus_one_slot_model` 只用于单槽位损失的敏感性分析，不能据此推断多 CTA 下的实际波次。

**先检查覆盖，再比较速度。** 每组要求计算被对应后台 kernel 完整覆盖，AG 或 RS 主方向有流量，跨配置同一入口的选核和 grid 一致。缺回放、缺采样或采样间隙超过 1.5 个周期会报错。覆盖不足时保留明细、该配置汇总速度留空，可增大 `--size-mib` 后整组重跑。对照两个 B9 入口时，同时看独跑绝对耗时、占位增量、实测 kernel 名称和 `waves_model` / `waves_minus_one_slot_model`。模型不适用时留空。仅凭减速缩小无法确认波次变化。
