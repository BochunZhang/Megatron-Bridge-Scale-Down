# GB200 计算与通信并发时的本地读延迟

本目录沿用 [02 的算子、Multimem Plan 和 CUDA Graph](../02-comm-influence-on-kernels/README.md)。每张 152 SM 的 GB200 划出 **2 个 SM 给 Edro 探针**，其余 **150 个 SM 由计算、通信和占位共享**。算子独跑、通信独跑、并跑和关闭采样的对照都保持同样的物理分区。

测量值是负载运行期间，另一组 SM 发起的本地 8 字节随机依赖读所经历的延迟。它包含地址翻译、缓存、内存路径、调度及少量计时开销。不能将它解释为某条 GEMM、RMSNorm 或 NCCL 指令自身的硬件延迟。

## 快速开始

在仓库根目录、专用 GPU 分配上执行。硬件与软件要求沿用 [02 的启动说明](../02-comm-influence-on-kernels/README.md#启动)，另需 NumPy、支持 Green Context 的 CUDA 开发工具链和驱动、映射的 pinned host memory。建议 CUDA 13.1+，CUDA 13.0 的细粒度切分可能限制 cluster，实际分配和 graph node 都要通过校验。需支持 `ncclMultimemPlanRecordFirst` 的 **persistent NCCL 2.32.3**，以及带 `MultimemGraphBatch` 的 MCore，示例提交 `b5c7b6db81927c2bff48b41617f144f43564ce91`。可用 `MEGATRON_LM_DIR`、`FSDP3_PERSISTENT_NCCL_LIB`、`CUDA_HOME` 和 `NSYS_BIN` 指定实际环境。

```bash
d=examples/scale-down/04-motivation/03-memory-latency-detect
bash "$d/run_gb200_memory_latency_rmsnorm.sh" --gpu 4 --pause 0 --groups 1 --dry-run

# 首轮只测无 pause，先检查探针本身的扰动。
for variant in gemm rmsnorm rmsnorm_hidden; do
    bash "$d/run_gb200_memory_latency_${variant}.sh" --gpu 4 --pause 0 --probe-off
    bash "$d/run_gb200_memory_latency_${variant}.sh" --gpu 4 --pause 0
done

# B9 的两种 SM 预算
bash "$d/run_gb200_memory_latency_gemm_more_wave.sh" --gpu 4 --pause 0
bash "$d/run_gb200_memory_latency_gemm_more_wave_with_margin.sh" --gpu 4 --pause 0
```

- 未指定 pause 时按总卡数扫描 AG、RS 各自的默认列表。也可指定 `--ag-pause 0,512 --rs-pause 0,256`。每个 pause 都有对应的通信独跑和并跑。`--cta N` 同时设置两个方向，`--ag-cta`、`--rs-cta` 优先，支持 1、2、4、6、8。
- 默认每配置预热 2 轮、采集 5 轮、每轮 10 次计算。`--size-mib 8192` 是每卡 AG 完整输出或 RS 完整输入，分片为其 1/DP。沿用 BF16 STMC 和 LDMC SUM，单次回放只有一个方向。锁频 1800 MHz，退出时对所选卡执行 `--reset-gpu-clocks`，不会恢复先前自定义的锁频。
- 支持总卡数 4、8、16、32、64，同一 NVLink multicast 域。跨机时各节点传相同的 `--gpu`、`--nnode` 和测试参数，设置 `MASTER_ADDR`、`MASTER_PORT`、各自的 `NODE_RANK`。默认 `--nsys all`，`--nsys node0` 只对 node0 做时间线分析，所有节点仍记录探针。`--report-only` 保留报告和原始记录，跳过导出分析。
- 多节点沿用 [02 的启动和退出屏障](../02-comm-influence-on-kernels/README.md#启动)，共享结果目录需支持硬链接。node0 退出时间戳同步、各节点完成探针编译并核对参数后，`torchrun` 才会复用 `MASTER_PORT`。每次等待默认最多 1800 秒，可用 `FSDP3_SYNC_TIMEOUT_SECONDS` 调整。重试请使用新的时间戳或结果目录。
- 默认每个 rank 的 4 条链合计占用约 16 倍 L2 容量的显存。`--probe-capacity 1048576` 按每个 warp 每轮的最大样本数设置，须为 32 的倍数。默认映射缓冲区每卡 128 MiB，跨轮复用。原始文件按实际样本数增长，每条读 32 字节。长 pause 与多卡运行前先检查存储空间和写带宽。容量耗尽时保留已写数据并报错，禁止绕回覆盖。

## RS 独跑对照

默认 `--rs-pause-position after-stg` 使用 V5，`before-stg` 使用原有 V4。先按[构建说明](../../../../install/README-nccl-2.32.3-persistent-multimem-ag-rs.md#rs-写回前后对照)安装两版。若设置了 `FSDP3_PERSISTENT_NCCL_LIB`，它必须指向所选版本。启动器检查实际库的版本，所有节点须选同一位置。报告文件名、`command.txt`、rank JSON 和分析 CSV 均标明位置。旧记录缺失此字段时显示 `unknown`。

下面的命令用于 8 节点、每节点 4 卡的独跑测试。在各节点配好分布式环境变量后，从 Bridge 根目录执行相同的循环。两版用相同的 13 档 RS pause、1 CTA、8192 MiB、1800 MHz、预热 2 轮和采集 5 轮。这里使用各自的默认安装目录。

```bash
(
    set -e
    d=examples/scale-down/04-motivation/03-memory-latency-detect
    for pos in after-stg before-stg; do
        env -u FSDP3_PERSISTENT_NCCL_LIB -u RUN_TIME bash "$d/run_gb200_memory_latency_rmsnorm.sh" \
            --gpu 32 --nnode 8 --cta 1 --rs-only --rs-pause-position "$pos"
    done
)
```

`--rs-only` 只采集 `rs_only`，探针开启时另采集 `idle`。工作图保留 CUDA Graph、通信优先和 Green Context 分区，测量期间不发射 RMSNorm、占位或 AG。去掉该选项即可检查并跑。两版的前反向 RMSNorm margin 均为 3，仅运行前向。独立微基准没有 FSDP3 训练层边界，强同步开关不适用。两版保持同样的探针开关。若需关闭探针，给两次命令都加 `--probe-off`。

在 `latency-summary.csv` 中选择 `mode=rs_only`，按 rank 和 pause 配对。先比较两版的 `pause=0`，再查看各自的带宽降幅。若相同 pause 下某版的降幅持续更大、`comm_us` 相应增长，且差异超过逐轮波动，说明该版在这个配置下限速更明显。逐轮数据在 `latency-groups.csv`。

| RS 独跑字段 | 口径 |
| --- | --- |
| `rs_mid60_tx_gbps` | 仅使用完整落在通信 kernel 中间 60% 的区间，以 TX 响应字节数除以这些区间的总时长，单位为每卡 GB/s。缺少完整区间时留空。 |
| `rs_full_tx_gbps` | 用 kernel 内完整采样区间的 TX 响应字节数除以整个 kernel 时长，单位为每卡 GB/s。 |
| `rs_mid60_drop_pct` | 仅在汇总中计算。先取每档各轮中段带宽的中位数，再算 `100 × (1 − 当前档 / 同一运行同一 rank 的零暂停档)`。基线缺失或为零时留空。 |

## 32 卡默认 pause 扫描

五个入口都使用下表的默认值，单位为 SM cycles。每个方向 13 档，各测通信独跑和并跑。开启探针时再加 idle、solo 和 placeholder，每个入口共 55 种配置，默认采集 275 轮。

| 方向 | 等步长区间（含两端） | 步长 | 其余测量点 |
| --- | --- | --- | --- |
| AG | 0–4096 | 512 | 5120、6144、7168、7680 |
| RS | 0–2048 | 256 | 3072、3584、4096、4608 |

若已有旧版扫描结果，可在原启动命令中加上以下参数，只补测新增的通信档位。每次启动仍会重新测量基线。

```bash
--ag-pause 512,1024,1536,2048,2560,3072,3584 --rs-pause 256,512,768,1024,1280,1536,1792
```

## 用例与 margin

| 入口后缀 | 02 的位置和形状 | 03 的设置 | 默认目标 SM |
| --- | --- | --- | --- |
| `gemm` | B1 FC2 dX，4096 × 17408 × 5120 | `NVTE_EXT_MARGIN_SM=2` | 150 |
| `gemm_more_wave` | B9 O dX，4096 × 6144 × 5120 | `NVTE_EXT_MARGIN_SM=2` | 150 |
| `gemm_more_wave_with_margin` | 同一 B9，沿用原固定 1 SM 额外预留 | `NVTE_EXT_MARGIN_SM=2+1` | 149 |
| `rmsnorm` | F4 Q RMSNorm，98304 × 256，zero-centered gamma | `2 + max(ag_cta, rs_cta)` | 149 |
| `rmsnorm_hidden` | 主干 RMSNorm，4096 × 5120，zero-centered gamma | `2 + max(ag_cta, rs_cta)` | 149 |

物理隔离由 [Green Context 分区库](../../../gb200/nvls-collective-gemm-background/green_context.cc) 确保。TE 的 margin 以设备总数 152 为基准，GEMM 的 SM target 是选核提示。RMSNorm 直接向 `tex.rmsnorm_fwd` 传入总 margin，同时设置前反向环境变量。AG 和 RS 分开跑，取较大的 CTA 数以保持同一个 sweep 的计算几何。例如 AG 2、RS 4 时 RMSNorm margin 为 6，目标 146 SM。这里仅测 RMSNorm 前向，不执行 backward。关闭探针仍保留 2 SM 和相同 margin。

每个入口在 `--pause 0` 下有七组。`idle` 只运行探针，测约 2 ms。`solo` 只跑计算，`placeholder` 是单 CTA 占位。`ag_only`、`rs_only` 单独运行对应通信，`ag`、`rs` 将同一通信与计算并跑。`--probe-off` 跳过 idle。对比 GEMM 和 RMSNorm 时各自使用所在运行的空闲和通信基线。

所有工作负载以整轮 CUDA Graph 捕获。计算、Multimem 和占位均在 150 SM 分区的流上捕获。并跑时 `bind_multimem_plan(..., launch_first=True)` 和 `compute.wait_event(started)` 先等通信 cluster 就绪，最后一个计算之后再等通信完成。当前实验没有 FSDP3 训练层边界，训练的 `fsdp3_strong_sync` 开关不适用。不会降级到 eager。探针在工作图外，四个 warp 均完成第一批后才允许回放，计算流在图和末尾时间戳完成后通知探针退出。

**计算逐次完成。** 所有 GEMM 和 RMSNorm 入口都在每对相邻计算之间插入独立的 `torch.cuda.Event(external=True)`。图中顺序为 `计算 i → record → wait → 计算 i+1`。默认 10 次计算有 9 个边界。事件仅操作计算流，不等待通信或探针结束。预热和 `--probe-off` 对照沿用相同顺序。仅有一个计算或纯通信时不加边界。

新结果的 rank JSON 和 CSV 标记 `compute_sync=external_event`。分析器要求每次计算的开始时间不早于前一次的结束时间，发现交叠会报告回放、位置和纳秒数并停止分析。时间线交叠本身不能证明硬件指令同时执行。旧数据缺少此标记时记为 `legacy`，不与新数据混合分析。`latency-kernels.csv` 的 `gap_before_ns` 是前一次结束到本次开始的间隔，首个位置留空。`span_per_call_us` 包含间隔，`compute_us` 和探针的计算窗口排除间隔。

## 对比两种 RMSNorm 的 RS 干扰

原入口按 24 个 Q head 分别归一化，行宽 256。新增 [rmsnorm_hidden](rmsnorm_hidden.py) 对每个 token 的完整 5120 维隐状态做归一化，形状依据 [Qwen3.5-27B 配置](../../../../src/megatron/bridge/recipes/qwen/gb200/qwen35.py#L493)。两者都用 TE BF16 `rmsnorm_fwd`、`eps=1e-6`、zero-centered gamma 和每次独立的输入输出。单份输入分别为 48 MiB 和 40 MiB。行宽、行数和总访存量同时变化，不能把二者的差异全部归因于行宽。

在相同设备上、用相同的卡数、通信 CTA、载荷、pause 和计算次数分别运行。下例只测 pause 0。

```bash
bash "$d/run_gb200_memory_latency_rmsnorm.sh" --gpu 4 --cta 1 --pause 0
bash "$d/run_gb200_memory_latency_rmsnorm_hidden.sh" --gpu 4 --cta 1 --pause 0
```

在各自的 `latency-summary.csv` 中比较同 rank 的 `rs` 行。先用 `compute_kernel` 和 `grid` 核对 TE 的实际选核与发射规模，完整名称以目标机为准。再看两列增幅。

- `span_vs_solo_pct` 衡量计算耗时变化。每轮 `span_per_call_us` 为首个计算开始至末个计算结束的跨度除以调用次数，包含内部间隙。逐 rank 取各轮中位数，再与同入口 solo 比较。探针关闭时也能比较。
- `vs_compute_pct` 衡量本地读探针 P50 相对同入口 solo 的增幅。只算完整落入计算 kernel 的读。对照 `rs_only` 与 `metrics.csv` 的 NVLink TX responses，确认 RS 当时是否有流量。

## 实时记录

[probe.cu](probe.cu) 参考 [Edro `4.1](https://arxiv.org/pdf/2612.16178#page=5) 的传感器，去掉限流控制。两个 CTA 各两个 warp。每个 CTA 额外预留 128 KiB 动态共享内存防止两个 CTA 同驻一个 SM。每个 warp 的 lane 0 沿独立的随机地址环执行 `ld.global.cg.u64`，用读取结果决定下一地址。结束时钟前的判空依赖该结果。`.cg` 仍允许 L2 命中，若要声称以 HBM miss 为主需另做命中率校准。

每次读记录 `begin_ns, end_ns, begin_cycles, end_cycles`。每 32 条由 warp 协作写入映射主机内存，随后以 [system-scope release/acquire](https://nvidia.github.io/cccl/unstable/libcudacxx/extended_api/memory_model.html) 发布完成计数。CPU 在回放期间轮询已发布前缀，追加每条原始记录并刷新 live CSV。每次轮询后等待约 0.5 ms。文件可见时刻受主机调度和文件系统影响，短回放可能在结束后一次写完。文件刷新不等于断电持久化。

运行时查看终端 `Live:` 行给出的文件。默认结果位置为 `results/scale-down/04-motivation/03-memory-latency-detect/gb200/latency_<variant>_probe_<on|off>/dpN-agA-rsR-时间/nodeN/`。`--results-root` 可替换 `gb200/` 之前的路径。

```bash
# 在输出的 node0 目录下
tail -f rank0-live.csv
```

| 文件 | 内容 |
| --- | --- |
| `rankN-live.csv` | 每次排空的 warp、样本偏移和数量、设备时间范围、平均 cycles 与 ns。含前导、尾部和计算间隙 |
| `rankN-warpW.bin` | 单个 warp 按时间追加的原始记录，小端四个 64 位整数，偏移单位为条 |
| `rankN-index.jsonl` | 各回放的四个文件偏移、条数、SM ID 和六个对时锚点。完成校验后逐轮写入 |
| `rankN.json` | 版本、GPU UUID、形状、实际分区、margin、计划和前后时钟 |
| `latency-kernels.csv` | 每次计算或独跑区间的起止、时长、有效条数、均值与 P50/P95/P99 |
| `latency-groups.csv` | 每轮的延迟统计、计算与通信时长、Green Context ID、对时换算参数和边界保护量 |
| `latency-summary.csv` | 每个 rank、用例和 pause 的计算 kernel、grid、摊销耗时及其相对独跑增幅，探针延迟分位数、相对增量与交互量 |
| `metrics.csv` | 02 的 HBM、NVLink、C2C 和 SM Active 计数器，默认 100 kHz，保留计算之间的空档 |

在 `.nsys-rep` 的 GPU Metrics 下展开 `NVLink TX User Data` 和 `NVLink RX User Data`，可对照探针时间查看请求和响应的 `Bytes`、`GB/s` 和 `Throughput %`。默认每约 10 µs 一个采样区间，可用 `--metric` 调整频率。`metrics.csv` 按方向合计用户数据带宽，峰值占比沿用 [02 的标称带宽口径](../02-comm-influence-on-kernels/README.md)。

## 打包下载

在所有节点结束写入后，从能看到完整结果的共享目录打包一次。在仓库根目录运行以下命令。

```bash
d=examples/scale-down/04-motivation/03-memory-latency-detect
# 每次匹配的运行只取 node0 的 .nsys-rep 和 rank0-live.csv
bash "$d/simplify.sh" --gpu 32 --cta 1

# 只下载已分析的 CSV、rank 配置和日志
bash "$d/simplify.sh" --gpu 32 --cta 1 --summary-only -o latency-summary-dp32.zip

# 需要在本地重新分析时，显式下载完整包（包含所有 rank 的原始样本，可能很大）
bash "$d/simplify.sh" --gpu 32 --cta 1 --full -o latency-full-dp32.zip
```

- 默认包只包含每次运行的 `node0/*.nsys-rep` 和 `node0/rank0-live.csv`。关闭探针的组只有报告。缺项时在终端告警，保留已有文件。可用 `--nsys all` 额外收集其他节点的报告。实时 CSV 只提供分批统计，无法重新计算逐 kernel 延迟分位数。
- `--summary-only` 包含分析 CSV（含 `metrics.csv`）、rank JSON 和日志。`--full` 另含全部节点的报告、回放索引、实时 CSV 和原始 `.bin`。若测试只采集 node0 的报告，可用 `--full --nsys node0`，其余节点的探针数据仍保留。这两种模式都在 `manifest.json` 的 `incomplete` 中记录缺项。
- 所有模式都保留匹配的算子、时间戳及 probe 开关组。支持 `RESULTS_ROOT`、`--results-root DIR` 或直接指定算子、`dp*`、`nodeN` 目录。指定单个节点时只收集该节点，默认模式下非零节点只有报告。不同方向的 CTA 数可用 `--ag-cta N --rs-cta M` 分别筛选。
- 下载终端 `Download:` 行给出的 `gb200-latency-simplify-<时间>.zip` 或 `-o` 指定的文件。已有 ZIP 不会被覆盖。若选中的文件在打包期间变化，脚本终止且不发布新包。

打包只用 Python 标准库，不需要 GPU 或 NCCL。跑测试可以复用 02 的 persistent NCCL 2.32.3，需支持 `ncclMultimemPlanEntrySize`、`ncclMultimemPlanRecord` 和 `ncclMultimemPlanRecordFirst`。启动器优先读取 `FSDP3_PERSISTENT_NCCL_LIB`，未指定时先找 `-qwen03`，再找默认目录。探针和 Green Context 辅助库由启动器单独编译。只有需要新建兼容库时才使用[仓库安装脚本](../../../../install/install-nccl-2.32.3-persistent-multimem-ag-rs.sh)。

## 分析与验收

默认完成后自动分析。已有 `.nsys-rep` 时，保留同目录下的 rank 元数据、index 和所有 bin 文件，在仓库根目录重跑。

```bash
nsys export --type=sqlite --output="$node/trace.sqlite" "$node/trace.nsys-rep"
uv run --no-sync python "$d/analyse_latency.py" "$node/trace.sqlite"
```

1. 比较 `--probe-off` 与正常组的计算和通信时长，检查探针写入主机内存产生的 C2C 流量。建议将中位时长变化超过 2% 的配置单列调查。探针关闭时延迟列为空。
2. 以 [Nsight graph node 的 Green Context ID](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/green-contexts.html) 检查实际隔离，核对 kernel、grid、cluster、CTA、方向流量和通信覆盖。每次计算必须完整落在后台 kernel 内，覆盖不足时增大通信载荷后重测。通信 kernel 时间含同步等待。
3. 逐卡逐轮以回放前后三个设备时间戳分别对齐 Nsight 的 stamp 区间。两端各扣除测得的不确定度和 1 µs 量化余量。只接受完整落在一个目标 kernel 内的读，去掉第一批和计算空档，相交的相邻计算区间不重复计数。样本少的 P99 仅用于诊断。`mean_ns` 和分位数按 1800 MHz 换算，另查 `clocks.csv`。实时 CSV 不能替代对齐后的结果。
4. `interaction_ns = P50(并跑) − P50(计算) − P50(通信) + P50(空闲)`。正值表示高于该加法对照。要判断业务影响，需同时比较计算时间、通信时间与实际带宽。
