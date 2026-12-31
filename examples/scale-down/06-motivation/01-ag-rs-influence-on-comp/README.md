# GB200 上对称 AG、RS 的带宽与计算耗时

固定 BF16 消息、计算形状和频率，分别改变 AllGather STMC 和 ReduceScatter LDMC SUM 的 CTA 数与每个 CTA 的 warp 数。每张图只执行一次集合通信。先看同一 CTA 数下的曲线，再比较总 warp 数相同、CTA 数不同的点。改变 warp 数也会改变驻留、寄存器占用和访存并发度，曲线反映这些因素的共同影响，不能单独归因于带宽。

## 原版 NCCL 2.32.3 的选择

下表是 SM100、单一 LSA/NVLink 域、单个 8192 MiB 完整张量、对称注册、限定 STMC 和 LDMC 时的**每卡模型结果**。未施加环境或逐调用 CTA 限制。每个 CTA 有 512 个线程，即 16 个 warp。

| GPU | AG CTA | AG 总 warp | RS CTA | RS 总 warp | 原版模型的 CTA 搜索上限 |
|---:|---:|---:|---:|---:|---:|
| 4 | 4 | 64 | 6 | 96 | 8 |
| 8 | 2 | 32 | 4 | 64 | 4 |
| 16 | 1 | 16 | 2 | 32 | 2 |
| 32 | 1 | 16 | 1 | 16 | 1 |
| 64 | 1 | 16 | 1 | 16 | 1 |

- 在独立的 CPU 驱动程序中，用该版本的三个 LSA 源文件和上述输入复算了选择结果。原版 [lsa.cc](https://github.com/NVIDIA/nccl/blob/12df1a11afad322be5a204a2db890161cbf8131d/src/tuning/sym_model/lsa.cc) 搜索到 `ceil(32 / GPU)`，取预计时间不超过上限配置 102.5% 的首个候选。AG 用 [lsa_a2a.cc](https://github.com/NVIDIA/nccl/blob/12df1a11afad322be5a204a2db890161cbf8131d/src/tuning/sym_model/lsa_a2a.cc)，RS 用 [lsa_base.cc](https://github.com/NVIDIA/nccl/blob/12df1a11afad322be5a204a2db890161cbf8131d/src/tuning/sym_model/lsa_base.cc)。[sym_model.cc](https://github.com/NVIDIA/nccl/blob/12df1a11afad322be5a204a2db890161cbf8131d/src/tuning/sym_model.cc#L94-L95) 固定 16 个 warp。原版 `NCCL_SYM_CTAS` 已可全进程覆盖 CTA 数，无法逐图设置任意 warp 数。
- 每个 CTA 落到不同 SM 时，CTA 数等于通信占用的 SM 数。硬件可共驻，补丁在入口屏障后读取每个 CTA 的 SM ID，汇总不同 ID 的数量。该值只说明当时的落点，不证明独占或全程驻留。
- 表中限制了算法。自由选核时还可能走 ST、TMA 或 CE。例如[仓库已有的 4 卡 1024 MiB 结果](../../../../documents/gb200/03-nccl-symmetric-nvls-kernel.md#L529)在禁用 TMA 和 CE 时选到 14 CTA 的 ST。小消息也会改变模型的选择，例如 8 卡 1 MiB RS 选 2 CTA。

## 构建与预览

从 Bridge 根目录运行。使用 152 SM GB200、CUDA Toolkit、支持对称内存池注册的 PyTorch 2.13 环境、TE 2.21 和带 GPU metrics 权限的 Nsight Systems。所有 GPU 在同一个支持 NVLS 的域中，跨节点需 IMEX。测量时使用专用卡，按可见 GPU 的 UUID 锁到 1800 MHz，退出执行 `--reset-gpu-clocks`，不会恢复自定义锁频。

```bash
d=examples/scale-down/06-motivation/01-ag-rs-influence-on-comp
bash install/install-nccl-2.32.3-sym-cta-warp.sh --arch sm_100
bash "$d/run_gb200.sh" --gpu 8 --nnode 2 --dry-run
```

[安装脚本](../../../../install/install-nccl-2.32.3-sym-cta-warp.sh)在单独目录 `nccl/nccl-2.32.3-sym-cta-warp` 检查固定提交和[完整补丁](../../../../install/patches/nccl-2.32.3-sym-cta-warp.patch)，调用现有安装脚本构建并检查版本、导出符号。可用 `--dest DIR` 指定独立源码树，`--patch-only` 只应用并复核源码，`--check-only` 验证已有构建。运行时可用 `NCCL_SWEEP_LIB` 指定完整的 `build/lib/libnccl.so.2` 路径。进程核对实际加载的库和版本，跨节点核对库的 SHA256。无需 MCore、persistent 补丁或额外的 Python 扩展。

## 实测

先用下面的短命令检查启动、结果正确性、Nsys 采样和计算覆盖。每组默认 8192 MiB，表示 AG 完整输出或 RS 完整输入，分片为其 1/DP。AG 与 RS 缓冲区独立。

```bash
bash "$d/run_gb200.sh" --gpu 4 --variant gemm --warps 16,8,1 --kernels 3 --groups 1

# 各节点分别执行对应规模的一行。示例每节点 4 卡
bash "$d/run_gb200.sh" --gpu 4
bash "$d/run_gb200.sh" --gpu 8  --nnode 2
bash "$d/run_gb200.sh" --gpu 16 --nnode 4
bash "$d/run_gb200.sh" --gpu 32 --nnode 8
bash "$d/run_gb200.sh" --gpu 64 --nnode 16
```

多节点设置相同的 `MASTER_ADDR`、`MASTER_PORT`、共享的 `--results-root` 和各自的 `NODE_RANK`（从 0 开始，也可由 DLC 的 `RANK` 给出）。每节点可见卡数等于总卡数除以节点数。复用项目的时间戳和启动前后屏障，结果文件系统应支持硬链接。每轮使用新目录。默认目录为 `results/scale-down/06-motivation/01-ag-rs-influence-on-comp/dp<GPU>-<RUN_TIME>/<variant>/node<N>`。node0 采集所有本节点 GPU，其他节点也保存 rank JSON、命令和日志。

### 选择扫描点

默认 `--cta model` 按 NCCL 2.32.3 为 AG 和 RS 分别选择的 CTA 数进行扫描。每个方向先用原版模型选择布局并校验 CTA 数与 16 warp，再固定该方向 CTA 数，逐次降到每 CTA 1 个 warp。以 8192 MiB 为例，4 卡 AG 固定 4 CTA（每卡 64、60、…、4 warp），RS 固定 6 CTA（96、90、…、6 warp）。8 卡 AG、RS 分别固定 2、4 CTA。

- 预览根据上表给出预期值。整 MiB 输入中，1 MiB 时 RS 的预期 CTA 数与 AG 相同。实际选核或模型布局不匹配时停止。无需重编已有的 `2.32.3-sym-cta-warp`。
- 每个算子单独启动一组进程。默认 1 个独跑配置、16 个 AG 配置、16 个 RS 配置，共 33 张图。每张图 `--warmup 2 --groups 2 --kernels 10 --metric 100000`。独跑和并跑使用同一批计算输入。AG 和 RS 分开测，可用 `--op ag` 或 `--op rs` 单测。
- `--cta` 也接受逗号分隔的 1–64，`--ag-cta` 和 `--rs-cta` 可覆盖各方向。与 `--warps` 指定的每 CTA 1–32 个 warp 取笛卡尔积。相同布局只测一次。除非指定 `--no-model`，自定义扫描仍额外包含原版模型对照点。

```bash
# 只测敏感 GEMM 与 GPU 0 被动模式的组合
bash "$d/run_gb200.sh" --gpu 4 --variant gemm_sensitive_recv_only

# 只测 FC2 权重梯度，正常组和 GPU 0 被动组分别运行
bash "$d/run_gb200.sh" --gpu 4 --variant gemm_dw
bash "$d/run_gb200.sh" --gpu 4 --variant gemm_dw_recv_only

# 快速检查 Q copy 和 SwiGLU。每条命令生成一份包含独跑、AG 和 RS 的报告
bash "$d/run_gb200.sh" --gpu 4 --variant q_copy --warps 16,8,1 --kernels 3 --groups 1
bash "$d/run_gb200.sh" --gpu 4 --variant swiglu --warps 16,8,1 --kernels 3 --groups 1
bash "$d/run_gb200.sh" --gpu 4 --variant swiglu_bwd_recv_only --warps 16,8,1 --kernels 3 --groups 1

# 严格逐个计算，另存一批
bash "$d/run_gb200.sh" --gpu 8 --nnode 2 --one-by-one

# 恢复旧的单 CTA 扫描和显式事件，保留模型对照
bash "$d/run_gb200.sh" --gpu 8 --nnode 2 --one-by-one --cta 1 \
    --warps 32,30,28,26,24,22,20,18,16,14,12,10,8,6,4,2
```

### 十一种计算配置，各测正常和 GPU 0 被动两组

沿用 [04/02 的训练对照](../../04-motivation/02-comm-influence-on-kernels/README.md)，按 [Qwen3.5-27B 配方](../../../../src/megatron/bridge/recipes/qwen/gb200/qwen35.py#L493) 的全注意力层设置 BF16、序列长度 4096、MBS 1、TP 1、CP 1。默认 `--variant all` 依次运行下表每行的两组，每个规模由 node0 采集 22 份 Nsys 报告，默认共 726 张 CUDA Graph。传 `--variant` 加表中任一名称可以单测。两组都在 GPU 0 上执行相同计算，`_recv_only` 组的全局 rank 0 不启动通信 kernel，其他 GPU 继续计算和通信。

| 计算 | 正常 | GPU 0 被动 | SM margin |
|---|---|---|---|
| FC2 dX，4096 × 17408 × 5120 | `gemm` | `gemm_recv_only` | 无 |
| FC2 dW，5120 × 17408 × 4096 | `gemm_dw` | `gemm_dw_recv_only` | 无 |
| O dX，4096 × 6144 × 5120 | `gemm_sensitive` | `gemm_sensitive_recv_only` | 无 |
| 同 O dX | `gemm_sensitive_margin` | `gemm_sensitive_margin_recv_only` | 两组都设置 `NVTE_EXT_MARGIN_SM`，可用 `--gemm-margin N` 覆盖 |
| Q RMSNorm，98304 × 256 | `rmsnorm` | `rmsnorm_recv_only` | 最大通信 CTA 数 |
| 主干 RMSNorm，4096 × 5120 | `rmsnorm_hidden` | `rmsnorm_hidden_recv_only` | 最大通信 CTA 数 |
| Q copy，4096 × 6144 | `q_copy` | `q_copy_recv_only` | 无 |
| 注意力输出门控，4096 × 6144 | `attn_gate` | `attn_gate_recv_only` | 无 |
| 残差加法，4096 × 5120 | `residual_add` | `residual_add_recv_only` | 无 |
| SwiGLU 前向，4096 × 34816 → 4096 × 17408 | `swiglu` | `swiglu_recv_only` | 无 |
| SwiGLU 反向，输出 4096 × 34816 | `swiglu_bwd` | `swiglu_bwd_recv_only` | 无 |

GEMM 形状按 M × N × K 列出。FC2 dW 用 BF16 输入 `X[4096, 17408]` 和 `dY[4096, 5120]`，调用 TE `general_gemm(X, dY, layout="NT", grad=True, accumulate=False)`，直接写入 BF16 的 `dW[5120, 17408]`。每次用 FP32 计算 `dY.T @ X` 的左上角 8 × 8 作为校验参考。dW 和 dX 各自连续执行同一种 GEMM，各用本组独跑作基线。

Q RMSNorm 逐头归一化，主干 RMSNorm 按每个 token 的完整隐状态归一化。两种形状都使用 TE BF16 前向、zero-centered gamma 和 1e−6 的 epsilon。比较长尾时，在同一通信方向、CTA 和 warp 配置下分别查看 `last_sm_evaluable`、`last_sm_tails` 和 `span_slowdown_pct`。新形状的长尾是否减轻需要实测。

默认 margin 固定为本次两个方向中最大的 CTA 数，包含模型对照。8 卡默认预留 4，带 margin 的 GEMM 请求 148 SM。cuBLASLt 的目标是选核提示。普通 GEMM 清除外部 margin。RMSNorm 前反向 margin 分别设置，前向直接传入 TE，未执行反向。每组采集自己的独跑。独立算子没有 FSDP3 训练层边界，层间强同步不适用。

**敏感 GEMM 在同一 GPU 0 模式内共用无 margin 的 O dX 独跑基线。** 正常组用 `gemm_sensitive`，被动组用 `gemm_sensitive_recv_only`。带 margin 组的独跑、AG、RS 都与对应基线比较，包含 margin 改变选核带来的独跑代价。其他变体各用自己的独跑。只打包正常组的两份 O dX 报告时传 `--variant gemm_sensitive gemm_sensitive_margin`。如果只有 margin 报告，保留绝对时间和带宽，提示缺少基线，减速字段留空。回放表和汇总表的 `baseline_variant` 标明所需基线。

### Q copy 和逐元素计算

下列序号取自 [03/03 的 GB200 训练实验](../../03-motivation/02-fsdp3-influence-on-training/03-qwen-27b/README.md)中全注意力层的执行顺序。依据模型配置、源码以及 DP8 训练报告 `dp8-cta1-00-261223-150350` 的 kernel 名称和几何推断算子位置。这里单独复现每次调用，未串联前后层。

- **Q copy（F3）** 对应 MCore `SelfAttention.get_query_key_value_tensors` 在 Q RMSNorm 前的 `reshape`。24 个 Q 头分 4 组，头宽 256。每组按 Q、gate、K、V 排列，列宽依次为 1536、1536、256、256。从 `[4096, 1, 4, 3584]` 取每组前 1536 列，保留 3584 的组间步长，用 `copy_` 写到连续的 `[4096, 1, 24, 256]`，每次读写各 48 MiB。只计跨步复制，投影和 RMSNorm 均在计时范围外。
- **注意力输出门控（F12）** 使用已连续的 gate 和注意力输出，按 `x * sigmoid(gate.float())` 计算后转回 BF16。**残差加法（F14、F19）** 对两个连续的隐藏状态执行 BF16 加法，配方无 bias，dropout 为 0。
- **SwiGLU（F17、B3）** 沿用 MCore `fusions/fused_bias_swiglu.py` 的无偏置表达式。FC1 连续输出沿末维平分为 gate 和 up，前向计算 `SiLU(gate) * up`。反向另读 `dY[4096, 17408]`，按 gate、up 顺序拼回两半输入梯度。计时不包含 FC1、FC2 的 GEMM。

门控和 SwiGLU 用 PyTorch Inductor 编译，需环境提供 Triton。编译预热在外层 CUDA Graph 捕获前完成，关闭 Inductor 内层图。每次计算有独立的输入和预分配输出，各扫描点复用同一批缓冲区。抽查前 8 个 token 的全部列，复制和加法要求精确相等，门控与 SwiGLU 对照 FP32 参考值。分析按 Nsys 的完整 kernel 名称检查 ATen 复制、加法和 Triton 融合算子。每次计算必须只有一个计算 kernel，拆成多次启动会导致分析失败。

短算子可能没有完整的 NVLink 采样区间。若 `kernels.csv` 中出现 `no_sample`，可为整批指定 `--metric 200000` 重新采集，保持同一批次的采样频率一致。新增算子需要重新采集。若最新的 4 卡批次只测了 Q copy，可用 `bash "$d/simplify.sh" --gpu 4 --variant q_copy --summary-only` 分析。选择更早的批次时，将 `--gpu 4` 替换为 `--run` 加实际批次目录名。

### 计算之间的依赖

两种模式都在同一条计算流上按顺序捕获，首个计算都等待通信 CTA 就绪。默认 `compute_sync=back_to_back` 直接连续提交相邻调用，保留 CUDA 和 TE 本身的依赖。没有新开计算流，也不保证 kernel 一定并发。Nsight Systems 若记录到相邻执行区间交叠，分析保留该现象并量化交叠时间。

`--one-by-one` 设置 `compute_sync=external_event`，在每对相邻计算间插入显式 CUDA Graph event record/wait 节点。默认每组 10 次计算有 9 个这样的边界。若实际 trace 出现相邻计算交叠，分析报错。旧报告没有 `compute_sync` 字段，按当时的显式事件模式读取。不同同步模式分别分析，禁止混用独跑基线。

### 通信先启动的条件

1. 全员建立专用 NCCL 通信器和对称内存池。在 CUDA Graph 里分出高优先级通信流和计算流。补丁通过 `ncclAllGatherConfig`、`ncclReduceScatterConfig` 强制 STMC / LDMC。模型对照保留原选择，其余点在调度器划分数据前覆盖网格和线程数。没有 pause、CE、常驻轮询或队列。NCCL 内部 `plan->persistent` 是原版 CUDA Graph 捕获标志。
2. 每个通信 CTA 通过原有入口屏障后写一次就绪字，携带 warp 数和 SM ID。计算分支用 CUDA stream batch memory wait 等齐这些字才执行第一个算子。两种计算模式都在整组末尾才等待通信完成。普通 stream event 放在集合通信后会等待整个 kernel 结束，原版 `launchCompletionEvent` 也可能延迟放行。就绪通知和 1024 线程 launch bounds 可能影响编译和开销，因此模型对照表示**同一补丁上的原版布局**，不代表原版库的性能。
3. 每次回放使用图外 Gloo 屏障，在全员排空后清零就绪字，确认各卡清零完成再回放。设备端内存等待对调度器隐藏了依赖，存在无法并发推进的风险。默认每次回放有 120 秒的 SIGALRM 保护，`--replay-timeout 0` 可关闭。预热逐配置校验完整通信输出和计算抽样，正式采集前重置结果，采集后再次检查。每次检查实际 CTA 就绪字。
4. 被动组的 rank 0 保留完整映射，不启动通信 kernel，也不参与设备屏障。其余 rank 使用相同的 multicast 地址，屏障只计主动 rank。rank 1 在各 CTA 开始时单向通知 rank 0。AG 在所有卡上缺少第 0 片，验证为 −1。RS 的主动卡仍从全部输入归约，rank 0 结果保持 −1。**RS 的 GPU 0 会由硬件发出 TX Responses**。这一组用于观察本地没有通信 kernel 时的干扰，结果不具备完整集合通信语义。

## 自动检查与下载

`run_gb200.sh` 只采集 Nsys 报告并校验回放和数值结果。逐 kernel 的通信覆盖、带宽与减速统计在采集结束后由 `plot.py` 计算。已有报告可重新分析。测量新布局、连续提交或新增的被动组需要重新采集。在服务器的 Bridge 根目录执行以下命令。

```bash
d=examples/scale-down/06-motivation/01-ag-rs-influence-on-comp

# 可选，检查 4 卡和 8 卡的最新批次，列出文件问题，不写 ZIP
bash "$d/simplify.sh" --gpu 4 8 --check-only

# 只下载统计结果时，在服务器先分析
bash "$d/simplify.sh" --gpu 4 8 --summary-only

# 需要本地复查时间线，或服务器不方便分析时，改用原始包
bash "$d/simplify.sh" --gpu 4 8
```

后两条按需选一条。下载末行 `Download` 给出的 ZIP。默认保存在 `results/scale-down/06-motivation/01-ag-rs-influence-on-comp/`，可用 `--results-root DIR` 切换扫描目录，用 `-o FILE.zip` 指定新文件。原始报告保留在服务器。

| 方式 | ZIP 内容 | 运行条件 |
|---|---|---|
| `--summary-only` | `analysis/` 下的 `sm_active.csv`、`sm_tails.csv`、`kernels.csv`、`replays.csv`、`summary.csv`，已安装 Matplotlib 时额外包含 PNG 和 SVG | 服务器可执行匹配版本的 `nsys export`，可通过 `NSYS_BIN` 或 `--nsys-bin` 指定。无需下载 `.nsys-rep` |
| 默认 | 每个变体的 node0 原始 `.nsys-rep`，完整新批次每个规模 22 份 | 打包无需 Nsys，解压后可将整个目录传给 `plot.py` |

两种 ZIP 都包含 `manifest.json`、node0 的全部 `rank*.json` 和存在的 `command.txt`、`benchmark.log`。小包可离线重算 SM Active 长尾。重新检查 CUDA 时间线或修改 NVLink 带宽筛选规则仍需服务器上的原始报告。

不传 `--gpu` 时扫描所有已找到的规模，按目录名中的时间戳为每个规模选择最新一批。传 `--gpu 4 8` 则要求这两个规模都存在。新批次的 rank JSON 记录 `suite_variants`，默认检查全部 22 份报告，兼容旧版 5、6、10 和 12 组批次。单组测量可用 `--variant gemm_dw` 等指定。若最新批次未完成、报告缺失或为空、rank 信息不完整或同规模的扫描配置不一致，脚本报错并停止，不会回退到旧批次。可用 `--run dp4-20261230-120000 dp8-20261230-130000` 明确选择目录，时间戳换为实际值。

`--check-only` 检查目录、报告文件和运行元数据，不解析时间线。小包始终从选中的原始报告重新分析，不复用旧 CSV。若某个扫描点完全没有合格的计时样本，脚本保留带 SM 采样的诊断 ZIP，在清单中记为 `timing_status=incomplete`，打印 `Download` 后返回 1。导出失败或元数据、几何、计数器等硬错误仍停止打包。

## 用 SM Active 检查每个计算的尾部

已有 Nsys 报告时，在服务器更新脚本并重新运行 `bash "$d/simplify.sh" --gpu 4 8 --summary-only` 即可。旧 ZIP 缺少逐点数据，不能从时长反推出 SM Active。

1. 查看 `sm_tails.csv`，筛选 `is_last=True` 可定位每组最后一个计算。再筛选 `rank=0` 可和原有性能曲线对应。每个已采集 rank 的每次回放都保留所有计算，包括独跑、被动模式、被带宽筛选剔除的计算和没有后继的最后一个。只覆盖 node0 报告内的 GPU。
2. 用 `world,variant,compute_sync,op,ctas,warps,repeat,rank,gpu_id` 关联 `sm_active.csv`。每行是一次回放计算窗口内或跨越窗口边界的原始 SM Active 采样，保留 `start_ns`、`end_ns` 和 `sm_active_pct`。区间按相邻时间戳计算。与多个计算相交时，`indices` 列出全部序号，例如 `9|10`，只保存一行。只有完全落在单个计算里的区间才填写 `index`，并标记 `scope=exclusive`。跨边界、混合、空隙、异常和缺采样的区间保留供复查。
3. 在每个计算内，以独享采样区间的前一半（向下取整，至少两个）的 SM Active 中位数作参考。从最后一个完整区间向前查找连续低值，默认要求至少两个区间均不超过参考值的 50%，且低值段之前至少保留两个区间。中间下降后回升不算末尾长尾。默认 100 kHz 下一个区间约 10 µs，短 RMSNorm 可能没有足够的完整区间。

| `sm_tail_status` | 含义 |
|---|---|
| `detected` | 检测到持续下降。`sm_tail_start_ns`、`sm_tail_end_ns`、`sm_tail_us`、`sm_tail_mean_pct` 记录实测低值段的边界、时长和按时间加权的平均 SM Active。没有把最后一个完整采样到 kernel 结束的未观测部分加进去。 |
| `short_dip` / `not_detected` | 末尾低值持续时间未达到样本数要求，或未观测到末尾低值。可查看 `sm_low_samples` 和 `sm_low_us`。 |
| `overlap` | 后继计算已经启动，可能遮住当前计算的尾部。记录可见部分的低值段，不给出完整长尾时长。`sm_end_masked` 单独标出这类交叠，即使样本不足也保留。 |
| `insufficient` / `gap` / `no_reference` | 完整样本不足、采样不连续或无有效的正参考值。无法判断。 |

SM Active 反映整张 GPU 的活动，仍包括并发通信。该判据识别低活跃度尾段的候选，无法仅凭它确定剩余 CTA 数或根因。尾部诊断与 NVLink 覆盖验收独立，不从原始耗时或主图中扣除尾部。rank 0 的 `replays.csv` 给出 `last_sm_tail_status` 和 `last_sm_tail_us`，`summary.csv` 给出 `last_sm_tails`、`last_sm_evaluable` 和只对检出样本计算的 `last_sm_tail_median_us`。无法判断时不计为零时长。

只需下载新的小包即可在本地修改规则。下面将最低连续区间数改为 1，以查看单个完整采样的短暂下降。输出为新的逐 kernel 表，保留原 ZIP。两个参数也可直接用于 `plot.py` 或 `simplify.sh --summary-only`。

```bash
uv run --no-sync python "$d/sm_tail.py" "$ZIP" -o sm-tails-rechecked.csv \
    --sm-tail-ratio 0.5 --sm-tail-min-samples 1
```

## 画图和验收

把各算子的 `node0` 目录连同其中的 `.nsys-rep`、全部 `rank*.json` 一起带回本地。用 `NSYS_BIN` 指定匹配的 Nsight Systems CLI。也可直接传带同目录 JSON 的 SQLite 文件。不同卡数的批次可在同一条命令中传入。

```bash
base=results/scale-down/06-motivation/01-ag-rs-influence-on-comp
uv run --no-sync python "$d/plot.py" "$base/dp8-<RUN_TIME>" -o "$base/analysis"
```

将示例中的 `<RUN_TIME>` 换成本次时间戳。每个卡数、算子只选一个批次，同一卡数的扫描计划和库需一致。五张 CSV 均按 `variant` 区分正常组和被动组。两类图按 GEMM、RMSNorm 和 Pointwise 分面，Q copy 与逐元素计算放在 Pointwise 中。同一计算配置使用同色同形标记，实线实心表示正常组，虚线空心表示 GPU 0 被动组。

### 长尾与重叠的统计口径

- **连续提交**的主图使用同一次回放内相邻计算的启动间隔 `start[i+1] - start[i]`，衡量连续处理同形状算子的速度。最后一个计算没有后继，只参与原始时长、完整覆盖和整组统计。默认每次回放检查 10 个 kernel，有 9 个候选间隔。启动间隔包含调度空隙，不能解读为独立 kernel 的执行时长。
- **逐个等待**或每组只有一个 kernel 时，主图使用单个计算的 `end - start`，不计事件间隙。无论哪种模式，先在每次回放内取有效样本中位数，再对回放取中位数。独跑匹配相同回放序号和组内位置。减速为并跑时间中位数除以匹配的独跑时间中位数再减一。
- 用 NVTX 和 CUDA graph launch 关联回放。核对所有采集 rank 的设备、算法、网格、线程数、计算顺序和选核。统计全局 rank 0。正常组要求本卡通信覆盖**整个原始计算 kernel**，包括与后继交叠的尾部。被动组使用同报告 rank 1 的通信时间窗，只有一张本地卡时依靠就绪通知和流量。启动间隔延伸到通信结束之后也不入选。
- 每个 kernel 至少有一个完整采样，AG 取 RX Requests，RS 取 TX Responses，字节除以实际 ns 得 GB/s。每个完整区间的速率须严格大于 `--min-gbps`（默认 0）。`plot.py` 和 `simplify.sh --summary-only` 都支持此阈值。被动组检查反方向主动流量不超过 10 GB/s。连续模式的主图带宽只取完整落在当前计算开始至 `min(当前结束, 下次开始)` 内的区间，避免交叠区间重复计数和空隙影响。采样无法证明采样间隙中的流量。
- 不按计算耗时删除慢样本。原始记录、最后一个计算及未通过验收的原因均保留。完整组的 `span_slowdown_pct` 明显高于主图 `slowdown_pct` 时，可结合最后一个计算、间隙和交叠量检查长尾对整组的影响。不能仅凭时间线确定长尾成因。

| 输出 | 读法 |
|---|---|
| `kernels.csv` | `compute_us` 是原始时长，`reason` 是完整 kernel 的去留。另记与后继的间隔、重叠、空隙，主图使用 `timing_us`、`timing_gbps`、`timing_reason`。 |
| `replays.csv` | 逐次回放的首个开始至末个结束跨度、平均每次计算开销、最后一个 kernel 时长、相邻间隙和交叠总量。 |
| `summary.csv` | `timing` 标记主图计时口径。`kept/total` 是原始 kernel 数，`timing_kept/timing_total` 是主图样本数。另报合格 kernel 的中位数、P95、最大值，以及所有 kernel 和计时样本均合格的回放数、整组摊销耗时和减速。 |
| `bandwidth-slowdown.png/.svg` | 横轴为 rank 0 实测 NVLink 带宽，纵轴为相对独跑的耗时变化，两轴均为线性。圆圈标记模型布局，每条线保持 CTA 数不变。 |
| `warps-bandwidth.png/.svg` | 每个主动 GPU 的总 warp 数与 rank 0 实测带宽。 |

某点完全缺测时，`plot.py` 先写表和图再返回非零。关联、几何、采样连续性等硬错误会停止分析。
