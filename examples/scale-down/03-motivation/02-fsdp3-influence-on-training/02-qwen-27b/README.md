# Qwen3.5-27B 八层 FSDP3 通信实验

在本目录执行。按仓库 [安装文档](../../../../../install/README-nccl-2.32.3-persistent-multimem-ag-rs.md) 准备匹配 GPU 架构的 persistent NCCL 和 Megatron-LM。需要 nsys 和 GPU metrics 权限。整个 DP 组须处于支持 multimem 的同一个 NVLink/LSA 域。

## 启动

可通过 `NSYS_BIN` 指定 Nsight Systems。未设置时，脚本先在当前工作目录、再在仓库根目录查找可执行的 `NsightSystems-2026.6.1/bin/nsys`，两处都不可用时使用 `PATH` 中的 `nsys`。

`--gpu` 和 `--gpus` 都指定总 GPU 数。`--nnode` 和 `--nnodes` 都指定节点数，优先于环境变量 `NNODES`，均未设置时默认 1。总 GPU 数必须能被节点数整除。脚本将商作为每节点进程数，并检查本机可见 GPU 数与其一致。

H20 每节点用 4 卡时，如果有 8 卡可见，脚本按 `CUDA_VISIBLE_DEVICES` 的顺序选前 4 张，未设置时选 `0,1,2,3`。若已限定 4 张卡（例如 `4,5,6,7`），则原样保留。训练和 Nsys 只使用选中的卡。其他需要指定子集的情况请先设置 `CUDA_VISIBLE_DEVICES`。

`--cta` 为每方向 CTA 数，默认 1。串行共用一组 CTA，并行分两组。每个节点启动一次脚本。加 `--dry-run` 可预览每项命令和日志路径，仍需 nvidia-smi。加 `--help` 查看参数。

除 H800 的 `--matched` 外，GB200、H20 和 H800 的 FSDP3 测试清除前向 margin（`NVTE_FWD_LAYERNORM_SM_MARGIN`），仅按通信模式设置 RMSNorm 反向 margin（`NVTE_BWD_LAYERNORM_SM_MARGIN`）。no-overlap 清除反向 margin，串行预留 `--cta` 个 SM，并行预留 `2 × --cta` 个 SM。pause 不改变预留数量。可在各 case 的 `command.txt` 中核对。

### H800 单节点 8 卡同设备对照

运行 `bash run_h800.sh --matched --gpu 8 --dry-run` 预览。Slurm 使用 `ce_h800.sbatch` 的 `build-qwen` 和 `profile-qwen 8 matched`，两阶段使用同一独立检出。MCore 需支持独立前向 CTA 和 pause（已核对 b5c7b6db8）。同一个 GPU 作业依次运行 [21 例](matched_h800.sh)，每例检查 GPU UUID 列表，按计划顺序保存日志和 Nsys。重试整组，保留失败批次。

固定 8 层全注意力、kv_channels 128、BF16、序列 4096、MBS 1、GBS 32、full_iteration CUDA Graph、comm-first 和逐层 strong sync。图内通信先记录启动事件，计算流等待该事件。串行指 AG 与 RS 复用 CTA，两者仍可与计算重叠。前向 AG 和 RS 均不限速，只有反向混合批次的 AG 扫描 SM cycles。

| 反向方式 | 前向 AG CTA | RMSNorm 前向 / 反向 margin | TE GEMM margin | 反向 AG pause |
|---|---:|---:|---:|---|
| 串行 2 CTA | 2 | 2 / 2 | 2 | 0 |
| 并行 1+1 | 2 | 2 / 2 | 2 | 0、3072、4096、5120、5632、6144、6656、7168、8192 |
| 串行 2 CTA，额外预留 2 SM | 2 | 2 / 4 | 4 | 0 |
| 并行 2+2 | 2 | 2 / 4 | 4 | 0、6144、8960、10240、11264、11776、12288、13312、14336 |
| 串行 1 CTA，独立参考 | 1 | 1 / 1 | 1 | 0 |

按相同 margin 配对。1+1 与串行 2 的峰值通信 CTA 相同，每路宽度不同。2+2 与串行 2 的每路宽度相同。串行 1 的前向宽度也改变，需单列。核对每例 10 步 loss、跳步、NaN、实际 grid 和图回放，按各卡每个微批次反向第 2–7 层统计通信、计算跨度、层周期及 NVLink 分向带宽。整步采用第 5、6、7、10 步中位数。每档只跑一次，层窗口不当作独立训练重复。

单节点按可见 GPU 数选择一条执行。

```bash
bash run_h20.sh --gpu 4 --cta 1
bash run_h20.sh --gpu 8 --cta 2
bash run_gb200.sh --gpu 4 --cta 1
```

GB200 每节点 4 卡时，8/16/32/64 卡分别用 2/4/8/16 节点。各节点设置相同的 `MASTER_ADDR`（也可用 `DLC_MASTER_ADDR`，指向节点 0），`NODE_RANK`（也可用节点编号 `RANK`）从 0 开始且每节点不同。必要时指定可跨节点通信的 GLOO_SOCKET_IFNAME。每轮使用新的共享结果目录。

```bash
bash run_gb200.sh --gpu 8 --nnode 2
bash run_gb200.sh --gpu 16 --nnode 4
bash run_gb200.sh --gpus 32 --nnodes 8
bash run_gb200.sh --gpu 64 --nnode 16 --cta 1
```

默认仅 node0 采集 Nsys。排查跨节点长尾时，在所有节点传入相同的 `--nsys all`。例如在 16 个 GB200 节点上分别运行以下命令，每节点 4 张卡，仅执行串行无暂停 case。

```bash
bash run_gb200.sh --gpu 64 --nnode 16 --cta 1 --case 1 --nsys all
```

每个节点生成一份包含本机 4 个 rank 的报告，原始 case 目录按节点保存报告。`-simplify` 始终只复制 node0 的文件。需要多个节点时请打包原始 case 目录。各节点报告有各自的时间轴，跨节点分析时应按同一次 collective 对齐。

多节点运行沿用同一个 `MASTER_PORT`。所有节点必须能读写同一个支持硬链接的共享结果目录。第一组会等时间戳同步进程全部退出。每组启动前，节点 0 核对各节点的 case 顺序和启动命令准备结果。每组结束后，节点 0 收齐退出码并确认全部成功才放行下一组。任一节点失败则全组停止后续实验，已启动的训练进程仍按原有机制退出。

排查时查看本轮结果目录下的 `.sync/<序号>-before/` 和 `.sync/<序号>-after/`。序号从 1 开始，按实际执行顺序编号。`node<N>/status` 第一列为退出码，`decision` 记录放行结果或停止原因。

每次同步默认最多等待 1800 秒，可用 `FSDP3_SYNC_TIMEOUT_SECONDS` 调整。该时间只限制节点间等待，不限制训练时长。超时或遇到重复节点记录时停止，重试请使用新的运行时间戳或结果目录。

## 固定实验

默认 `--case all` 顺序执行五组，每组训练 10 步。只跑第 4 组可用 `bash run_gb200.sh --gpu 16 --nnode 4 --cta 1 --case 4`。4 卡支持每方向 1/2/4 CTA，8 卡支持 1/2 CTA，16/32/64 卡支持 1 CTA。

本目录的 FSDP3 实验默认开启 full-iteration CUDA Graph 和逐层强同步（`--fsdp3-strong-sync`），包括 00 和 pause 扫描。需使用包含 [95990a7f5](https://github.com/BochunZhang/Megatron-LM-Scale-Down/commit/95990a7f5c7765d90acfdf58b1699f13ce26452e) 的 Megatron-LM 实验分支，所有 GPU 须位于同一个 DP 组。所有节点传相同选项。

每个 microbatch 的每层前向和反向开始时，计算流通过 CUDA Event 等待已提交的 FSDP 预取、通信和梯度累加工作，再异步执行 4 字节 NCCL All-Reduce。计算流等待 NCCL 完成事件，随后本层计算和通信才能执行。同步不需要 CPU 逐层等待。预取仍归入发起它的那一层。00 保留通信和梯度累加完成后的等待。

```bash
# 00、01、02 均使用整步图和逐层强同步
bash run_gb200_no_overlap.sh --gpu 4 --compare
# 保留整步图，取消逐层同步
bash run_gb200_no_overlap.sh --gpu 4 --compare --no-fsdp3-strong-sync
# 保留逐层同步和整步图，关闭通信启动等待（00 仍等待完成）
bash run_gb200_no_overlap.sh --gpu 4 --compare --no-launch-comm-first
```

01–05 默认开启 `--launch-comm-first`、逐层强同步和整步 CUDA Graph。请用更新后的 V4 补丁在干净源码上重新编译 NCCL，并配套使用支持 `ncclMultimemPlanRecordFirst` 的 Megatron-LM。捕获时通过 programmatic event 让计算等待 persistent grid 的全部 CTA 启动，通信完成依赖仍由原有事件维护。00 保留完整等待。分析时排除同步 All-Reduce 的时间，并核对图回放。强同步会减少跨层重叠，整步耗时仅用于相同同步配置间的比较。

固定 8 层 full attention、BF16 训练与梯度通信、TP/CP/EP=1、序列 4096、MBS=1、GBS=4×DP，每步每卡 4 个 microbatch。H20 覆盖 kv_channels=128，GB200 继承模型配置，跨平台比较前核对 config.yaml。

| Case | 调度 | AG cycles | RS cycles |
| --- | --- | ---: | ---: |
| 1 | serial | 0 | 0 |
| 2 | overlap | 0 | 0 |
| 3 | overlap + AG pause | A | 0 |
| 4 | serial + AG/RS pause | A | R |
| 5 | overlap + AG/RS pause | A | R |

固定实验按整个 FSDP 通信组的 GPU 数（`--gpu`）和每方向 CTA 数（`--cta`）选择暂停周期，单位为 SM cycles。串行和 overlap 使用同一行，后者的两组 CTA 分别计数。例如 8 卡、每方向 2 CTA 时，Case 3 使用 14336/0，Case 4 和 5 均使用 14336/7168。自定义扫描沿用命令行指定的值。

| GPU | 每方向 CTA | A | R |
| ---: | ---: | ---: | ---: |
| 4 | 1 | 3328 | 1664 |
| 4 | 2 | 7168 | 3584 |
| 4 | 4 | 15616 | 7808 |
| 8 | 1 | 6144 | 3072 |
| 8 | 2 | 14336 | 7168 |
| 16 | 1 | 3072 | 1536 |
| 32 | 1 | 7168 | 3584 |
| 64 | 1 | 16384 | 8192 |

4/8 卡参考以往 H800 对应 CTA 数的参数，16/32/64 卡参考 [GB200 微基准](../../../../gb200/nvls-collective-gemm-background/README.md)。16 卡历史配置是 1+2 CTA，本实验为 1+1。RS 暂取 AG 的一半，作为首轮实验起点。

在 V4 persistent 主循环里，AG 每个 warp 每发完一组 8 次 STMC store、RS 每完成 8 次 LDMC load，分别通过 clock64 忙等指定周期。0 关闭该方向的等待。周期随 SM 时钟换算，不能将其当成整个 collective 的固定延时。

## H20 和 H800 多档 pause 扫描

在 H20 或 H800 单节点上运行，4 卡支持每方向 1/2/4 CTA，8 卡支持 1/2 CTA。普通入口保留五个固定 case，扫描入口只跑 Case 3、4、5，默认共 15 组。用 `--case 3`、`--case 4` 或 `--case 5` 可只扫其中一种模式。自定义列表与 GB200 扫描入口相同，不追加零暂停基线。

```bash
bash run_h20.sh --gpu 4 --cta 1
bash run_h20_pause.sh --gpu 4 --cta 1
bash run_h20_pause.sh --gpu 8 --cta 2 --case 5 --dry-run
bash run_h800_pause.sh --gpu 4 --cta 1
bash run_h800_pause.sh --gpu 8 --cta 2 --case 5 --dry-run
```

AG 取对应 GPU/CTA 固定周期的 50%、75%、100%、125%、150%。Case 3 的 RS 为 0，Case 4 和 5 的 RS 为各档 AG 的一半。这些是待测的探索值，中心点沿用 H800 参考参数。

普通训练和扫描按设备写入 `results/scale-down/03-motivation/02-fsdp3-influence-on-training/<device>/`，其中 `<device>` 为 `h20` 或 `h800`。例如 4 卡、每方向 1 CTA 的下载目录分别为 `dp4-cta1-<时间戳>-simplify/` 和 `dp4-cta1-pause-<时间戳>-simplify/`，只收集各 case 的 node0 文件。

## GB200 多档 pause 扫描

每个节点使用与 `run_gb200.sh` 相同的参数。下列命令分别演示完整扫描、只跑 Case 3、预览命令。

```bash
bash run_gb200_pause.sh --gpu 16 --nnode 4 --cta 1
bash run_gb200_pause.sh --gpu 32 --nnode 8 --cta 1 --case 3
bash run_gb200_pause.sh --gpu 64 --nnode 16 --cta 1 --dry-run
```

每档 AG 周期 A 依次跑 Case 3（overlap，A/0）、4（serial，A/A÷2）、5（overlap，A/A÷2），默认共 15 组。可用 `--case 3`、`4`、`5` 单独选取 5 组。零暂停基线请用原入口的 Case 1 和 2。自定义列表沿用下节参数，只执行列出的 overlap 组合，不追加基线。

| GPU | 每方向 CTA | AG 扫描周期（SM cycles） |
| ---: | ---: | --- |
| 4 | 1 | 2048, 2560, 3072, 3328, 4096 |
| 4 | 2 | 2560, 3072, 4096, 6144, 7168 |
| 4 | 4 | 3072, 6144, 10240, 14336, 15616 |
| 8 | 1 | 2048, 3072, 4096, 5120, 6144 |
| 8 | 2 | 3072, 6144, 8192, 12288, 14336 |
| 16 | 1 | 1024, 2560, 3072, 4096, 5120 |
| 32 | 1 | 4096, 6144, 7168, 8192, 10240 |
| 64 | 1 | 8192, 14336, 16384, 18432, 22528 |

各档包含 [GB200 微基准的历史平衡点](../../../../gb200/nvls-collective-gemm-background/README.md#L163) 和原训练预设。4、8、16 卡历史 AG/RS CTA 分别为 4/6、2/4、1/2，与本实验不同。RS 取 AG 一半仅用于配对比较，训练最优点需要根据稳态步耗时判断。

扫描结果目录和报告名在 CTA 后追加 `-pause`。例如 `dp16-cta1-pause-261220-203456/` 对应下载目录 `dp16-cta1-pause-261220-203456-simplify/`。每个子目录名包含实际 AG 和 RS 周期。

## 自定义扫描

```bash
bash run_gb200.sh --gpu 16 --nnode 4 --cta 1 \
    --ag-pause-cycles 1024,3072,5120 \
    --both-pause-cycles 3072:512,3072:1536,5120:1536 \
    --results-root "$PWD/../../../../../results/scale-down/03-motivation/02-fsdp3-influence-on-training/gb200/trial02"
```

双向列表逐对指定 AG:RS。提供任一列表即替换全部预设扫描，省略的列表或 none 表示跳过该类，原入口保留两组基线。可用 0:512 加入仅 RS 暂停的对照。重复组合会在训练前报错。自定义列表不能与单个固定 case 混用。旧位置参数入口保留 Slurm 单点行为和 AG_PAUSE_CYCLES、RS_PAUSE_CYCLES 环境变量。固定组请使用具名参数并清除 FSDP3_SERIAL_ONLY。

## 日志与比较

具名参数入口默认在仓库根目录的 `results/scale-down/03-motivation/02-fsdp3-influence-on-training/<device>/` 下保存结果。设备目录为 `gb200`、`h20` 或 `h800`。`--results-root` 或 `RESULTS_ROOT` 可替换该父目录。多节点实跑由节点 0 同步时间戳（YYMMDD-HHMMSS），各节点应挂载同一共享目录。预览使用本地时钟，不创建文件。

以 GB200 16 卡为例，下载时只需选择 `-simplify` 目录。

```text
gb200/
├── dp16-cta1-261220-203456/
│   └── 04-serial-ag-rs-pause-ag3072-rs1536/<训练参数>/node<N>/
└── dp16-cta1-261220-203456-simplify/
    └── 04-serial-ag-rs-pause-ag3072-rs1536/node0/
        ├── *.nsys-rep
        ├── train.log
        ├── nvlink.config
        ├── run_info.txt
        ├── command.txt
        ├── launch.json
        └── config.yaml
```

节点 0 完成本次全部所选 case 后，脚本按上面的文件清单收集已有文件并打印下载路径。精简目录保留原始 Nsys 报告用于本地分析，排除 SQLite、未采集节点和 TensorBoard 等目录。完整目录保留各节点原始产物。若训练失败、报告或训练日志缺失，则不发布精简目录。H20 旧位置参数也生成精简目录，原有 H800 Slurm 作业沿用原归档流程。

各节点保存 train.log、command.txt、run_info.txt、launch.json 和训练配置。选中的节点采集第 7–8 步，保留 20 kHz NVLink 计数器和 nvlink.config。所有入口均关闭 Nsys 后处理，不生成 SQLite、CSV 等分析文件。启动前打印日志和报告路径。默认报告名示例：

```text
qwen35-27b-8L-full-bf16-fsdp3-persistent-GB200-gpu16-cta1-04-serial-ag-rs-pause-ag3072-rs1536-seq4096-mbs1-gbs64-node0-261220-203456.nsys-rep
```

1. 对比 2 和 3 的通信共同完成时间与计算等待时间，观察限制 AG 能否缩短通信。
2. 对比 3 和 5，在 AG 周期相同时观察增加 RS pause 的影响。对比 4 和 5，在两方向周期相同时观察 overlap 收益。结合 1 和 4 判断串行限速的代价。
3. 比较同期计算 kernel、通信暴露时间和稳定训练步耗时。混合 persistent kernel 总时长无法直接拆成独立 AG、RS 时长。验证 HBM 争用还需另采 DRAM 读写吞吐。

## DDP 中间层计算对照

在本目录运行 `bash run_gb200_ddp.sh --gpu 8 --nnode 2`（各节点设置 NODE_RANK 和 MASTER_ADDR）、`bash run_h20_ddp.sh --gpu 8` 或 `bash run_h800_ddp.sh --gpu 8`。支持 --dry-run 和 --results-root。每个 DP 只需一次，无需指定 CTA。下载目录为 `dpN-ddp-YYMMDD-HHMMSS-simplify/ddp/node0/`。

保持 8 层 full attention、BF16、序列 4096、MBS 1、每卡 4 个 microbatch 和 20 kHz NVLink 采样。DDP 使用分布式优化器，梯度在 backward 结束后归约，参数在 optimizer step 内同步 AG。DDP 使用 TE attention/MLP CUDA Graph，FSDP-3 默认使用整步图和逐层强同步。核对时间线中 L2–L7 的计算窗口无 DP collective 后再作为基线。图范围和梯度缓冲布局可能影响差值。

按相同设备和 DP 比较每层 backward 计算 kernel 活跃时间 T。无暂停影响为 T₀/Tddp − 1，暂停后残余影响为 Tpause/Tddp − 1。按相同计算窗口统计每卡 NVLink RX/TX，另列通信 kernel 内带宽。DDP 没有对应的层内通信 kernel，后者记作不适用。NVLink 采样不代表 HBM 带宽。

## 00 · FSDP-3 计算与通信不重叠

使用 Megatron-LM 的 `core_v0.19.0_scale_down` 分支（[引入此模式的提交](https://github.com/BochunZhang/Megatron-LM-Scale-Down/commit/10023a948b9302a9c2ffc02cf0d24df1d03dcf3d)），确认配置包含 `ddp.fsdp3_no_overlap`。在同一次资源分配中用 `--compare` 顺序采集 00、01、02，三组均不加 pause。省略 `--compare` 只采集 00，也可用普通入口的 `--case 0`。原来的默认五组和 pause 扫描保持不变。

```bash
bash run_gb200_no_overlap.sh --gpu 8 --nnode 2 --cta 2 --compare
bash run_h20_no_overlap.sh --gpu 8 --cta 2 --compare
# H800 单跑 00，以下两个命令任选一个
bash run_h800_no_overlap.sh --gpu 8 --cta 2
bash run_h800.sh --gpu 8 --cta 2 --case 00
```

H800 支持 4 卡（CTA 1/2/4）和 8 卡（CTA 1/2）。单节点运行时可见卡数应与 --gpu 一致。独立入口追加 --compare 可连续运行 00、01、02。

多节点在每个节点按上文设置地址和节点编号。下载 `dp8-cta2-no-overlap-YYMMDD-HHMMSS-simplify/`。00 目录为 `00-no-overlap-ag0-rs0/node0/`。需要单独传递结果时保留三个子目录。

00 沿用 01 的 AG/RS 串行 persistent 计划、BF16 通信、独立梯度累加和预取顺序。在 persistent 路径上，计算流等通信计划和对应的梯度 add 都完成后继续。此设置同时影响 forward 和 backward。注册前的预热不作为测量样本。01 允许计算与串行 AG/RS 并发，02 进一步允许 AG 与 RS 并发。

检查 00 的 config.yaml 中 fsdp3_no_overlap=true、fsdp3_ag_rs_overlap=false，默认 cuda_graph_impl=full_iteration、fsdp3_strong_sync=true。核对各组 GPU UUID、训练状态、损失和梯度范数。使用整步图时需在采集步确认图回放。仅当每卡 4 个 microbatch × L2–L7 的计算 kernel 均与 NCCL、分片梯度 add 零交叠后，才将 00 作为基线。层内间隙仍可能包含通信。比较 26 个计算 kernel 活跃时间并集，另报梯度 add 和含等待跨度，避免用整步差值估计计算干扰。
