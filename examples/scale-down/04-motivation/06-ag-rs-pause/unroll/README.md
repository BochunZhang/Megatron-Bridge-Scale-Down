# GB200 / H800 四卡 Shared15 展开宽度与暂停周期

2026-12-29。单节点、单进程控制四张同一 NVLink 域的 GPU。分别在两种设备上校准和复测。测试使用固定的 NCCL 2.32.3-1 persistent bitmap probe、Shared15 V5、BF16 每卡 128 MiB、AG STMC 和 RS LDMC SUM。每张卡 1、2、3、4 个 CTA，每 CTA 为 15 个工作 warp 和一个控制 warp。每个 warp 的展开宽度 U 取 1、2、4、8，分别对应 512 B、1 KiB、2 KiB、4 KiB。

沿用 CUDA Graph 和通信先启动，保留调度器设置的 CUDA_VISIBLE_DEVICES。先启动持久通信图，等所有工作 warp 首次发出数据后由 GPU 0 延迟 250–300 µs 发起暂停，接着执行约 500 µs 合成前台工作，最后清位。前台不等待暂停 ACK。本实验没有模型层、RMSNorm 或 FSDP3 层间同步，训练配方中的 SM margin 和 strong sync 不适用。V5 使用 relaxed.sys 更新位图，读模式和 CTA 内的 release/acquire 固定。此实验只测时序和数据完整性。

## GB200 开发机

在已分配四卡的 Bridge 仓库根目录使用已配置的开发环境。需要 Python 3.10+、GNU coreutils、GNU ar、patch、G++、支持 sm_100a 的 CUDA 工具链及有 GPU Metrics 权限的 nsys。输入是此前 GB200 实验的完整运行目录，需保留 SDK 源码和静态库。下载的结果摘要包不包含 SDK。

```bash
suite=examples/scale-down/04-motivation/06-ag-rs-pause/unroll
bash "$suite/gb200.sh" results/gb200-pause-01 results/gb200-unroll-01
```

上面依次执行 build、gpu、post。分阶段模式可在新的输出目录使用以下命令。build 仅接受不存在的运行目录。gpu 不覆盖已有测量，重试选用新目录。完整采集通过后可单独重复 post。

```bash
base=results/gb200-pause-01
run=results/gb200-unroll-02
UNROLL_PHASE=build bash "$suite/gb200.sh" "$base" "$run"
UNROLL_PHASE=gpu   bash "$suite/gb200.sh" "$base" "$run"
UNROLL_PHASE=post  bash "$suite/gb200.sh" "$base" "$run"
```

校验先前的 build.sha256、NCCL 版本、工具链和输入哈希。使用 build-bitmap-probe，设备代码 sm_100a，测试程序 sm_100，指标集来自 [gb200.config](../gb200.config)。若历史 SDK 不可用，可先用 [原始 GB200 入口](../gb200.sh) 的 build 阶段构建。启动脚本不会修改历史 SDK。

## H800 SuperPOD

使用 [H800 指南](../../../../../h800.md) 的共享目录与环境。沿用 [现有提交器](../../../05-design/nccl-persistent-search/h800-bitmap/submit.sh) 的七个参数和源码校验。在共享 stack/jobs 下准备独立的新作业目录，内含已按目标提交从 origin 同步且干净的 bridge 目录。传入分支名、完整提交号与 MCore origin。提交器需要已加载 Slurm、可用的共享环境脚本和已导出的 SCALE_DOWN_ENV_NAME。

```bash
suite=examples/scale-down/04-motivation/06-ag-rs-pause/unroll
bash "bridge/$suite/h800.sh" "$STACK" "$HPC_ACCOUNT" \
    "$BRIDGE_BRANCH" "$BRIDGE_SHA" "$MCORE_BRANCH" "$MCORE_SHA" "$MCORE_ORIGIN"
```

H800 入口添加 --unroll，按 cpu → normal 四卡 → cpu 的 afterok 依赖提交三个作业。构建使用 build-sm_90-bitmap-probe 和 sm_90，采集使用 [t50.config](../../../05-design/nccl-persistent-search/h800-bitmap/t50.config)。每次新作业沿用单独 MCore checkout、CPU 二次初始化、GPU 启动前 Ninja 复用和扩展哈希检查。作业目录下的 build.id、gpu.id 和 post.id 对应各阶段，实验输出位于 unroll/。不要把另一次作业的 MCore 或其 build 目录链接到本次运行。

## 如何选取每个 U 的暂停周期

1. **粗扫**。设备、操作、CTA 和 U 都独立统计。每个工作点 6 次无置位计时和 6 次置位回放。包含 0、历史 U8 周期、按 U/8 等比例缩放的历史周期，以及 128 到 24576 范围内的分档值。小 U 缩小扫描上限，具体网格见 [sweep.py](sweep.py) 的 _grid。
2. **细扫**。在初步候选邻域和目标带宽交叉区间取四分点，并按耗时插值，取整到 16 cycles。目标带宽仍低于扫描尾点时向外补点，最多到 65536 cycles。每个新点再测 6 轮。两个扫描阶段合并后选参。
3. **独立复测**。每组 32 对无置位 / 置位回放。保留零等待、各自带宽约束下的低延迟点、同带宽点。重合的周期只测一次。相同方向和 repeat 使用相同输入种子及抖动，轮内随机排列，阶段间轮换 U 的运行顺序。不同 U 分开运行，无法消除所有慢漂移。
4. **链路验证**。每个选中点另测 16 次置位，使用 Nsight Systems 200 kHz，合计 16 份报告。每份报告末尾添加两轮不参与统计的保护样本。根据顺序和控制 kernel 数量配对。AG 读 RX Requests，RS 读 TX Responses。保留合计半速、四卡持续零流量起点及有效数量。基线不足、采样间断、未降速或未恢复单独标记。

每个非末 tile 在 AG 组播写入后、RS 规约读取后本地写回前进行一次等待和暂停检查。控制 warp 独立轮询。U 与检查粒度一起变化，同一 pauseCycles 对应的每字节等待时间也会改变。这里不单独分离展开与检查频率的作用。

两套脚本使用同一份 [probe.patch](probe.patch)，只应用到运行目录内的源码副本。静态库复用原 SDK 对象，单独重编译原本以 -dw 编译的 persistent_multimem_ag_rs.cu 并重新链接。每个 U 有独立库与程序，核对动态加载路径、宽度标识、实际 tile 数、断点游标、每个 worker 的观测、时钟界限和输出数据。发生异常时脚本退出并保留当前目录。CPU 上可验证配置和数据处理，仍需在对应 CUDA 机器上验证编译和实际执行。

## 结果判读

- zero 是周期为 0 的基线。fast 是保留同一设备、方向、CTA、U 实测峰值 BusBW 至少 95% 的候选中暂停 P95 最短者，同分看恢复 P95、带宽、周期。峰值取各档 6 轮最大 rank 耗时中位数对应的最高带宽。
- matched 的目标是同设备、方向、CTA 下四种 U 的最低峰值乘 95%，取带宽最接近者。独立复测偏差超过 ±5% 时标为不合格。以 all_widths_qualified 判断是否四档均通过。两个设备允许不同目标，跨设备比较请同时报告实测带宽。
- report.md 与 comparison.csv 列出复测的各组周期、BusBW、P50/P95、资格和采集有效数。vs-u8.csv 给出相对 U8 的配对时延节省（U8 减当前 U），带宽变化为当前 U 相对 U8。链路配对要求两侧逐卡数据和静默都有效。qualified 仅代表带宽要求，仍要查看链路有效数。
- stop 从置位窗口中点到全组观察的估计，recovery 从前台结束到全组下一批标记。zero_from_request 从 waitWorkers 结束起计。NVLink 采样粒度约 5 µs。控制标记、计数器零值和链路上所有在途事务排空是不同的判据。
- results.tar.gz 包含统计表、逐轮指标、配置、源文件哈希及日志。各阶段的完整 flag.csv、Nsys 报告、SQLite 和构建产物留在计算节点。摘要包内 results.sha256 校验顶层表格，evidence.sha256 在原运行环境核验。
