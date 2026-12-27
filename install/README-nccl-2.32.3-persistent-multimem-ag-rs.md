# NCCL 2.32.3 Persistent Multimem

## 编译当前版或归档 V4

在 Bridge 根目录执行。使用 Linux、CUDA 13 开发工具链、Git、Make、C++ 编译器和 Python 3。首次构建会从 NVIDIA 克隆 NCCL `v2.32.3-1`，也可用 `--dest` 指向已检出 `12df1a11afad322be5a204a2db890161cbf8131d` 的干净目录。每个版本各自使用独立的源码目录。

| 选择 | 安装脚本与完整补丁 | 默认源码目录（相对 Bridge 根目录） |
|---|---|---|
| 当前版，包含启动对齐、BF16 特化和图节点检查 | [无后缀脚本](install-nccl-2.32.3-persistent-multimem-ag-rs.sh) · [完整补丁](patches/nccl-2.32.3-persistent-multimem-ag-rs.patch) | `nccl/nccl-2.32.3-persistent-multimem-ag-rs` |
| 归档 V4，保留原启动方式 | [旧脚本](install-nccl-2.32.3-persistent-multimem-ag-rs-v4.sh) · [旧补丁](patches/nccl-2.32.3-persistent-multimem-ag-rs-v4.patch) | `nccl/nccl-2.32.3-persistent-multimem-ag-rs-v4` |

**GB200 当前版**。默认 RS 在写回前暂停。脚本会自动应用补丁，无需手动叠加任何启动补丁。

```bash
installer=install/install-nccl-2.32.3-persistent-multimem-ag-rs.sh
bash "$installer" --arch sm_100 --jobs 8 --host-test
export FSDP3_PERSISTENT_NCCL_LIB="$PWD/nccl/nccl-2.32.3-persistent-multimem-ag-rs/build/lib/libnccl.so.2"
```

**H800 当前版**。在 CPU 编译节点明确指定架构。默认还会构建 CE proxy。

```bash
bash install/install-nccl-2.32.3-persistent-multimem-ag-rs.sh --arch sm_90 --jobs 8 --host-test
export FSDP3_PERSISTENT_NCCL_LIB="$PWD/nccl/nccl-2.32.3-persistent-multimem-ag-rs/build-sm_90/lib/libnccl.so.2"
```

**已有旧版占用无后缀目录时**，保留原目录，给新版指定一个尚不存在的目录。例如 GB200 上执行以下命令。

```bash
sdk="$PWD/nccl/nccl-2.32.3-persistent-multimem-ag-rs-aligned"
bash install/install-nccl-2.32.3-persistent-multimem-ag-rs.sh --arch sm_100 --dest "$sdk" --jobs 8 --host-test
export FSDP3_PERSISTENT_NCCL_LIB="$sdk/build/lib/libnccl.so.2"
```

**复现旧 V4** 时使用归档脚本。编译完成后只在需要运行旧版的进程中选择它的库。

```bash
bash install/install-nccl-2.32.3-persistent-multimem-ag-rs-v4.sh --arch sm_100 --jobs 8 --host-test
```

**GB200 的 02、03 算子实验**默认在 RS 写回后暂停，需要当前版加 `--rs-pause-position after-stg`。以下示例使用独立目录。

```bash
installer=install/install-nccl-2.32.3-persistent-multimem-ag-rs.sh
sdk="$PWD/nccl/nccl-2.32.3-persistent-multimem-ag-rs-v5-aligned"
bash "$installer" --arch sm_100 --rs-pause-position after-stg --dest "$sdk" --jobs 8 --host-test
export FSDP3_PERSISTENT_NCCL_LIB="$sdk/build/lib/libnccl.so.2"
```

GB200 的 04 单卡 pause 实验固定使用下表中的 `-v5-after-stg` 目录，按上例去掉 `--dest` 构建。检查已有库时沿用相同脚本、架构、暂停位置和目录，加 `--check-only`。旧参数 `--legacy-launch` 保留兼容性，选择归档补丁和原来的 `-legacy-launch` 目录。

## 与原版 symmetric kernel 的启动设置对齐

`v4-wait` 与 `v5-after-stg` 是兼容已有实验的库标记，分别表示 RS 写回前、写回后暂停。当前版与归档版都可以使用这两种位置。核对启动实现时查看安装输出的 `legacy_launch=false`（当前版）或 `true`（归档版）。02–05 的 `command.txt` 另行记录 `persistent_launch=aligned|legacy` 和环境变量，跨节点启动前比较这些设置。环境变量为 `unset` 时仍可能受 NCCL 配置文件影响。

| 项目 | 对齐版行为 |
|---|---|
| `NCCL_MEM_SYNC_DOMAIN` | 复用原版参数，默认 Remote (1)，可设 Default (0)。启用 TP QoS 的整批任务使用 Default，与 TE 设备作用域的计数器在同一逻辑域。混合批次中任一任务启用 QoS 都适用 |
| `NCCL_MULTIMEM_CLUSTER_SPREAD` | 默认 1，设置 SPREAD 偏好。0 省略提示。cluster 大小始终等于整个 grid，保证跨 CTA 同步覆盖所有参与者 |
| `NCCL_MULTIMEM_PDL` | 默认 1，在 SM90+ 且编译和驱动均满足 CUDA 12.3 时允许 PDL。0 关闭主机端提示。设备端在轮询 FIFO、读取描述符和发布 ready 之前调用 `cudaGridDependencySynchronize()` |
| `NCCL_NVLINK_UTIL_CENTRIC_SCHED_ENABLE` | SM100+、CUDA 13+ 使用 communicator 解析后的 `nvlinkCentricSched`，原版默认 0 |
| `NCCL_MULTIMEM_SPECIALIZE` | 默认 1。串行 HBM Plan 在整批都是 BF16 AG、BF16 RS SUM 或 BF16 RS AVG 时选用专用入口，保留各任务的 pause。05 的独立库还区分 fake 和 real rank。0 强制通用入口。FIFO、混合任务、QoS、split 和 warp 继续用原有入口 |

以上参数在启动进程前设置。每次切换后重新启动并捕获图。对比同步域时固定 `NCCL_MULTIMEM_SPECIALIZE=0`，关闭 TP QoS，仅切换 `NCCL_MEM_SYNC_DOMAIN=0/1`。原版对照需要固定 STMC/LDMC、CTA 数、消息大小和计算形状，避免原版自动选用 CE。保留现有单 cluster、通信先启动、完成事件和跨 rank barrier。直接启动仍由调用者保证共享 barrier 的串行使用，未引入 NCCL 自动选路、分组调度或跨 communicator 排序。

### 验证

当前版 `--host-test` 使用同目录的 [check-persistent-launch.cc](check-persistent-launch.cc) 在无 GPU 环境检查启动属性组合，并检查库符号和 ABI。下面的两卡检查沿用上文 GB200 写回后暂停示例的 `installer` 和 `sdk`，在同一 NVLink 域运行，覆盖通信先启动的 Graph、混合 Plan 的 QoS 域、BF16 两项任务的暂停与无暂停、节点属性及结果回放。独立通信测试没有训练层、RMSNorm 或训练层间同步。Graph 的启动边和完成边仍单独校验。无 GPU 的编译和主机检查不能验证这些行为。

```bash
args=(--arch sm_100 --rs-pause-position after-stg --dest "$sdk" --check-only --graph-test 2
      --ctas 1 --ag-type bf16 --rs-type bf16 --order rs-ag)
NCCL_MULTIMEM_SMOKE_COMM_FIRST=1 bash "$installer" "${args[@]}" --op sum
for domain in 0 1; do
    for direction in ag rs; do
        NCCL_MULTIMEM_SMOKE_COMM_FIRST=1 NCCL_MULTIMEM_SMOKE_BF16="$direction" NCCL_MEM_SYNC_DOMAIN="$domain" \
            bash "$installer" "${args[@]}" --op sum
    done
done
NCCL_MULTIMEM_SMOKE_COMM_FIRST=1 NCCL_MULTIMEM_SMOKE_BF16=rs bash "$installer" "${args[@]}" --op avg
```

## 自动选择编译架构

在 GPU 节点上直接运行无版本后缀的当前版安装脚本。

```bash
bash install/install-nccl-2.32.3-persistent-multimem-ag-rs.sh
```

默认 `--arch auto` 通过 `nvidia-smi` 查询计算能力。设置了 `CUDA_VISIBLE_DEVICES` 时只查询指定的设备编号或 GPU UUID。`--check-only` 使用相同的选择逻辑。

| 计算能力 | 设备示例 | NCCL / persistent kernel | 构建目录 |
| --- | --- | --- | --- |
| 9.0 | H20、H800、H100 | sm_90 / sm_90 | `build-sm_90/` |
| 10.0 | GB200、B200 | sm_100 / sm_100a | `build/` |

无 GPU 的编译节点或混合架构环境可显式传入 `--arch sm_90` 或 `--arch sm_100` 跳过检测。自动检测失败时脚本停止。`--patch-only` 无需 GPU 或 CUDA。两种架构可复用同一份已打补丁的源码。

## RS 写回前后对照

GB200 的 `04-motivation` 实验 02、03 默认测试 **V5 写回后暂停**。无后缀安装器不带位置参数时使用当前版、写回前暂停。从 Bridge 根目录按需构建。

```bash
installer=install/install-nccl-2.32.3-persistent-multimem-ag-rs.sh
bash "$installer" --arch sm_100 --rs-pause-position after-stg
bash "$installer" --arch sm_100 --rs-pause-position before-stg
```

| 位置参数 | 库版本 | 默认 checkout（相对于 `nccl/`） |
| --- | --- | --- |
| `after-stg` | `v5-after-stg` | `nccl-2.32.3-persistent-multimem-ag-rs-v5-after-stg` |
| `before-stg` | `v4-wait` | `nccl-2.32.3-persistent-multimem-ag-rs` |

选择 `after-stg` 时，安装器在所选完整补丁上应用 [V5 的增量补丁](patches/nccl-2.32.3-persistent-multimem-ag-rs-v5-after-stg.patch)。归档脚本使用带 `-v4` 的独立目录。两套脚本都支持在对应目录后追加 `-qwen03`，显式 `--dest` 优先。安装器检查版本字符串、启动标记、导出符号和设备入口。

在 BF16 SUM 主循环中，V4 每 8 次 LDMC 后执行 `pace.after()`，V5 每 8 次结果写回后执行一次。V5 让写回指令先消费归约结果，再开始计时。它不要求写入已经到达 HBM。两版均沿用原有 AG、任务布局和启动同步。比较方法见 [RS 独跑对照](../examples/scale-down/04-motivation/03-memory-latency-detect/README.md#rs-独跑对照)。

## V6 fake AG / RS

仅用于 [05 算子干扰实验](../examples/scale-down/04-motivation/05-fake-comm-influence-on-kernels/README.md)。[独立安装脚本](install-nccl-2.32.3-persistent-fake-comm.sh) 在 `v2.32.3-1` 上直接应用 [完整 fake 补丁](patches/nccl-2.32.3-persistent-fake-comm.patch)，安装到 `nccl/nccl-2.32.3-persistent-fake-comm/`。补丁包含当前版启动属性和 BF16 Plan，RS 沿用 V5 的写回后暂停位置。GB200 默认使用 `sm_100`，H800 需指定 `--arch sm_90`。训练安装器的 `--fake-comm` 仅用于历史复现，05 会拒绝其库标记。

```bash
bash install/install-nccl-2.32.3-persistent-fake-comm.sh --arch sm_100 --host-test
```

05 默认所有 rank 执行 fake AG / RS。传入 `--fake-rank N` 可只让全局 rank N 执行 fake，其余 rank 使用真实的 AG 读取和 RS 写回。启动器设置 `NCCL_MULTIMEM_FAKE_COMM=1` 和 `NCCL_MULTIMEM_FAKE_RANK`，后者为 `-1`（全部）或指定的 N。旧目录已有补丁时，用 `--dest` 指定新目录，参考 [05 的构建和选卡示例](../examples/scale-down/04-motivation/05-fake-comm-influence-on-kernels/README.md#选择执行-fake-的-gpu)。

默认构建检查两种角色各三个 BF16 入口和两个通用入口。`--host-test` 另行检查启动属性和 112 字节 Plan ABI。05 默认要求 BF16 特化。对照通用入口时用同一新库设置 `NCCL_MULTIMEM_SPECIALIZE=0`。如需复现旧启动方式，用独立安装脚本的 `--legacy-launch` 选择 [归档补丁](patches/nccl-2.32.3-persistent-fake-comm-legacy-launch.patch)，运行时指定该库并设置 `NCCL_MULTIMEM_SPECIALIZE=0`。

在 fake rank 上，AG 用寄存器生成数据并真实 multicast。RS 真实读取归约结果，改用 XOR 消费结果，随后暂停。禁止把该库用于训练。使用 05 的验证流程，原来的 `--smoke-test` 和 `--graph-test` 要求真实结果，不能用于 V6。

## V4 CE Multicast AllGather

[归档 V3 安装脚本](install-nccl-2.32.3-persistent-multimem-ag-rs-v3.sh) 和 [V3 补丁](patches/nccl-2.32.3-persistent-multimem-ag-rs-v3.patch) 保留 FIFO、HBM Plan 和 warp specialization。归档 V4 在同一 NCCL 基线上增加 `ncclMultimemCeAllGather`，当前版也保留了这个入口。请通过安装脚本在干净 checkout 编译，使用同版本的头文件和动态库。

启用 CE Multicast AG 后，MCore 按当前 CUDA 设备的 compute capability 选路。默认 `FSDP3_CE_BACKEND=auto`。

- GB200 使用直接路径。NCCL 在选择 FABRIC 句柄时默认让创建者重新导入自己的句柄。需要平台已配置 IMEX；该开关不会把 POSIX FD 转为 FABRIC。
- Hopper SM90 使用独立进程承担 rank 0 的 AG。训练进程不改设备顺序。代理单独交换可见设备 0 和 1，并校验 GPU UUID。独立线程共享进程的 CUDA 枚举，不能实现这项隔离。
- `--arch sm_90` 默认把两个代理文件装到 `build-sm_90/ce-proxy`。自定义位置时传 `--ce-proxy-dir DIR` 并在训练时设置 `FSDP3_CE_PROXY_DIR=DIR`。缺失组件报错。`FSDP3_CE_BACKEND=direct` 和 `proxy` 只用于明确指定对照路径。
- 代理模式当前面向单节点 4/8 卡、每卡一个训练进程、一个完整 DP 组、固定 MaxPool 和非混合 FSDP3。对称注册后，AG 通信组的原生参与进程分配并注册接收槽位。rank 0 的代理把输出 FD 交给 Megatron，映射成不拥有内存的 Tensor，按槽名和 dtype 复用。原训练分片只用作源，代理不对其执行 multicast bind。训练侧 RS 和梯度累加保持原路径。槽位保留至进程退出，预热期间原训练池的保留空间可能增加显存占用。
- 预热完成后不得在图捕获中新增或扩容槽位。每次训练图回放通知代理回放对应的通信图，逐 bucket 交接使用共享 GPU flag。无额外参数回读或主机暂存。

在仓库根目录，用 `CUDA_VISIBLE_DEVICES` 选取 4 或 8 张 H800。以下两次各运行一组 Qwen3.5-27B 8 层 full attention、BF16、4096 tokens、MBS 1、4 个 microbatch 的训练。

```bash
base=examples/scale-down/01-analyse/04-fsdp3-comm/07-fsdp3-multimem
common=(--model 27b --bf16-rs-only --cuda-graph on --nvlink-only --fsdp3-enable-copy-engine-multimem-allgather)
bash "$base/01_baseline.sh" "${common[@]}" --output-dir results/whole
bash "$base/01_baseline.sh" "${common[@]}" --output-dir results/chunk32 \
    --fsdp3-enable-copy-engine-multimem-allgather-granularity 32MiB
```

- 默认关闭。仅启用开关时，每个 rank 每个分片提交一次 multicast 拷贝。粒度参数接受正整数字节或带 KiB、MiB、GiB 的大小，必须与开关一起使用。切换粒度后重新捕获 CUDA Graph。
- 对称注册后，在同一通信流先发 persistent RS，再发 CE AG。每个 AG 只做一次 ready 和一次 complete 同步。分片内每次递增源和 multicast 目标偏移，最后一次只拷实际余数。所有拷贝结束后才发布整个 bucket 的完成事件。没有逐块消费信号。
- 所有进程在通信器初始化前设置 `NCCL_CE_MC_SELF_IMPORT=1`。team rank 0 导出后重新导入 FABRIC 或本地 POSIX FD，保留创建引用到映射和绑定结束。V4 入口要求已注册的单个 NVLS 域和 ZERO CTA 策略。不要与 AG/RS overlap、warp 拆分、launch-first、TP QoS 或 AG pause 混用。
- 测试作业使用独立的 MCore checkout 和 CPU 编译产物。GPU 作业完成后运行同目录的 `audit_ce_h800.sbatch`，用 Nsight Systems 的 DumpTimeline 对照 SQLite 逐卡检查数据拷贝通道、RS 网格和中间层分块。仅在所有数据块的 Channel type 为 Async Memcpy、没有独立 AG kernel 且顺序和大小正确时通过。4 字节同步写单独处理，不计入数据。若缺少通道证据则不能确认 CE。

## 版本选择

无后缀的 [安装脚本](install-nccl-2.32.3-persistent-multimem-ag-rs.sh) 和 [补丁](patches/nccl-2.32.3-persistent-multimem-ag-rs.patch) 始终对应当前实现。下次升级时给这一对文件追加历史版本号。当前库同时导出 HBM Plan 和原有 FIFO 接口。

历史 [v1 脚本](install-nccl-2.32.3-persistent-multimem-ag-rs-v1.sh) 和 [v1 补丁](patches/nccl-2.32.3-persistent-multimem-ag-rs-v1.patch) 默认使用带 `-v1` 的目录。两个补丁各自基于干净的 NCCL `v2.32.3-1`，不能叠加。若旧 FIFO 已占用默认路径，请用 `--dest` 给新版本指定干净目录，并用 `FSDP3_PERSISTENT_NCCL_LIB` 指向新库。

## 同步与共享内存

当前版 FIFO 和 HBM Plan 只用静态共享内存，启动时动态共享内存为 0。每个 grid 仍为一个 cluster，CTA 实际放置由 GPU 决定。串行模式保留原生 STMC/LDMC 每个 channel 的开闭 LSA barrier，去掉轮次末额外的系统 fence 和全 rank barrier。Plan 仅在相邻任务间执行本地 cluster 同步。FIFO 在本地 CTA 汇合后用 release.sys 发布完成序号。并行分组仍使用独立的跨 rank 轮次 barrier，空闲 CTA 也参与。完成事件和 ticket 只表示本 rank 的完成。

下面的依赖测试在同一组缓冲上连续执行 BF16 RS AVG、AG、RS SUM、AG。FIFO 测试回绕复用，Graph 每种形状验证 16 次回放，同时检查捕获节点的动态共享内存为零。使用当前版安装脚本构建后运行。

```bash
for mode in --smoke-test --graph-test; do
    NCCL_MULTIMEM_SMOKE_CHAIN=1 bash install/install-nccl-2.32.3-persistent-multimem-ag-rs.sh \
        --arch sm_90 --check-only "$mode" 2 --order rs-ag --ag-type bf16 --rs-type bf16 --op avg
done
```

## 静态 HBM Plan

每个 rank 在 capture 前调用 `ncclMultimemPlanCreate`，传入同序的 `ncclMultimemPlanTask_t[]`。每个元素包含原有 AG/RS 描述符、`pauseCycles` 和 `qos`（0/1）。创建时校验并上传一次，返回后可释放 CPU 数组。串行模式可选 1/2/4/6/8 个 CTA，AG 和 RS 共用这一数量。重叠模式每组可选 1/2/4 个 CTA。`rsPrefix=0` 按序执行，非零表示前缀为 RS、其余为独立 AG，两组各用相同数量的 CTA，总计最多 8 个。

```cpp
// 示意，正式调用需检查每个 CUDA 和 NCCL 返回值。
ncclMultimemPlanTask_t batch[] = {{rsTask, 0, 1}, {agTask, 64, 0}};
ncclMultimemPlan_t plan;
ncclMultimemPlanCreate(&plan, comm, dev, 2, 0, batch, 2);
cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal);
ncclMultimemPlanLaunch(plan, stream);
cudaStreamEndCapture(stream, &graph);
cudaGraphInstantiate(&exec, graph, 0);
cudaGraphDestroy(graph);
// 每轮所有 rank 在输入就绪后按相同顺序提交。输出由同一流或后继事件消费。
cudaGraphLaunch(exec, stream);
// 结束所有回放后
cudaStreamSynchronize(stream);
cudaGraphExecDestroy(exec);
ncclMultimemPlanDestroy(plan);
```

`ncclSymkDevKernel_Persistent_Multimem_Plan` 每次从第一个任务开始，执行完整批次后退出。没有主机轮询、tail、stop、逐任务 ticket 或 trace。所有外部输入需要事先就绪，串行批次内允许后项消费前项输出。保持 communicator、device communicator、window 和数据地址有效，禁止并发使用同一组 barrier。地址、形状或策略改变时重建 Plan 并重新捕获。QoS 使用原有 TE 共享计数器，调用方负责平衡进入和退出，避免依赖正在暂停的通信来解除暂停。

```bash
installer=install/install-nccl-2.32.3-persistent-multimem-ag-rs.sh
bash "$installer" --arch sm_90 --host-test
bash "$installer" --arch sm_90 --check-only --graph-test 2 --order both --ctas 2 --ag-type bf16 --rs-type bf16 --op sum
NCCL_MULTIMEM_SMOKE_SPLIT=1 bash "$installer" --arch sm_90 --check-only --graph-test 2 --order rs-ag --ctas 2 --ag-type bf16 --rs-type bf16 --op sum
```

SM100 改用 `--arch sm_100`。Graph 测试检查单节点捕获，每组清空输出后连续回放三轮，逐轮检查 AG、RS 和边界。测试覆盖 QoS 开关但不制造 TP 竞争。使用 `--smoke-test` 单独验证旧 FIFO 接口。

## v1 动态 FIFO

补丁基于 NCCL `v2.32.3-1`（`12df1a11afad322be5a204a2db890161cbf8131d`）。入口 `ncclSymkDevKernel_Persistent_Multimem_Kernel` 在一个 CTA cluster 上消费有序队列，支持将独立的 RS 和 AG 分给两组 CTA。队列为空时等待新任务，收到退出标志并处理完最后一个任务后退出。普通 NCCL 集合通信的调度保持原样。

## 构建与验证

安装脚本和参数名沿用之前的版本。新 ABI 取代固定 RS/AG 接口。请给旧安装保留原目录，用 `--dest` 另建干净的 checkout，并让 Bridge 和 Megatron-LM 同步升级。CUDA 13、Python 3、Linux。

```bash
installer=install/install-nccl-2.32.3-persistent-multimem-ag-rs-v1.sh
dest="$PWD/nccl/multimem-queue"
bash "$installer" --dest "$dest" --arch sm_90 --jobs 8 --host-test
bash "$installer" --dest "$dest" --arch sm_90 --check-only --smoke-test 2 \
    --order both --ctas 2 --ag-type f8e4m3 --rs-type bf16 --trace-csv smoke.csv
export FSDP3_PERSISTENT_NCCL_LIB="$dest/build-sm_90/lib/libnccl.so.2"
```

- `--patch-only` 只检查源码并打补丁。`--host-test` 检查库符号、参数拒绝和示例程序。SM100 用 `--arch sm_100` 和 `build/lib`，补丁内核单独编译成 SM100a。
- `--smoke-test 2|4` 在同一 NVLink 域运行。每次 launch 以容量 2 的队列执行 4 项工作。程序在未关闭队列时读取完成序号，再复用槽位。核对所有输出、尾部、原始计时、关闭后的拒绝行为。两卡示例显式创建带 multimem 资源的 device communicator，训练借用 NCCL 的 symmetric communicator，要求同组至少三卡。
- `--order rs-ag|ag-rs|both` 选择测试顺序，`--ctas 1|2|4|8` 选择 cluster 大小。测试中的第一组类型由 `--ag-type`、`--rs-type` 和 `--op` 指定，第二组为 BF16 AG 和 BF16 MAX RS。支持 `bf16`、`f16`、`f32`、`f8e4m3`、`f8e5m2`。必须保证 cluster 能在设备上同时驻留。

## 当前版动态提交

包含新库的 `nccl_device.h`。一次 launch 只有一个 host 生产者。每个任务保留自己的地址、元素数、类型和归约操作。不需要拼接不同精度的张量。

| API | 生命周期 |
|---|---|
| `ncclMultimemQueueSize(capacity)` | 返回所需字节数。用 `cudaHostAllocMapped` 或已映射、64 字节对齐的 pinned host 内存分配。 |
| `ncclMultimemCheck(comm, &task)` | 提交前校验任务、对称窗口、范围和类型。所有 rank 必须一致通过，并以相同顺序提交。 |
| `ncclMultimemStart(q, capacity, comm, dev, ctas, stream, started)` | `dev=nullptr` 借用已注册的对称资源。启动流需非默认，事件需 `cudaEventDisableTiming`。 |
| `ncclMultimemSubmit(q, &task, &ticket)` | 在运行中追加任务，返回从 1 开始的序号。满时返回 `ncclInProgress`，任务尚未提交。 |
| `ncclMultimemQuery(q, &completed)` | 读取设备已完成的最大连续序号。 |
| `ncclMultimemWait(q, ticket, consumer)` | 在其他 CUDA 流上先等 grid launch，再用 `cuStreamWaitValue32` 等完成序号。host 不阻塞。 |
| `ncclMultimemTrace(q, ticket, cta, &row)` | 从完成的槽位读取每个 CTA 的时间、SM 和序号。在槽位复用之前调用。 |
| `ncclMultimemStop(q)` | 原子关闭提交端。已发布的任务仍会执行，关闭后禁止追加。等待 grid 和所有消费者结束后才能回收或重启队列。 |

每次启动最多提交 2³¹−1 个任务。退出位与最后发布的序号共用一个字，避免读到过期的空队列状态。设备在本卡所有 CTA 完成本轮数据与计时写入后发布序号。各 rank 必须保持任务类型、顺序、元素数、对称偏移和运算一致。队列只保证同一 launcher 内的顺序，调用者负责在启动前排好数据依赖，动态追加时也必须保证相应输入已就绪。等待的 ticket 不能依赖同一等待流上尚未完成的工作。

- AG 使用 `ncclSymkRun_AllGather_STMC`，按字节复制。count 是每卡输入元素数。RS 使用 `ncclSymkRun_ReduceScatter_LDMC`，count 是每卡输出元素数。FP16、BF16 支持 SUM/AVG/MIN/MAX，FP32 支持 SUM/AVG。FP8 RS 的 SUM/AVG 需要 SM100a 构建和支持的 GPU。其他组合在提交前拒绝。AG 输出和 RS 输入要求注册对称窗口，分片字节数与地址至少 4 字节对齐，每个任务输入输出互不重叠。
- 使用非阻塞流。关闭 CUDA Graph 和 `CUDA_LAUNCH_BLOCKING`，不要设置 `CUDA_DEVICE_MAX_CONNECTIONS=1`。串行 grid 使用同一 LSA team 的前 `ctas` 个 barrier 槽位，分组模式使用 `2*ctas+1` 个。在所有 rank 关闭前不得执行设备同步、同步分配或等待 grid 结束。避免与其他使用相同 barrier 的操作并发。保留窗口、输入、输出、启动事件和队列直到相应访问全部结束。
- `started` 是启动事件，首次提交消费者等待之前不要用另一 grid 重录它。任务完成通过独立序号通知。串行模式的跨 rank 同步由原生通信操作提供。实际并发度仍由 GPU 调度决定。

## FSDP3

Dense 文本模型使用 `--persistent` 时默认启用 `model.cuda_graph_impl=full_iteration`，可显式传 `--cuda-graph off`。Bridge 捕获前向和反向，优化器由独立开关控制。通用脚本单独指定 `--launch-comm-first` 时默认走 eager。Qwen 27B motivation 01–05 显式同时设置 `--cuda-graph on --persistent --launch-comm-first`。eager 仍使用 `cudaLaunchAttributeLaunchCompletionEvent`。

### V4-wait 实验

开启 `--launch-comm-first` 后，Graph 每次回放先清零当前 Plan 首个条目的 ready 字段。通信 grid 只有一个 cluster，所有 CTA 到达 `cluster.sync()` 后，由一个线程发布 1。计算流通过普通 event 等待 Batch MemOp 的 `WAIT_VALUE_32 EQ 1`。通信流后续任务和通信结果的消费者仍等 kernel 完成。不同 Plan 使用独立存储，同一份存储不可并发回放。

CUDA 调度器看不到 Flag 的生产者依赖，存在死锁风险。先在有作业时限的两卡环境运行以下检查。使用新的源码目录，确认训练日志出现 `2.32.3-persistent-multimem-ag-rs-v4-wait+cuda`。

```bash
NCCL_MULTIMEM_SMOKE_COMM_FIRST=1 bash install/install-nccl-2.32.3-persistent-multimem-ag-rs.sh \
    --dest nccl/v4-wait --graph-test 2
```

测试在计算流等待后执行 PyTorch 2.13 同型的捕获查询，检查清零节点、通信和等待分支、计算探针之间的依赖。回放时探针检查 Flag，主机核对通信输出。通过后仍需用训练 trace 验证实际重叠。

```bash
cases=examples/scale-down/01-analyse/04-fsdp3-comm/07-fsdp3-multimem
NCCL_SYM_CTAS=2 bash "$cases/01_baseline.sh" --persistent --fsdp3-ag-rs-overlap --cuda-graph on
```

Megatron-LM 在预热阶段统计描述符所需容量。训练和验证各自持有独立 HBM 存储。捕获时通过 `ncclMultimemPlanRecord` 编码实际的输入、输出地址并录制 kernel，结束捕获后在首次 replay 前一次性上传。必须在对称注册完成后至少预热一轮。超出预热容量会报错。Graph 使用整批完成事件触发梯度累加，不支持逐 RS ticket 或 FIFO 的逐任务 trace。可在 Nsight Systems 中检查 `ncclSymkDevKernel_Persistent_Multimem_Plan`。

### Eager FIFO

```bash
cases=examples/scale-down/01-analyse/04-fsdp3-comm/07-fsdp3-multimem
bash "$cases/01_baseline.sh" --persistent --launch-comm-first
bash "$cases/02_tp_with_fsdp3.sh" --persistent --launch-comm-first --bf16
```

`--persistent` 仍对应 `ddp.fsdp3_persistent_kernel_rs_ag`。手动注册之前走预热路径。注册后，默认在同一通信流上按顺序提交所有精度的 RS，再提交所有 AG。同一 communicator 的连续任务共用一个 grid，允许单独一类操作。每次调度关闭队列，避免常驻空转跨越训练步、同步点和 profiler 边界。梯度累加流在第 i 个 RS 完成后就能执行对应的 add，并记录该桶的回收事件。参数使用等待通信流的 grid 完成事件。可选 `--launch-comm-first` 让计算流只等本次调度的第一次启动。

### Hopper 的 CTA 和梯度平均

FSDP-3 依据传给队列的进程组大小选择 CTA。Hopper 上 4 个 rank 使用 4 CTA，8 个 rank 使用 2 CTA。8 卡 TP2 的两个 DP4 组各用 4 CTA。GB200 四卡串行使用 6 CTA。其他组大小可由启动脚本覆盖。显式设置 `NCCL_SYM_CTAS` 可覆盖自动选择，复现实验前应取消该变量。当前版 FIFO 和 HBM Plan 在 H800 和 GB200 上都使用每 CTA 512 个线程（16 个 warp），与 NCCL 2.32.3 symmetric 调优配置一致。历史 v1 保留 256 个线程。升级后需要重新编译。

在 NCCL 2.32.3 环境中，`run_pretrain_fsdp3.sh` 的 dense FSDP-3 `--multimem` 训练默认使用 `ddp.average_in_collective=true`。LDMC 的 AVG 在写回时对归约结果乘以组大小的倒数。原版和持久队列路径都不再对每个输入梯度桶单独执行 `mul_`。可通过 `--override ddp.average_in_collective=false` 复测预乘 + SUM。Bridge 在较旧 NCCL 上保留原有的对称注册兼容处理。

## Eager FIFO 的 Nsight Systems 标注

每个 CTA 的线程 0 在执行 device 函数前后读取 `%globaltimer`。时间覆盖该函数内部同步，额外的跨任务同步不算入任务。Bridge 的 nsys 入口自动为采集区间写 `multimem/rank-*.csv`，按 GPU UUID 通过 `TIME_DOMAIN` 和 `TIME_SYNCHRONIZATION` 校准到报告时钟。每个 grid 匹配同一 GPU 上的启动次序，严格核对 CTA、序号、先后关系和 kernel 边界。保留原始报告，生成 `multimem/tasks.nvtxt`。装有 ImportNvtxt 时自动生成 `multimem/tasks.nsys-rep`，在 Persistent multimem tasks 下按 rank/CTA 查看。NVTXT 标签使用原生 device 函数名，精度、操作、层号等见 CSV。

训练报告旁有 `launch.json` 时，标注脚本会按每个 AG 任务的精度着色。搜索绿色的 `FP8 AllGather` 或橙色的 `BF16 AllGather` 即可定位，标签保留原生函数名。蓝色 RS 保持原标记。对 `fp8-linear-fp8-dpa` 配方的 FSDP 参数 AG，`dtype=1` 是 FP8 权重的字节存储，`dtype=9` 是 BF16。其他配方的字节存储不会自动标为 FP8。各任务的 CTA 和时间区间保持不变。

也可从**同一次**采集手动重建。使用新文件名，不能跨 GPU 直接比较原始计数值。省略 `--launch-json` 可保留原来的纯函数名标注。

```bash
nsys export --type sqlite --output run.sqlite run.nsys-rep
uv run --no-sync python install/multimem_to_nvtxt.py run.sqlite run.nvtxt multimem/rank-*.csv --launch-json launch.json
ImportNvtxt --cmd merge -i run.nsys-rep -n run.nvtxt -o marked.nsys-rep
```

冒烟测试使用同次采集的 `smoke.csv` 代替 `multimem/rank-*.csv`，并省略 `--launch-json`。工具依据 Nsight Systems 2026.6.1 的实验性校准表，缺失或异常时直接报错。

## 并发 AG/RS、运行时限速和 TP QoS

使用 [07 实验入口](../examples/scale-down/01-analyse/04-fsdp3-comm/07-fsdp3-multimem/run_ag_rs_overlap.sh)。新构建保留原 FIFO API。开启并发、限速或 QoS 需要额外的 `ncclMultimemStartEx`。请用独立目录构建 NCCL。

```bash
export FSDP3_PERSISTENT_NCCL_LIB="$dest/build-sm_90/lib/libnccl.so.2"
cases=examples/scale-down/01-analyse/04-fsdp3-comm/07-fsdp3-multimem
NCCL_SYM_CTAS=4 bash "$cases/01_baseline.sh" --bf16-rs-only --fsdp3-ag-rs-overlap --launch-comm-first --nvlink-only
NCCL_SYM_CTAS=4 bash "$cases/02_tp_with_fsdp3.sh" --fsdp3-ag-rs-overlap --launch-comm-first \
    --fsdp3-enable-qos-tensor-parallel-awareness --fsdp3-ag-pause-cycles 128 --fsdp3-rs-pause-cycles 256 --nvlink-only
```

- `--fsdp3-ag-rs-overlap` 自动启用 persistent。`NCCL_SYM_CTAS=c` 表示每个方向的 CTA 数，支持 1、2、4。混合 grid 内 `[0,c)` 负责 RS，`[c,2c)` 负责 AG。各自从 0 开始划分数据，物理 CTA 使用不同的 LSA barrier。单类 grid 仍使用 c 个 CTA。Hopper 的 RMSNorm 反向 SM margin 随混合 grid 加倍。
- `ncclMultimemStartEx` 的最后四个参数为 RS 前缀长度、AG pause、RS pause 和 QoS 掩码（AG 位 1、RS 位 2）。前缀为零时保留动态 FIFO。非零时提交一批独立缓冲区，先 RS 再 AG，合计等于 capacity，在等待任何 ticket 之前关闭。两组同时处理各自第 i 项，短列表用完后仍参与轮次同步。全部 rank 完成当前轮后才推进连续完成序号。`ncclMultimemTrace` 接收方向内 CTA ID，训练 CSV 转成物理 CTA ID。
- `NCCL_SYM_AG_STMC_PAUSE_CYCLES` 和 `NCCL_SYM_RS_LDMC_PAUSE_CYCLES` 可分别设置 0 至 4294967295 的 SM 时钟周期，默认均为 0。两个脚本提供对应的 `--fsdp3-ag-pause-cycles` 和 `--fsdp3-rs-pause-cycles`。Megatron 初始化时读取，NCCL 每次启动均接收运行时数值。两项独立组合成原版、pause、QoS、QoS + pause 四条路径。
- `--fsdp3-enable-qos-tensor-parallel-awareness` 默认为关闭。限 TP>1、SP 和 TE Userbuffers overlap，当前每进程一张 GPU。用 [TE 构建脚本](build-te-2.21.0-tp-qos.sh) 在 TE 2.21.0 同一套 Linux/Ninja 编译环境下重新编译 Userbuffers，参数依次为源码根目录、已有的 CMake/Ninja 构建目录、全新输出目录。将输出目录下的 `overlay` 加到 `PYTHONPATH` 最前面。未打补丁的 NCCL 或 TE 在启用 QoS 时会被拒绝。
- NCCL 初始化时保存每 GPU 的设备全局变量地址。Megatron 向 TE 注册同一个地址。TE 在实际通信流上包围 Userbuffers 发送、接收、AG、RS 及分块通信，先原子加一，完成后减一。persistent 的 warp 在第一个数据块前、每 8 条主循环 multimem 操作后及尾部操作前检查计数器，非零时等待。已发出的操作仍可完成。`multimem/qos-<rank>.json` 给出采集步增减次数和两个方向的 warp 等待次数。计数器在采集边界必须归零。
- `--nvlink-only` 只采集 NVLink GPU metrics，保留 CUDA/NVTX 时间线。20 kHz 的目标间隔为 50 µs。`nvlink-intervals.csv` 使用实际相邻时间戳和每方向 request、response 的 user、protocol 四项字节总和计算 GB/s。百分比按单卡单向标称带宽归一化（H800 为 200 GB/s），原始子计数器保留在 `nvlink.sqlite`。缺失或过长间隔标为 invalid 或 gap，留空数值。整卡计数含 TP 和 FSDP 两类流量。
- 矩阵脚本接收 `4` 或 `8`，可加 `--dry-run`。每项均测 BF16 和 FP8、BF16 AVG RS。Case 1 和 2 分别测 DP4 和 DP8。Case 3 和 4 均为 TP2 + DP4，只有 Case 4 开启 TP QoS。矩阵关闭固定 pause。使用 `NCCL_MULTIMEM_SMOKE_SPLIT=1` 运行安装器的 `--check-only --smoke-test 2 --ctas 4 --order rs-ag` 可在独立测试中检查拆分网格、不同精度与尾部，测试时不要设置 `--trace-csv`。
