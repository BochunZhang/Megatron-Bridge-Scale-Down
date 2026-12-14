# NCCL 2.32.3 Persistent Multimem AG/RS

基于 `v2.32.3-1`（`12df1a11afad322be5a204a2db890161cbf8131d`）单独构建。通过新增的 NCCL Device API 提交一对独立的 AllGather 和 ReduceScatter。两者使用不同的数据缓冲区，消息大小和数据类型可以不同。普通 `ncclAllGather`、`ncclReduceScatter` 的选择和执行方式不变。

## 构建与验证

在 Bridge 根目录使用 Linux、CUDA 13 和带 Python 3 的 NCCL 构建环境。默认目录为 `nccl/nccl-2.32.3-persistent-multimem-ag-rs`，可用 `--dest` 指向单独的原版 checkout。请勿将其他实验补丁叠加到该 checkout。

```bash
installer=install/install-nccl-2.32.3-persistent-multimem-ag-rs.sh
bash "$installer" --arch sm_100 --jobs 8 --host-test
bash "$installer" --arch sm_100 --check-only

# 在同一 NVLink 域的两张 GPU 上，RS 在前
bash "$installer" --check-only --smoke-test 2 --ctas 2 --order rs-ag \
    --ag-type bf16 --rs-type f32 --op sum

# 在两张 GPU 上，AG 在前
bash "$installer" --check-only --smoke-test 2 --ctas 4 --order ag-rs \
    --ag-type f16 --rs-type bf16 --op avg

# Hopper 用单独的 build-sm_90 目录
bash "$installer" --arch sm_90 --jobs 8 --host-test
```

- `--patch-only` 只核对源码并应用补丁，不需要 CUDA。`--check-only` 检查版本标识、导出 API 与整套 kernel 符号。追加测试选项会重新编译示例程序。
- `--host-test` 验证运行库版本、链接与空参数拒绝，不需要 GPU。`--smoke-test 2` 或 `--smoke-test 4` 使用单进程多卡，检查完整输出、边界、两种记录模式、每个 CTA 的 SM 和阶段时间。每组都覆盖对齐与含尾部的长度。使用独立的 CPU 期望值，归约输入选择可精确表示的值。
- 默认执行 RS → AG，测试 1/2/4/8 个 CTA、两种归约、所有受支持的 RS 精度和 BF16 AG。传 `--order both` 同时覆盖两种顺序。各 rank 需要在相同顺序调用，使用可并发提交的 stream，关闭 `CUDA_LAUNCH_BLOCKING`。

| 选项 | 可选值 |
|---|---|
| `--order` | `rs-ag`（默认）、`ag-rs`、`both`（测试两组） |
| `--ag-type` | `bf16`、`f16`、`f32`、`f8e4m3`、`f8e5m2`，按元素字节数搬运 |
| `--rs-type` | `bf16`、`f16`、`f32`，SM100a 额外支持 `f8e4m3`、`f8e5m2` |
| `--op` | `sum`、`avg`，仅用于 RS |
| `--ctas` | `1`、`2`、`4`、`8`，受实际 cluster 容量约束 |

`sm_100` 的库在 `build/lib/`。安装脚本为新增的编译单元单独指定 `sm_100a`，以启用 FP8 LDMC。Hopper 使用 `build-sm_90/lib/`。两种构建均检查 `ncclSymkDevKernel_Persistent_AllGather_STMA_ReduceScatter_LDMC_<op>_<rs_type>` 及其 `_profile` 变体。`STMA` 为指定的符号拼写，实际执行原生 `AllGather_STMC`。名称中的 AG/RS 排列固定，顺序由每次调用决定。

## 接入

包含补丁版本的 `nccl_device.h`。在同一个支持 LSA multimem 的 communicator 上，用 `NCCL_WIN_COLL_SYMMETRIC` 注册 AG 输出和 RS 输入。设备通信器需设置 `lsaMultimem = true`、`lsaBarrierCount >= ctas + 1`。下列示例省略窗口注册和错误处理。

```cpp
ncclDevPersistentAgRsConfig_t cfg{};
cfg.agSend = agLocalInput;
cfg.agRecv = agOutputWindow;
cfg.agCount = agElementsPerRank;
cfg.agType = ncclBfloat16;
cfg.rsSend = rsInputWindow;
cfg.rsRecv = rsLocalOutput;
cfg.rsCount = rsElementsPerRank;
cfg.rsType = ncclFloat32;
cfg.op = ncclSum;
cfg.order = ncclDevPersistentRsThenAg;  // 或 ncclDevPersistentAgThenRs
cfg.ctas = 2;
cfg.launchId = iteration;
cfg.trace = traceOnDevice;             // 不记录时设为 nullptr
cfg.traceCount = cfg.trace ? cfg.ctas : 0;

auto status = ncclDevPersistentAllGatherReduceScatterCheck(&deviceComm, &cfg, stream);
// 由调用方在所有 rank 上核对 status 和配置。全部成功后再提交。
status = ncclDevPersistentAllGatherReduceScatter(&deviceComm, &cfg, stream);
```

- `agCount` 和 `rsCount` 都按每个 rank 的元素数计。`agOffset`、`rsOffset` 按窗口起点的字节数计。每个窗口需容纳所有 rank 的分片，分片字节数、偏移和指针至少 4 字节对齐，建议 16 字节对齐。所有缓冲区互不重叠。
- Check 是本地预检。多进程调用方在启动前通过 CPU 控制通道交换预检结果和顺序、CTA 数、类型、归约、长度及偏移。任何 rank 失败时整组跳过，避免其他 rank 等待缺席者。示例在单进程内对每张 GPU 先完成预检。运行中某个 rank 故障仍需上层中止整个作业。
- 同一次 launch 使用一组 CTA，每 CTA 256 个线程。按设备 opt-in 上限减去静态共享内存预留动态共享内存，核对 CUDA 保留量后占满一个 SM 的共享内存配额。所有 CTA 组成一个 cluster。第一阶段原生结束 barrier 返回后，所有 CTA 做一次 `cluster.sync()`。每个 rank 的 CTA 0 全体线程使用独立槽位执行跨 rank 的 acquire/release barrier。第二次 `cluster.sync()` 放行第二阶段。资源不匹配时拒绝启动，运行期间需给整个 cluster 留出调度机会。
- 不要把直接 launch 放进 NCCL group，不要让多个在途 launch 并发复用同一组 barrier。注册窗口、设备通信器和缓冲区都需保留至 stream 完成。AG/RS 全部完成后 CTA 退出，GEMM 是否接手空闲资源还取决于未调度任务。

## FSDP3 逐层通信

用包含 `fsdp3_persistent_kernel_rs_ag` 和 `fsdp3_launch_comm_first` 的 Megatron-LM，将 `MEGATRON_LM_DIR` 指向该 checkout。未设置时启动脚本优先使用 Bridge 同级的 `megatron-lm`。升级旧实验版时请指定新的 `--dest`，再把 `FSDP3_PERSISTENT_NCCL_LIB` 指向其 `libnccl.so.2`。训练入口会检查实际加载的动态库和新增符号，不能使用旧版库。

```bash
cases=examples/scale-down/01-analyse/04-fsdp3-comm/07-fsdp3-multimem
bash "$cases/01_baseline.sh" --persistent --launch-comm-first
bash "$cases/02_tp_with_fsdp3.sh" --persistent --launch-comm-first --bf16
```

- 两个选项独立，默认都关闭。02 的 DDP 对照始终不打开它们。可以用 `--dry-run` 预览命令。
- `--persistent` 对应 Megatron-LM 的 `--fsdp3-persistent-kernel-rs-ag`。FSDP3 用注册池中的实际地址和子区间偏移调用 `ncclPersistentReduceScatterAllGather`，RS 先执行，AG 随后执行。按相同通信组逐桶配对，使用 `NCCL_SYM_CTAS`（缺省 2）。在这一批通信完成后，通信流才对梯度分片做累加。手动注册完成前、首尾没有可配对操作或没有反向预取时，独立提交对应通信。要求同一个支持 LSA multimem 的 DP 组，至少三张卡，GPU 常驻且关闭 CUDA Graph。
- `--launch-comm-first` 对应 `--fsdp3-launch-comm-first`。计算流等 NCCL 2.32 的 launch completion event。单独的 AG 和 RS 分别发出事件，融合时只有一次 kernel launch，因此只发一个事件。CUDA 的调度是尽力而为，检查实际重叠需看时间线。消费参数与回收梯度缓冲仍等待各自的完成事件。
- 新路径直接借用 PyTorch NCCL communicator，要求 PyTorch 后端提供 `_comm_ptr()`。保持每个 rank 的通信顺序一致，不在同一 communicator 上并发发起其他未排序的操作。直接调用不经过 PyTorch Work watchdog。

## Nsight Systems 时间线

每个 CTA 由 warp 0 的 lane 0 在原生函数开始前和结束同步返回后读取 `%globaltimer`，将两段之间的时间单独列为 `PHASE_SYNC`。每个在途 launch 需要单独分配 `ctas` 行设备端 `ncclDevPersistentAgRsTrace_t`，也可传空指针走无打点版本。

以下示例使用已通过 `--host-test` 或 `--smoke-test` 编译的程序，需使用新的输出文件名。

```bash
repo=nccl/nccl-2.32.3-persistent-multimem-ag-rs
export LD_LIBRARY_PATH="$PWD/$repo/build/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
nsys profile --trace=cuda,nvtx -o pair "$repo/build/persistent-ag-rs-smoke" 2 \
    --ctas 2 --order rs-ag --ag-type bf16 --rs-type bf16 --op sum --trace-csv pair.csv
nsys export --type sqlite -o pair.sqlite pair.nsys-rep
python3 "$repo/docs/examples/06_device_api/07_persistent_multimem_ag_rs/phases_to_nvtxt.py" \
    pair.sqlite pair.csv pair.nvtxt
ImportNvtxt --cmd merge -i pair.nsys-rep -n pair.nvtxt -o pair-marked.nsys-rep
```

转换器使用 Python 3.10+ 标准库和 Nsight Systems 2026.6 的实验性 `TIME_DOMAIN`、`TIME_SYNCHRONIZATION` 表，将每张卡的 HwPtimer 转换为 SessionNs。只用于同一节点、同一次完整采集的示例输出。工具会核对 GPU UUID、kernel 数量、CTA 集合、SM ID、阶段顺序和跨度。默认时钟容差为 0 ns，只有在量化了校准误差后才建议显式指定 `--tolerance-ns`。缺少校准数据或对应 kernel 时中止，不直接比较不同 GPU 的原始读数。

合并报告里的行是各 CTA 的软件标记，覆盖原生入口与结束同步。它们不代表每条 warp 指令的执行时间。测试程序的初始化、数据准备与校验也会出现在时间线上，不能用整个程序耗时评价重叠性能。
