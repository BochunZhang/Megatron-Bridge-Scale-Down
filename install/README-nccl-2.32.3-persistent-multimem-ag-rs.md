# NCCL 2.32.3 Persistent Multimem

补丁基于 NCCL `v2.32.3-1`（`12df1a11afad322be5a204a2db890161cbf8131d`）。入口 `ncclSymkDevKernel_Persistent_Multimem_Kernel` 在一个 CTA cluster 上持续消费有序队列。队列为空时等待新任务，收到退出标志并处理完最后一个任务后退出。普通 NCCL 集合通信的调度保持原样。

## 构建与验证

安装脚本和参数名沿用之前的版本。新 ABI 取代固定 RS/AG 接口。请给旧安装保留原目录，用 `--dest` 另建干净的 checkout，并让 Bridge 和 Megatron-LM 同步升级。CUDA 13、Python 3、Linux。

```bash
installer=install/install-nccl-2.32.3-persistent-multimem-ag-rs.sh
dest="$PWD/nccl/multimem-queue"
bash "$installer" --dest "$dest" --arch sm_90 --jobs 8 --host-test
bash "$installer" --dest "$dest" --arch sm_90 --check-only --smoke-test 2 \
    --order both --ctas 2 --ag-type f8e4m3 --rs-type bf16 --trace-csv smoke.csv
export FSDP3_PERSISTENT_NCCL_LIB="$dest/build-sm_90/lib/libnccl.so.2"
```

- `--patch-only` 只检查源码并打补丁。`--host-test` 检查库符号、参数拒绝和示例程序。SM100 用 `--arch sm_100` 和 `build/lib`，补丁内核单独编译成 SM100a。
- `--smoke-test 2|4` 在同一 NVLink 域运行。每次 launch 以容量 2 的队列执行 4 项工作。程序在未关闭队列时读取完成序号，再复用槽位。核对所有输出、尾部、原始计时、关闭后的拒绝行为。两卡示例显式创建带 multimem 资源的 device communicator，训练借用 NCCL 的 symmetric communicator，要求同组至少三卡。
- `--order rs-ag|ag-rs|both` 选择测试顺序，`--ctas 1|2|4|8` 选择 cluster 大小。测试中的第一组类型由 `--ag-type`、`--rs-type` 和 `--op` 指定，第二组为 BF16 AG 和 BF16 MAX RS。支持 `bf16`、`f16`、`f32`、`f8e4m3`、`f8e5m2`。必须保证 cluster 能在设备上同时驻留。

## 动态提交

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

每次启动最多提交 2³¹−1 个任务。退出位与最后发布的序号共用一个字，避免读到过期的空队列状态。设备在所有 CTA 的数据与计时写入可见、阶段间跨 rank 同步完成后发布序号。各 rank 必须保持任务类型、顺序、元素数、对称偏移和运算一致。队列只保证同一 launcher 内的顺序，调用者负责在启动前排好数据依赖，动态追加时也必须保证相应输入已就绪。等待的 ticket 不能依赖同一等待流上尚未完成的工作。

- AG 使用 `ncclSymkRun_AllGather_STMC`，按字节复制。count 是每卡输入元素数。RS 使用 `ncclSymkRun_ReduceScatter_LDMC`，count 是每卡输出元素数。FP16、BF16 支持 SUM/AVG/MIN/MAX，FP32 支持 SUM/AVG。FP8 RS 的 SUM/AVG 需要 SM100a 构建和支持的 GPU。其他组合在提交前拒绝。AG 输出和 RS 输入要求注册对称窗口，分片字节数与地址至少 4 字节对齐，每个任务输入输出互不重叠。
- 使用非阻塞流。关闭 CUDA Graph 和 `CUDA_LAUNCH_BLOCKING`，不要设置 `CUDA_DEVICE_MAX_CONNECTIONS=1`。每个 grid 独占同一 LSA team 的前 `ctas+1` 个 barrier 槽位。在所有 rank 关闭前不得执行设备同步、同步分配或等待 grid 结束。避免与其他使用相同 barrier 的操作并发。保留窗口、输入、输出、启动事件和队列直到相应访问全部结束。
- `started` 是启动事件，首次提交消费者等待之前不要用另一 grid 重录它。任务完成通过独立序号通知。原生 CTA 内部阶段之间有 cluster 和跨 rank 同步。实际并发度仍由 GPU 调度决定。

## FSDP3

```bash
cases=examples/scale-down/01-analyse/04-fsdp3-comm/07-fsdp3-multimem
bash "$cases/01_baseline.sh" --persistent --launch-comm-first
bash "$cases/02_tp_with_fsdp3.sh" --persistent --launch-comm-first --bf16
```

`--persistent` 仍对应 `ddp.fsdp3_persistent_kernel_rs_ag`。手动注册之前走预热路径。注册后，每次 gather 或 flush 在同一通信流上按顺序提交所有精度的 RS，再提交所有 AG。同一 communicator 的连续任务共用一个 grid，允许单独一类操作。每次调度关闭队列，避免常驻空转跨越训练步、同步点和 profiler 边界。梯度累加流在第 i 个 RS 完成后就能执行对应的 add，并记录该桶的回收事件。参数使用等待通信流的 grid 完成事件。可选 `--launch-comm-first` 让计算流只等本次调度的第一次启动。

## Nsight Systems

每个 CTA 的线程 0 在执行 device 函数前后读取 `%globaltimer`。时间覆盖该函数内部同步，额外的跨任务同步不算入任务。Bridge 的 nsys 入口自动为采集区间写 `multimem/rank-*.csv`，按 GPU UUID 通过 `TIME_DOMAIN` 和 `TIME_SYNCHRONIZATION` 校准到报告时钟。每个 grid 匹配同一 GPU 上的启动次序，严格核对 CTA、序号、先后关系和 kernel 边界。保留原始报告，生成 `multimem/tasks.nvtxt`。装有 ImportNvtxt 时自动生成 `multimem/tasks.nsys-rep`，在 Persistent multimem tasks 下按 rank/CTA 查看。NVTXT 标签使用原生 device 函数名，精度、操作、层号等见 CSV。

训练报告旁有 `launch.json` 时，标注脚本会按每个 AG 任务的精度着色。搜索绿色的 `FP8 AllGather` 或橙色的 `BF16 AllGather` 即可定位，标签保留原生函数名。蓝色 RS 保持原标记。对 `fp8-linear-fp8-dpa` 配方的 FSDP 参数 AG，`dtype=1` 是 FP8 权重的字节存储，`dtype=9` 是 BF16。其他配方的字节存储不会自动标为 FP8。各任务的 CTA 和时间区间保持不变。

也可从**同一次**采集手动重建。使用新文件名，不能跨 GPU 直接比较原始计数值。省略 `--launch-json` 可保留原来的纯函数名标注。

```bash
nsys export --type sqlite --output run.sqlite run.nsys-rep
uv run --no-sync python install/multimem_to_nvtxt.py run.sqlite run.nvtxt multimem/rank-*.csv --launch-json launch.json
ImportNvtxt --cmd merge -i run.nsys-rep -n run.nvtxt -o marked.nsys-rep
```

冒烟测试使用同次采集的 `smoke.csv` 代替 `multimem/rank-*.csv`，并省略 `--launch-json`。工具依据 Nsight Systems 2026.6.1 的实验性校准表，缺失或异常时直接报错。
