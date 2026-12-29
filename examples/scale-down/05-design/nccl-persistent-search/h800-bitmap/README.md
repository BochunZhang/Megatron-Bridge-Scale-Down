# H800 persistent AG / RS 位图暂停与断点续传

## Shared15 V4 带宽下降到一半的时间

提交参数追加 `--t50`。单机四卡 BF16，每卡 128 MiB，1–4 CTA，AG 和 RS 分开。保留 CUDA Graph、通信优先、同一回放中本地 flag 与组播位图的发布和清除、10 秒超时及完整输出校验。独立测试没有模型层和 RMSNorm，不适用层间强同步和 SM margin。V4 不使用别名栅栏，仅用于诊断。每个数据 warp 发完 4 KiB 后由 leader 反复检查共享状态及周期。每 CTA 的控制 warp 持续读本地 flag 和位图，仅在状态变化时写 shared。

每档 CTA 先跑 30 轮无 Nsys 测试，扫描 0、256、512、1024、1536、2048、2816、4096、8192、16384 cycles。轮内共用 250–300 µs 触发延迟并打乱档位。无置位 CUDA Event 测 BusBW，按 384 MiB 除以各卡最大时长。记录对同轮 V4 零档的比值和 Raw16 零档带宽。暂以保留 95% 为筛选线。置位回放中同时跟踪 GPU 0 CTA 0 写共享状态到 worker 观察的同卡间隔，以及用前后握手校时的每卡和全组时间。业务为异步 500 µs 合成负载，不等 ACK。控制线程用 globaltimer 夹住共享写，写后标记给出延迟下界，写前标记给出上界。

每档 CTA 另采 8 次短报告，每份包含全部周期和两个方向。Nsys 请求 200 kHz，用 UUID 将每卡对应到计数器，AG 看 NVLink RX 请求用户字节，RS 看 TX 响应用户字节。以同一控制流上的 waitWorkers 结束和 foreground 开始夹住写入，使用 Nsys SessionNs。基线取写前 100–10 µs 的有效速率中位数。连续三窗不高于基线一半，取第一窗作为 T50 的采样范围，另存第三窗结束的确认时间。要求清位后恢复，缺样、空基线及未下降均单列。四卡总和按 GPU 0 时间窗加权，另报各卡 T50 和四卡最晚值。区间只描述起点与采样分辨率，不能保证真实瞬时越阈时间。每份报告按控制流执行顺序与同次采样匹配，未达到有效覆盖时检查原始报告，不填零。

GPU 作业保留四个 cta 目录的未采样结果及 p0–p7 报告、原始记录、日志和 capture.sha256。依赖成功的 CPU 作业导出 SQLite 后执行 `t50.py DIR`，生成 trials.csv、links.csv、summary.csv 和 results.sha256。实测 T50 与历史 TP 时长的比值只作时间预算，不能代替真实 TP 并发完成时间。

## 多 CTA 与控制 warp

在七个参数后加 `--warp`。单机 4 张 H800，每卡 128 MiB 分片，BF16 AG 与 RS SUM 分开测。每卡依次启动 1、2、4、3 个 CTA，每 CTA 512 线程。3 CTA 只在探针构建的单任务 Plan 放行，核对实际图节点的 grid、block 和 cluster。每个 CTA 使用自己的 LSA 屏障槽，所有 warp 在分工前和结束后共同同步。数据按 warp 编号乘 CTA 数再加 CTA 编号交错分配，逐 warp 检查尾块和续传游标，逐元素验证输出。

| 路径 | 数据 warp | 检查方式 |
|---|---:|---|
| raw16 / raw15 | 16 / 15 | 原始 Plan / 同样传输原语但空出最后一个 warp |
| clock15 | 15 | 保留数据循环内的同步、计时和判断，跳过状态读取 |
| static15 | 15 | 只读固定为零的 CTA 共享标志 |
| direct16 / direct15 | 16 / 15 | 每个通信 warp 的 leader 读取本地 flag 和 bitmap |
| shared15 | 15 | 最后一个 warp 的 lane 0 轮询全局状态，变化时以 block 作用域 release 写入共享标志，数据 warp 以 acquire 读取 |

后三种布局各测下面的 V1–V4，只有 CTA 0 的指定 leader 发布本卡位。控制 warp 等本 CTA 数据 warp 全部结束且状态空闲后退出。业务流仍由 GPU 0 发出一对 Stream Write，中间是 500 µs 合成负载，不等暂停确认。连续阻塞 10 秒触发异常。保留 CUDA Graph、通信优先和 L2 优先窗口。无模型层或 RMSNorm，层间 strong sync 和 SM margin 不适用。V2–V4 为内存顺序诊断，不能据此批准生产使用。

每个方向测 0 和 16,384 cycles，预热一次后做 30 轮。相同 CTA、方向和周期内输入及抖动配对，随机打乱布局。每轮各模式先做 CUDA Event 无置位计时，数据循环关闭逐块时间戳，保留检查计数。动态布局再做插桩的置位回放。共 7,680 次无置位和 5,760 次置位。每个 `ctaN` 目录保存 `events.csv` 和 `flag.csv`。在运行根目录用 `analyze.py DIR --warp` 汇总，时间差为本模式减对应 reference。重点比较 shared15 与 direct15、direct16 与 raw16、static15 与 clock15。前者还需要结合 raw15、raw16 评估少一个通信 warp 的代价。

报告四卡 AlgBW（512 MiB / 时间）、BusBW（384 MiB / 时间）和分片吞吐（128 MiB / 时间）。BusBW 是等效带宽。暂停统计按每次回放的最晚通信 warp 计算，时钟与漏检限制同下。共享读取只代替控制状态读取，通信数据仍走原来的 STMC / LDMC。各 CTA 配置独立启动，不同时重叠。历史版本的插桩及布局不同，使用本次同一二进制内的配对结果做归因。

## 四卡 Alias Fence 对照

在七个提交参数后追加 `--fence`。仅限独立探针，V2–V4 用于验证性能与发现异常。即使没有漏检，也不能证明省略别名栅栏符合 PTX 内存模型。训练路径保持原样。

| 模式 | 组播 OR/AND 前后 Fence | 每次读取前 Fence | 位图读取 |
|---|---|---|---|
| V0 | 无发布 | 无 | 原始 Plan，无位图 |
| V1 | 保留 | 保留 | Acquire |
| V2 | 保留 | 关闭 | Acquire |
| V3 | 保留 | 关闭 | Volatile |
| V4 | 关闭 | 关闭 | Volatile |

沿用下方 GPU 0 写 flag 测试的四卡图启动、通信优先、双变量、无主机轮询和 10 秒保护。独立通信实验无训练层，RMSNorm 与层间同步不适用。本地 flag 始终使用 Acquire，组播更新始终使用 release.sys。在同一二进制中按方向和周期随机排列五组，每轮使用相同输入及触发抖动。每组先用 CUDA Event 测无置位回放，V1–V4 随即执行一次真实异步置位和清位。每条件预热一次再测 60 轮，共 2,400 次无置位及 1,920 次实际请求。

根目录 `events.csv`、`trials.csv` 保存无置位的每卡和逐次时间，`summary.csv` 合并吞吐与暂停结果。吞吐按 128 MiB 除以各卡最大回放时间的中位数计算，相邻版本耗时差按轮配对。每个 `v1` 至 `v4` 子目录单独保存 `flag.csv`、逐次和汇总。实测漏检、不确定或晚停、明确提前恢复均不计入有效延迟，单列计数。`and_to_next_ns` 从发布者准备清位到最后一个 warp 的首次续传标记。V0 无暂停请求，相应列留空。

## GPU 0 写本地 flag 到全组停发

在七个提交参数后追加 `--flag`。单机 4 卡，每卡 1 CTA、16 warp，分片 128 MiB。通信以 CUDA Graph 和 RecordFirst 启动，保留 LSA 同步。独立通信实验不含模型层和 RMSNorm，层间 strong sync 和 SM margin 不适用。两个方向各测 0、2,816、8,192 和 16,384 cycles，每个条件预热一次后测 60 轮。周期内连续读取本地 flag 和位图，暂停期间不读主机标志，连续阻塞 10 秒即 trap，保留错误并终止测试。

等全部 warp 各发出首块后，GPU 0 的独立非阻塞流抖动 10–50 µs，执行 `cuStreamWriteValue32(1)`、约 500 µs 的合成占位 kernel 和 `cuStreamWriteValue32(0)`。控制流在通信图外提交，不等待暂停 ACK。每卡只有线程 0 能在本地 flag 边沿执行组播 OR 和 AND 清位。flag 与 bitmap 在同一 256 B L2 优先保留窗口的不同缓存行，只有位图使用组播地址。该实验限单次早期请求，未覆盖发布 warp 提前结束或多次并发请求。

驱动写操作没有返回 GPU 时间戳。以写入前的就绪 kernel 末次读表为下界，以业务 kernel 开始和发布者观察到 flag 后准备执行 OR 两者较早值为上界。保留每卡前后两组 32 次握手的校时包络。先做整数时间差，每次取全组最大，再汇总中位数和 P95。`write_span_ns` 为起点区间宽度，`*_lo_ns` 和 `*_hi_ns` 为联合计时区间，中心值使用时间戳中点估计。

主指标 `issue_tail_ns` 取置位后最后一批 STMC 或 LDMC 发出标记的正尾部，`stop_ns` 取全部 64 个 warp 进入暂停的最晚标记，均不代表 NVLink 在途数据已排空。保留 `flag.csv` 逐 warp 原始值。漏检和不能确认在业务结束前全组暂停的回放在 `trials.csv` 中标记，在 `summary.csv` 单独计数，不计入有效延迟。每次检查续传游标、全部输出及 flag 和位图复位。

## 四卡原始 Plan 与主机标志对照

追加 `--baseline`，沿用四卡短测的分片、CTA、CUDA Graph、通信优先和全量输出校验。没有训练层或 RMSNorm，层间 strong sync 与 SM margin 不适用。每次都不置位。在同一个 BF16 Plan 中，`raw` 将控制表设为空，零周期走 SymkUnpaced，非零周期走固定等待，均无核内探针。其余路径保留控制表。`clock` 跳过位图，`full` 执行完整读取。两者在每个 tile 前都读取 NCCL 的主机映射 abort 标志。后缀 `64gap` 仅在此诊断中将该检查改为每 64 个 tile 一次，可能延迟取消响应，发生等待重试时仍逐次检查。原始 Plan 与探针共用二进制，因此资源占用可能有别于独立编译的生产版。

每卡用同一流的一对 CUDA Event 包围单次图回放，按卡取最大时长，包含启动偏差和组同步。四档周期、两个方向、五种路径，每组预热一次后测 12 轮，共 480 次。每轮打乱策略顺序。每个 warp 均验证实际检查次数，`events.csv` 每卡记录一个代表 warp 的计数。每步耗时为回放时长除以 2,048。`64gap` 与各自逐块版本配对，其余与 raw 配对。零周期最适合拆分额外开销，带等待时各项可能重叠。

## 四卡 bitmap 读取成本

在七个参数后传 `--cost`。沿用下方短测的 4 卡几何、CUDA Graph、通信优先、L2 窗口及输出校验。独立 AG/RS 无训练层和 RMSNorm。全程保持本地位图为零，禁用发布流。每个 warp 都在原 tile 边界执行相同的等待和同步。按 `clock`（仅按周期等待）、`local`（普通全局读）、`acquire`（系统级 acquire）、`full`（别名栅栏后系统级 acquire）逐项比较。简化读取路径只用于无置位对照，不能用于跨卡通知。

每个方向和周期每轮随机排列四种路径，共 12 轮、384 次正式回放。零周期不空转。每次取四卡最长的本地 Plan 时长，除以每 warp 的 2,048 个 tile 步得到摊销时间。`summary.csv` 的 `added_ns_per_step` 为同轮相邻路径之差的中位数，clock 为参考零值。该值包含并发 warp、同步和通信影响，不能解读成单指令延迟。`cost.csv` 记录原始时间与读取次数。

## 4 卡和 8 卡的 pause 内轮询短测

在下文的 `submit.sh` 七个参数后加 `--smoke 4` 或 `--smoke 8`，每个作业使用独立的源码、SDK 和 allocator 构建目录。每卡仍为 1 CTA、16 warp、128 MiB 分片，完整消息分别为 512 MiB 和 1 GiB。保留 CUDA Graph、通信优先、原生 LSA 同步、位图 L2 策略和全量输出校验。独立通信测试没有训练层或 RMSNorm，因此不涉及层间 strong sync 或前后向 SM margin。

仅测驻留模式。每次发出 4 KiB 后，`poll` 等满 pause 再读位图，`continuous` 在等待期间连续读，`periodic` 在一次读返回后最多空转 1,024 cycles 再读，且空转只使用剩余的等待预算。后两种由 warp leader 一次计时，每次读到置位都立即进入原有的确认和等待清位流程。只有读到空闲且等待已到期才放行。首块前和零周期仍做一次边界检查，末块后没有下一块，沿用原等待。训练内核不编入探针。

每个方向测 0、2,816、8,192、16,384 cycles。每个条件预热一次，再做 12 轮配对测量。每轮打乱周期和策略顺序，交替 AG/RS，每个方向同一档的三种策略共用数据和触发抖动。每次先做无置位对照，再做真实置位，共 288 对正式回放。每轮都验证数据、位图复位和实际续传位置。

- `quiet.csv` 记录无置位时的每卡 Plan 起止时间和逐 warp 读取次数。`quiet_ns` 取各卡本地时长的最大值，`shard_GBps` 用每卡分片字节数除以该值，仅表示有插桩时的分片吞吐。`reads_per_tile` 可检查实际多读了几次，单次读取耗时也可能超过 pause。
- `warps.csv` 和 `summary.csv` 保留置位延迟、最后发包、ACK、恢复及校时区间。`effects.csv` 按轮计算新策略减同档 `poll` 的时间差，给出中位数和耗时更短的配对数。12 轮的 P95 只作初步观察。按各自卡数比较，避免把消息大小和卡数的变化归因于轮询策略。

## 默认的八卡断点续传测试

在一台八卡 H800 的 NVLink 域中，由 rank 0 在完整 128 个 warp 各自发出至少一个数据块后，请求整组暂停。这里的节点指一张 GPU 对应的 rank，未测跨主机网络。复用真实 Search Plan、BF16 STMC / LDMC SUM、组同步和实际图启动依赖。每次测量一个方向，每卡 1 CTA、512 线程，分片 128 MiB，完整数据 1 GiB。只在独立 `--bitmap-probe` 构建中编入计时探针。训练版的固定间隔和预录拆分逻辑保持独立。

## 测试口径

- 使用 CUDA Graph，`ncclMultimemPlanRecordFirst` 先启动通信。rank 0 的控制流等 ready，再等所有 warp 到达首块。暂停期间原有通信流不启动其他计算。独立集合通信测试没有模型层、优化器或 RMSNorm，前后向 SM margin 和 FSDP3 层间 strong sync 均不适用。每次回放使用原生 LSA 同步并验证全部输出。
- 每张 GPU 独占一个对齐的位图副本。在 CUDA Graph 的通信 kernel 节点设置 128 B access policy window，hitRatio 为 1，优先保留至 L2，预留上限 1 MiB。读回并检查设备配额及窗口。硬件仍可替换缓存行，不把策略设置当作实测命中率。
- 每组先预热，测 60 次配对重复。每轮打乱模式和 pause 顺序，交替 AG、RS 的先后。同一对共享 10–50 µs 的触发抖动。pause 为 0、512、1536、2816、5632、8192、16384 SM cycles，每个 4 KiB 块后等待。RS 在写回前等待。
- `poll` 让通信 CTA 驻留，清位后继续。`exit` 保存每个 warp 的下一 tile，执行跨 rank 收尾后退出。第二张图使用原缓冲区和实际保存的 tile 位置恢复。两种模式都先等全部 warp 确认，再保持至少 25 µs 后清位。每次验证 cursor、输出与位图复位。主机重新提交的开销计入 exit 的 resume，不能把它解读为纯硬件恢复时间。

## 时间与判定

以 rank 0 发出 multicast OR 前的 GPU 时间为原点。每个样本前后分别用 32 轮 GPU 点对点握手，保留每侧最小 RTT 对应的时钟偏移区间。计算采用两个区间的包络和中点。原始时间戳、各 rank 的偏移及上下界均保留。区间依赖样本期间时钟偏移没有显著超出两端观测。

| 字段 | 单位为 ns |
| --- | --- |
| `stop_ns` | 最后一个 warp 首次观察到暂停，主指标 |
| `issue_tail_ns` | 最后一组 STMC 或 LDMC 发出后的时间标记相对 OR 的正部，位于周期等待之前。不能代表链路上的全部在途数据已排空 |
| `all_ack_ns` | rank 0 收齐全部确认，单时钟，含回传和轮询 |
| `exit_ns` | exit 模式第一段的最晚 kernel 内部完成标记，未包含完整退出调度 |
| `resume_ns` | 从清位到所有 warp 各自完成首次续传发包的最晚标记 |

`warps.csv` 是原始数据，`trials.csv` 逐次取组最大值，`summary.csv` 给出中位数和 P95，`effects.csv` 以整轮配对重采样，报告各方向相对零 pause、AG−RS 和二者相对零值的差分。95% bootstrap 区间是描述性估计。比较时同时检查时钟不确定度、确认上界和次序效应。未分辨出差异不能证明等效。轨迹包含计时读数与确认写入，不能作为无插桩带宽或完整训练收益。

## 提交与监控

在全新共享目录中从 origin 检出 Bridge 的指定提交，按 `submit.sh` 参数传入已有 Hopper 工具链目录、Slurm 账户、分支与完整提交，以及 MCore 的分支、提交和 origin。脚本创建独立的 MCore 和上游 NCCL checkout，检查源版本和分配器路径，提交 CPU 构建与依赖成功的 GPU 测试。原生测试只加载 C++/CUDA 和 NCCL，MCore 只用于按仓库要求验证 allocator。源、编译产物和结果分别有清单。

查看 `build.id`、`gpu.id`、`slurm-*.out`、`stages-*.log` 和 `sdk/build-sm_90-bitmap-probe-persistent-search.log`。GPU 启动到 `BITMAP_MEASURE_START` 对应初始化，随后逐例输出 `TRIAL` 和 `VERIFIED`。成功需同时确认 Slurm 退出码、`BITMAP_OUTPUTS_VERIFIED`、结果校验与 `complete` 阶段。重试使用新目录，保留失败证据。
