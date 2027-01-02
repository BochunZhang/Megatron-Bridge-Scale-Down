# 同一通信内核下的三种前台负载

从 Bridge 根目录运行 `bash examples/scale-down/05-desgin-scenario/run.sh`。三个子目录的 run.sh 可单独运行。默认单机四卡 GB200，沿用 01 的 NCCL 2.32.3 SDK。一次编译，AG 与 RS 各实例化一份统一通信内核，所有场景的控制器均轮询两个本地计数器和 bitmap。CTA 数读取对应 STMC 和 LDMC 的 NCCL Graph。每 CTA 使用一个独立控制 warp 和 15 个通信 warp，每个数据 warp 独立在 4 KiB 边界检查共享状态。

| 场景 | 前台负载 | rank 0 的操作 |
|---|---|---|
| 01 | FP32 RMSNorm 2048×2048 | 本地计数加一，算子后减一 |
| 02 | 默认 128 MiB（BROADCAST_MIB 可调）NVLink multicast 广播到四卡独立区域 | 全局计数加一，CTA 0 发布 bitmap，前台结束后清除请求 |
| 03 | cuBLAS SGEMM 2048³ | 设置本地最高位，旧 kernel 保存每 warp 断点并退出，同流执行 GEMM、清位和重发 |

后台为每卡 128 MiB BF16 分片。每组预热后轮换执行前台独跑、并发不干预、并发控制三种回放，每种 REPEATS=30 次。并发时自旋 kernel 等本卡全部 warp 首次发送后再等 DELAY_NS=20000 ns。01、02 不等待暂停 ACK。03 采用同流顺序确保退出后执行 GEMM。逐次检查前后台全部输出、请求和 bitmap 清零、受影响 warp 的停发与续传游标、其他 warp 未停发及全部最终进度。每次只有一次请求，不测试嵌套或同时触发。独立 CUDA Graph 微基准不涉及训练层、FSDP3 或 TE SM margin。

samples.csv 中 trial 0/1/2 对应独跑、并发、控制。foreground_ns 为前台前后两个打点的窗口，包含调度间隔。start_ns 自发信号前到前台前置打点，03 用它作为让出 SM 的上界。local_stop_ns 为本卡最后一个 warp 停发，不能证明链路排空。stop_lo_ns、stop_hi_ns 为所有目标 warp 停发估计区间。first_lo_ns 和 all_hi_ns 从清位前到恢复后首个和全部 warp 发完首块的估计下界和上界。02 用回放前后各 32 次握手的最小 RTT 区间包络估计跨卡偏移，其他场景使用本卡时间。bg_cta0_ns 仅为信号至本卡 CTA 0 数据结束的相对时间。所有时间字段以 ns 存储，summary.txt 按 µs 报中位数。ZIP 在仓库根目录，原始目录在 results/scale-down/05-desgin-scenario 下。

默认 BITMAP_01=1 复用 01 的 relaxed.sys 组播与 volatile 副本读取，不使用显式 alias fence。这是电平控制实验，不提供对其他数据的发布保证，也未证明所有架构上的别名一致性。BITMAP_01=0 使用带 alias fence 的 release 组播路径。compare.sh 先运行默认全组，再以 16 MiB 前台广播单独复测全局暂停。若前台先结束、停发过晚或有 warp 漏看请求，保留失败目录，不算作通过。

## 三合一带宽

`bash examples/scale-down/05-desgin-scenario/run.sh bandwidth` 在同一进程内按 NCCL、quiet、trace 的顺序交替回放。quiet 关闭时间戳和就绪计数，trace 使用三个场景实际调用的内核。两者均保留全部控制逻辑，不发送请求，不启动前台负载。按 02/03 的口径统计 GPU 0 NVLink RX、TX 用户数据，保留原始 Nsight 报告于开发机。归档中 bandwidth.csv 每行对应一次回放，kernel_ns 为完整内核时长，带宽使用完整落入内核的采样区间。

## 融合 AG + RS 的 --mbarrier 模式

从 Bridge 根目录执行。单机四卡 GB200，默认每项预热一次、正式 30 次。原单方向测试不加参数即可。两种布局的流量与计算量不同，不能用单方向 NCCL 带宽作为融合版的分母。

```bash
d=examples/scale-down
bash "$d/05-design/01-bitmap/gb200.sh" --mbarrier
bash "$d/05-design/02-sm-checkpoint/run.sh" --mbarrier
bash "$d/05-design/03-local-pause/run.sh" --mbarrier
bash "$d/05-desgin-scenario/run.sh" --mbarrier
bash "$d/05-desgin-scenario/run.sh" bandwidth --mbarrier
```

以上五步也可一次运行 `bash examples/scale-down/05-desgin-scenario/suite.sh --mbarrier`。三个场景子目录各自的 run.sh 和 compare.sh 也接受 --mbarrier。DRY_RUN=1 只预览。独立 01 测一次全局置位与恢复，采用 spin 末尾写入，不包含原 A–E 注入矩阵。独立 02 和 03 只轮询本地请求。独立测试用 100 µs 占位核且不等待停发 ACK，另采一轮带宽。三个前台场景共用三合一控制器。

[配对实现](paired.cuh) 复用 07 的 tileIndex、读写和 release/acquire 指令，默认 10 CTA，MBARRIER_CTAS 可指定 1–12，每 CTA 有 8 对 AG/RS warp 加 1 个控制 warp（544 线程）。每方向每卡 128 MiB 分片，两套独立输入输出。每对在 4 KiB tile 读后写前汇合，不做逐轮 CTA 同步。AG leader 将决定写入交替的两个共享槽，两个 leader 在同一 phase 取同一决定。普通暂停保留已读寄存器，恢复后继续写。让出时先写完当前 tile，再保存下一步，重新 launch 后重新初始化 mbarrier，按相对断点的步数从 parity 0 开始。每次验证两个方向完整输出、同对断点和续传步号一致、每个通信 warp 完成分配给所属 CTA 的步数。停发时间不表示链路排空。

融合输出用 ag_rs 标识。独立模式 trial=2，start_ns 只有在 02 中才表示让出 SM 的时间上界。带宽采用同一采样口径，raw 和 loads 分别为 07 原始 512 线程无汇合与有汇合路径，quiet 和 trace 为 544 线程 mbarrier 控制器无探针与有探针。raw 对 loads 可看配对代价，loads 对 quiet 包含增加一个 warp 和轮询的综合影响。结果名以 mbarrier 开头，带有场景编号和独立模式编号，config.txt 记录实际开关。

四卡用 `bash examples/scale-down/05-desgin-scenario/sweep.sh` 测 4、8、10、12 CTA，按 trace 两方向中位带宽的较小值选档，然后执行独立和场景测试。固定 128 MiB 分片，每 CTA 处理 floor(4096 / CTA 数) 步，前 4096 % CTA 数个 CTA 各多一步。同一对 warp 的步数始终相同。单独执行 `MBARRIER_CTAS=12 bash examples/scale-down/05-desgin-scenario/suite.sh --mbarrier` 可指定 12 CTA。
