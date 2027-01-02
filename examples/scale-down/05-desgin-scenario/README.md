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
