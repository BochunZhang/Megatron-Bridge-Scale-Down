# 02 · 让出 SM 与断点续传

在 Bridge 根目录执行 `bash examples/scale-down/05-design/02-sm-checkpoint/run.sh`。默认单机 4 卡 GB200，NCCL 2.32.3 SDK 和 01 相同，使用 CUDA Graph。每卡 128 MiB，BF16 AG STMC 和 RS LDMC SUM。独立微基准无训练层、TE RMSNorm 或 FSDP3 配置。

每个 CTA 有 15 个数据 warp 和一个独立轮询本地请求的控制 warp。每个数据 warp 单独处理交错分配的 4 KiB tile，8 × 16 B/线程，保留 NCCL 的 32 MiB rank 偏移。主循环没有 CTA barrier 或系统 fence。仅在启动和结束协调 CTA，保留集合通信的 LSA 入口和出口。无 bitmap、跨卡暂停或停发 ACK。

rank 0 等本卡所有数据 warp 发完第一块，延迟 DELAY_NS（默认 20000 ns）再置位。每个 warp 在 tile 边界保存下一个逻辑 tile ID 并退出。其他 rank 继续通信，最终等待 LSA close。旧 kernel 退出时保存 barrier epoch，预先排队的同流后继保持 100 µs 后清位，重发相同布局并跳过 open，最终与其他 rank 配对 close。验证逐 warp 游标、停发与恢复顺序、尾块和所有 rank 全量输出。测试单次中途请求，不能在未恢复时将窗口或 communicator 用于下一次操作。

## 02 和 03 的公共指标

- timing.csv 来自独立的无 profiler 回放。stop_ns 从发信号前到本卡最后一个数据 warp 在 tile 边界看到停止状态。它不能证明链路排空。02 的 exit_ns 到同流后继起始打点，含调度开销，是 SM 让出的可观测上界。03 不退出，忽略此列。
- first_issue_ns 和 all_issue_ns 从清位前到首个和最后一个数据 warp 分别发完恢复后的第一块。02 含重新启动，03 为原地恢复。它们不测物理 SM 分配时刻。
- bandwidth.csv 交替运行标准 NCCL 和无信号自定义 kernel。直接读取 NCCL Graph 中的 grid 并复用，要求 512 线程和相同 CTA 数。Nsight Systems 检查 STMC/LDMC 和实际 grid。按 GPU 0 的完整 kernel 内采样区间计算 NVLink RX、TX 各方向 Requests + Responses 用户字节除以时间，单位十进制 GB/s，不含协议字节。保留零流量区间，排除跨边界区间。
- 默认各预热一次，REPEATS=30。原始文件在 results/scale-down/05-design 下对应目录，项目根目录生成仅含结果与日志的 ZIP。旧版 CTA 级实现见 ../legacy-cta。

### 可选的四卡融合测试

GB200 入口加 `--mbarrier` 可切换到默认 10 CTA、每 CTA 8 对 AG/RS warp 和 1 个控制 warp 的融合测试。[命令、独立功能范围及带宽对照](../../05-desgin-scenario/README.md#融合-ag--rs-的---mbarrier-模式)。
