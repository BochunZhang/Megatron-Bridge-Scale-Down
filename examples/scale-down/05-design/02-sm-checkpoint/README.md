# SM 让出时延与前台并发

单进程、同机 2–8 卡，同一 NVLink multicast 域。使用 CUDA 13、cuBLAS 和 NCCL 2.32.3 的 device API。默认复用 01-bitmap 的 GB200 SDK，其他安装可设置 NCCL_HOME 指向带 include 和 lib 的构建目录。需指定匹配 GPU 的 ARCH。以下命令从 Bridge 根目录运行。

```bash
export GPUS=2 REPEATS=30 DELAY_NS=20000 ARCH=sm_100
d=examples/scale-down
bash "$d/05-design/02-sm-checkpoint/run.sh"
bash "$d/05-desgin-scenario/01-local-pause/run.sh"
bash "$d/05-desgin-scenario/02-global-pause/run.sh"
bash "$d/05-desgin-scenario/03-sm-checkpoint/run.sh"
```

可加 DRY_RUN=1 预览，OUT 指定新的结果目录。默认目录为 results/scale-down/05-design/02-sm-checkpoint 下的独立子目录。每个操作预热一次，再重复采样。每卡 128 MiB 分片，分别执行 BF16 AG、RS，每卡 2 CTA，每 CTA 1 控制 warp 和 7 数据 warp，每轮每线程最多 8 个 16 B pack。布局固定，未使用 NCCL 自动选型。

## 时序与验收

后台 Graph 先提交。rank 0 的另一条非阻塞流上，单线程自旋 kernel 等所有 CTA 就绪，延迟 DELAY_NS 后在末尾发信号。此处采用独立 CUDA Graph，测试不运行 FSDP3 训练，无层边界、反向或 TE SM margin 设置。自写 RMSNorm 前向按行分配 CTA，后台两 CTA 先驻留。启动时需有足够资源并发执行控制流。

| 入口 | rank 0 前台顺序 | 其他 rank |
|---|---|---|
| 时延 | 让出 → 同流后继打点 → 清位 → 重发 | 继续通信 |
| 01 | local +1 → 等本卡停发 → FP32 RMSNorm 2048×2048，单位权重 → local -1 | 继续通信 |
| 02 | global +1 → 等全部 CTA 停发 → 独立区域 16 MiB NVLink multicast 广播 → global -1 | 经 bitmap 停发与恢复 |
| 03 | 让出 → 同流后继打点 → cuBLAS SGEMM 2048³ → 清位 → 重发 | 继续通信 |

时延与 03 的重发 Graph 由外部预先排在同一后台流上，旧 kernel 退出后才能执行。普通暂停不重启。每轮校验全部后台输出、前台输出、最终计数与 bitmap、每个 CTA 的启动次数和进度。受影响 CTA 必须在传输中途停下，重启轮次等于断点。未受影响 CTA 不得暂停。等待 ready/ACK 超过 2 秒触发 trap。信号到达太晚或没有实际并发均不能作为有效样本。

## 时间口径

samples.csv 每行对应一个通过校验的样本。只比较 rank 0 的 %globaltimer，单位 ns。

- signal_to_complete_ns 从发信号前到 rank 0 观察到全部目标 CTA 的 ACK（局部 2 个，全局 2 × 卡数）或让出后的同流后继打点。包括确认传播和调度，是完成时延上界。
- signal_to_seen_ns 从自旋末尾写信号前，到首个控制 warp 检测请求。
- seen_to_saved_ns 从首次检测到最后一个 CTA 排空并发出断点写入。包含 CTA 间检测偏差。
- seen_to_successor_ns 从首次检测到旧 kernel 同流后继的首个打点。**这是让出 SM 的可观测上界**，包含退出和后继调度时间。普通暂停此列填 0。需要更精确的 kernel 结束时间时可另采 GPU timeline。
- foreground_window_ns 为等待完成或后继打点之后至恢复指令之前的窗口，包含调度间隙。纯时延模式中没有前台负载。
- cta.csv 保存各卡各 CTA 的本地时间戳、断点、恢复轮次与启动次数。不同 GPU 的时钟未校准，不能跨卡相减。inputs.txt 和 linked.txt 记录来源与链接信息，验收要求 exit.rc 为 0。

[控制协议和续传限制](../persistent-kernel-with-pause/README.md)

## 优化版本对照

单项脚本默认 VARIANT=parallel8。运行整组对照时，compare.sh 默认用四卡顺次执行五个版本，也可按参数挑选。每个版本执行上述四个场景，结果放到独立目录，最后在仓库根目录生成 ZIP。

```bash
bash examples/scale-down/05-design/02-sm-checkpoint/compare.sh base8 fast8 parallel8
```

| VARIANT | 每线程每轮 pack 数 | 传输和控制 |
|---|---:|---|
| base8 | 8 | 原始逐包读写和两次 CTA 同步 |
| fast8 / fast4 | 8 / 4 | 整轮独立读之后批量写，两份交替的共享状态，每轮一次常规同步 |
| parallel8 / parallel4 | 8 / 4 | 在 fast 基础上提前读取 bitmap，与两次本地计数读取并行 |

parallel 的运行态先做别名 fence 和系统作用域 relaxed 读。发现非零位图或已经暂停时，仍以 acquire 读取确认远端状态。本地请求优先，bitmap 不承载数据发布。排空时的系统 fence、ACK、断点保存和尾块检查保持不变。交替状态索引每轮翻转，含停发轮次，避免停发时重复覆盖同一个槽。

samples.csv 新增 max_rank_span_ns。每卡从 ready 后首个 CTA 打点到最后一个 CTA 完成，取四卡中的最大时长。计入期间的前台操作、停发和续传，不含初始化和输出校验。它衡量整项任务耗时，不等于无干扰峰值带宽。stdout.log 保留 NCCL 输出。
