# H800 / GB200 融合 AG 和 RS 同步实验

在单机同一 NVLink 域内使用 4 或 8 张卡，一个进程控制所有 GPU，每卡一个 rank。使用 NCCL 2.32.3 Device API 和对称窗口，在一个融合 kernel 内运行 AG STMC 和 RS LDMC。每卡 AG 输入和 RS 输出各 128 MiB，BF16 SUM，4 卡时每卡完整张量各 512 MiB。AG 输出和 RS 输入无别名。每 CTA 512 线程，AG warp i 与 RS warp i+8 配对，主循环按 rank 错开 32 MiB，8 × 32 × 16 B 为一个 tile。

| 入口 | 每卡融合 CTA | 每卡 AG + RS warp | 每 warp 的 tile 数 | 每 warp 采样点数 |
| --- | ---: | ---: | ---: | ---: |
| H800 默认 | 1 | 8 + 8 | 4096 | 128 |
| H800 / GB200 `--sync4` | 4 | 32 + 32 | 1024 | 32 |

两个布局运行相同的 53 个配置。4 CTA 按 8 个 tile 一组轮流处理同一个分片。每个 CTA 在共享内存中独立维护 8 对 warp 的 mbarrier 或计数器，CTA 之间没有逐 tile 等待。每个 CTA 按自身编号与其他卡的同编号 CTA 在首尾使用独立的 LSA 屏障。原生 NCCL 双流对照使用 AG 4 CTA 加 RS 4 CTA，资源配置详见 [H800 原生对照](native4/README.md) 和 [GB200 入口](GB200.md)。

每次回放使用只有通信节点的 CUDA Graph，检查节点函数、grid 和 block。通信首先启动，无并行计算流。没有模型层或 RMSNorm，训练层间 strong sync 和前反向 SM margin 不适用。保留开头和结尾全 CTA 的跨卡 LSA 同步。每次运行前重写输入并污染输出，计时后逐卡逐元素检查两个方向。90 秒的主机保护用来终止可能卡死的单次回放。

## 53 个配置

除 raw 和 pause 外，每种方案比较 CTA 作用域 release/acquire 和 relaxed。仅 warp leader 操作同步对象，配合 warp 内同步。relaxed 只用于独立负载之间的节奏控制，不用于交付数据。下表中的读后和写后是程序中的指令位置，不能推断远端写可见或链路排空。

| mode | 方案 | param |
| --- | --- | --- |
| raw | 不调速 | 0 |
| pause | 每个 AG tile 写后按 clock64 等待 | 18 档 SM cycles |
| observe | 发布和读取 RS 累计进度，无流控 | 0 |
| counter | RS 写后发布进度，AG 读后、发出 STMC 前检查额度 | W = 1/2/4/8/16/32 tile |
| dual | 两个 count=1 的 barrier。RS 发布 ready，AG 读取后反馈 ack | 初始 1 tile |
| asym | 一个 count=2 的 barrier。AG 到达并等，RS 延迟到下一次发布前才等 | 初始 1 tile |
| end | STMC 和本地 ST 后汇合 | K = 1/2/4/8/16 tile |
| loads | AG 本地 LD 和 RS LDMC 发射后汇合 | 1 |
| cross | AG STMC 和 RS LDMC 发射后汇合 | 1 |
| split | 双方写后 arrive，下一轮读后、写前等，最后排空 | 1 |

dual 和 asym 每对 warp 在单 CTA 时有 4095 个通知，4 CTA 时有 1023 个通知。AG 首个 tile 直接发，RS 最后一轮只回收上一轮。只覆盖等量、对齐、满 warp 的分片。跨轮的缓冲复用依靠 LSA 屏障与图执行完成，不能用本地计数器代替。

## 在 SuperPOD 提交

在新建的共享作业目录内从 origin 获取干净的 Bridge 分支顶端并以指定 SHA 检出到 bridge/。加载 Slurm，设置共享环境名称 SCALE_DOWN_ENV_NAME。执行以下命令，参数来自当前集群的工具链配置和 Git 版本。

```bash
suite=examples/scale-down/04-motivation/07-ag-rs-sync
bash "bridge/$suite/submit.sh" "$stack" "$account" "$branch" "$sha" "$core_branch" "$core_sha" "$core_url" 4 --sync4
```

末尾的数字是 GPU 数，可以改为 8。省略 `--sync4` 复测单 CTA 基线。每个布局使用独立作业目录。

**同卡对照**使用相同命令并将最后两个参数写成 `4 --paired4`。CPU 作业用同一套原版 NCCL 2.32.3 编译两个程序。单次四卡 GPU 分配内依次运行全部 sync4 和原生六项，核对计时与采集的四份 rank 到 GPU UUID 映射。融合结果在作业根目录，原生结果在 `native4/`。两组独立计时，用各自 P50、P95 对照。只有原生同轮的串行和双流结果按轮配对。单独的 `4 --native4` 保留 NCCL 2.32.2。

脚本从 origin 检出 MCore 和 NCCL，核对共享原版 SDK 来源、SHA256 和动态链接。每次提交均使用独立 MCore 和 allocator 构建目录。CPU 编译通过后运行 GPU，完成后在 CPU 导出 Nsys 数据。保留 sources.txt、构建日志、校验和、阶段日志和原始报告。失败重试使用新目录。

## 测量

- events.csv 内 time 是无插桩的主结果，预热两轮，30 轮内分别随机化顺序，同轮相同数据。每次取各卡 CUDA event 最长耗时，含主机依次启动各卡的偏差和跨卡汇合。
- progress.csv 来自独立的 4 轮 trace。每 32 个 tile 记录一次同卡 globaltimer，按 rank、cta、pair 配对。tail_us 先在同卡所有 CTA 中分别取 AG 和 RS 的最晚标记，再计算 AG 减 RS。时间戳位于 store 发射后、可能的尾部等待前。
- summary.csv 和 trials.csv 记录 ctas 和联合有效吞吐 effective_GBs。每轮以两份完整张量的字节数除以最慢卡的联合耗时，按十进制 GB/s 报告。汇总取逐轮吞吐的中位数。旧版无 CTA 字段的单 CTA 文件仍可复算。
- profile.csv 和 traffic.csv 来自另一个进程的 4 轮 Nsys 采集（200 kHz）。按 GPU UUID 匹配计数器，在各卡 kernel 的公共区间内对 RX request 和 TX response 用户字节按十等分积分。标记缺失或采样间隔异常的窗口。物理链路流量和 warp 发射进度分开解释。

## 四卡 H800 单 CTA 结果（2026-12-29）

构建、测试、采样导出作业分别为 971101、971102、971103。三者均首次成功。Bridge 为 `9a0ed177a4e4d868f8e6ef70f4d20125e325f165`，MCore 为 `b5c7b6db81927c2bff48b41617f144f43564ce91`，NCCL 为 `12df1a11afad322be5a204a2db890161cbf8131d`。两个进程均完成逐元素校验。53 组各有 30 次无插桩计时，独立采集各有 4 轮。每组 16 个单卡链路窗口均通过覆盖检查。

**均衡优先时选 counter relaxed，初始额度为一个 4 KiB tile。** 它在前半段就让两个方向同时推进。与零 pause 逐轮比较，联合耗时中位降幅为 10.74%，30 轮均更快。与本次扫到最快的静态点 1792 cycles 比，30 轮均更慢，配对耗时中位数多 37.89 µs（0.56%）。静态 1920 cycles 也是可选的折中。换到不同负载时仍需重测。

| 同步方式 | 联合 P50 / P95 (ms) | 同进度时间差 P50 (µs) | 前半段 RX / TX (GB/s) |
|---|---:|---:|---:|
| 无 pause | 7.648 / 7.668 | 2319.904 | 123.36 / 59.23 |
| 静态 1792 cycles | 6.792 / 6.801 | 139.552 | 85.19 / 78.92 |
| 静态 1920 cycles | 6.801 / 6.814 | 18.784 | 82.02 / 79.24 |
| counter relaxed，W=1 | 6.828 / 6.844 | 1.312 | 79.10 / 79.10 |
| counter release/acquire，W=1 | 6.953 / 6.972 | 1.280 | 77.76 / 77.76 |
| loads，两边读后汇合 | 6.844 / 6.857 | 1.280 | 78.88 / 78.87 |
| split，写后到达、下次读后等待 | 6.960 / 6.976 | 1.376 | 77.48 / 77.48 |
| asym，单 barrier 延迟等待 | 6.999 / 7.023 | 1.344 | 77.03 / 77.03 |
| dual，ready 和 ack | 7.028 / 7.053 | 1.344 | 76.86 / 76.85 |
| cross，AG 写后和 RS 读后汇合 | 7.017 / 7.033 | 2.432 | 76.91 / 76.89 |
| end，每 tile 写后汇合 | 7.698 / 7.720 | 0.928 | 70.32 / 70.32 |

表中 mbarrier 均为 release/acquire。最好的 mbarrier 位置是两边读指令发出后、写指令前，relaxed 版本为 6.846 ms，二者各赢 15 轮。asym 相对 dual 快 29/30 轮，配对差中位数 25.79 µs。每 tile 写后同步的时间差虽小，联合耗时却超过零 pause。同步位置比这组 mbarrier 的内存顺序选择更值得优先考察。

三列分别来自 CUDA Event、软件时间戳和 Nsys，不能拼成同一轮执行。时间差为同卡、同对 warp 在相同 tile 序号发出写指令的绝对时间差，每个配置 16384 个采样对。RX 和 TX 分别是公共区间前半段的 RX 请求和 TX 响应用户字节速率，均为单卡窗口中位数。仅对本次等量 BF16、单 CTA 融合微基准作结论，未验证训练步收益或其他布局。

本地将原始文件放入同一目录，传入目录路径后生成全部配置的 summary.csv 和逐轮 trials.csv。没有 traffic.csv 时仅计算耗时和软件时间差。

```bash
uv run --no-sync python "$suite/analyze.py" "$result_dir"
uv run --no-sync python -m pytest -o addopts= -q --noconftest "$suite/test_analysis.py"
```
