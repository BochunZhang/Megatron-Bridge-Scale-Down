# H800 同一 CTA 内的 AG 和 RS 同步实验

一张 H800 一个 rank，单进程使用 4 或 8 张卡。使用 NCCL 2.32.3 Device API 和对称窗口，复用 STMC、LDMC 和 LSA 屏障的通信方式。微基准直接启动一个融合 kernel，独立于训练库。每卡 AG 输入和 RS 输出各 128 MiB，BF16 SUM，4 卡时每卡完整张量各 512 MiB。AG 输出和 RS 输入无别名。每 CTA 512 线程，warp i 与 i+8 配对，主循环按 rank 错开 32 MiB，8 × 32 × 16 B 为一个 tile。每 warp 处理 4096 个 tile。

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

dual 和 asym 都有 4095 个通知，AG 首个 tile 直接发，RS 最后一轮只回收上一轮。只覆盖等量、对齐、满 warp 的分片。跨轮的缓冲复用依靠 LSA 屏障与图执行完成，不能用本地计数器代替。

## 在 SuperPOD 提交

在新建的共享作业目录内从 origin 获取干净的 Bridge 分支顶端并以指定 SHA 检出到 bridge/。加载 Slurm，设置共享环境名称 SCALE_DOWN_ENV_NAME。执行以下命令，参数来自当前集群的工具链配置和 Git 版本。

```bash
suite=examples/scale-down/04-motivation/07-ag-rs-sync
bash "bridge/$suite/submit.sh" "$stack" "$account" "$branch" "$sha" "$core_branch" "$core_sha" "$core_url" 4
```

脚本从 origin 检出 MCore 和 NCCL，核对共享原版 SDK 来源、SHA256 和动态链接。每次提交均使用独立 MCore 和 allocator 构建目录。CPU 编译通过后运行 GPU，完成后在 CPU 导出 Nsys 数据。保留 sources.txt、构建日志、校验和、阶段日志和原始报告。失败重试使用新目录。

## 测量

- events.csv 内 time 是无插桩的主结果，预热两轮，30 轮内分别随机化顺序，同轮相同数据。每次取各卡 CUDA event 最长耗时，含主机依次启动各卡的偏差和跨卡汇合。
- progress.csv 来自独立的 4 轮 trace。每 32 个 tile 记录一次同卡 globaltimer，比较配对 warp 到达相同 tile 数的时间差，末尾取最后一个 warp。该时间戳位于 store 发射后、可能的尾部等待前。
- profile.csv 和 traffic.csv 来自另一个进程的 4 轮 Nsys 采集（200 kHz）。按 GPU UUID 匹配计数器，在各卡 kernel 的公共区间内对 RX request 和 TX response 用户字节按十等分积分。标记缺失或采样间隔异常的窗口。物理链路流量和 warp 发射进度分开解释。
