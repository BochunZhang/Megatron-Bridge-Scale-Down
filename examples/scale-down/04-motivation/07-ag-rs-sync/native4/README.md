# H800 四卡原生 NCCL 串行与并行对照

使用 NCCL 2.32.2（198400a5411c41a91f36a3be48553057bac7a97f）和四张 H800。每卡一个进程，两个独立 communicator，固定 `AllGather_STMC` 和 `ReduceScatter_LDMC` 各 4 CTA × 512 线程。每方向 64 个 warp，无 pause。串行时每卡最多 4 个通信 CTA，并行时两项合计 8 个。此处只测两项独立的 NCCL collective，与上层目录中的单 CTA 融合实验分开。

每卡 AG 输入 128 MiB、输出 512 MiB，RS 输入 512 MiB、输出 128 MiB，均为 BF16，RS 执行 SUM。将 AG 独跑、RS 独跑、AG 后接 RS、RS 后接 AG、双流先提交 AG、双流先提交 RS 六项分别捕获成 CUDA Graph。所有模式使用相同地址、输入和 communicator。串行用同一条流，双流从同一事件分叉并在图内汇合。图内只有通信，通信首先启动。没有训练层、RMSNorm 或并发计算，FSDP3 训练参数、SM margin 和层间强同步不适用。

## 提交

在 SuperPOD 登录节点加载 Slurm，创建新的共享作业目录并从 origin 将已推送的 Bridge 提交检出到 bridge/。按上一层 README 设置工具链和 Git 版本参数，使用其隔离 allocator、校验源及 SDK 的流程。在新作业目录执行以下命令。

```bash
suite=examples/scale-down/04-motivation/07-ag-rs-sync
bash "bridge/$suite/submit.sh" "$stack" "$account" "$branch" "$sha" "$core_branch" "$core_sha" "$core_url" 4 --native4
```

CPU 编译后经 afterok 运行 GPU 作业，再经 afterok 在 CPU 导出原始 Nsys SQLite。脚本核验 NCCL 编译版本、加载库和图节点形状。每次回放前重写输入、污染输出，回放后检查每卡的全部有效元素。主机同步和数据检查都在计时外。每次重试使用新的作业目录。

## 结果

- `time-*.csv` 预热 3 轮，再随机化轮内顺序跑 30 轮。每轮六项共用种子。`trials.csv` 记录每项四卡中最长 CUDA Event 耗时。`summary.csv` 给出中位数、P95、并行相对同提交顺序串行的逐轮变化百分比中位数以及更快轮数。负值代表缩短。串行直接计时。
- `profile-*.csv` 与 `metrics.nsys-rep` 来自独立进程，预热 3 轮后采 10 轮。核对各进程的 PID、GPU UUID、kernel 类型、4×512 网格、每卡每轮的串行顺序和实际并发。`kernels.csv` 为单卡 kernel 区间和重叠时间。独立流的先后表示提交顺序，实际开始点以时间线为准。
- `traffic.csv` 对四卡分别输出首个通信开始至最后完成、以及并发区间内的 NVLink 请求和响应数据，用户流量与协议流量分列，单位为 GB/s。100 kHz 采样，按相邻时间戳区间与窗口的交集分摊字节。采样间隔超出 5–15 µs 或缺失的窗口不参与统计。每组完整覆盖为 40 个单卡窗口。图时间线和流量用于解释无采集结果。

用 `uv run --no-sync python "$suite/native4/report.py" "$job"` 从原始 CSV、日志和 metrics.sqlite 复算。
