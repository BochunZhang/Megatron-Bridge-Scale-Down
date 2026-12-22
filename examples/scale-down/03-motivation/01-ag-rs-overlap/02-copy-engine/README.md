# H800 CE Multicast AG 与 Persistent RS

单机 4 或 8 张 H800，每卡一个进程。使用本仓库 persistent NCCL v4 的独立 CE Proxy，rank 0 的辅助进程与原进程使用同一物理 GPU。AG 的完整输出和 BF16 SUM RS 的完整输入各为 1 GiB。每卡 AG 发送、RS 接收各 256 MiB（4 卡）或 128 MiB（8 卡）。只有 AG 使用 CE，RS 使用 symmetric multimem LDMC grid。

设置 CUDA_HOME、NCCL_PREFIX（v4 build-sm_90）、NSYS_BIN（Nsight Systems 2026.6.1）。需要 Python 3、GPU metrics 权限和同版本 DumpTimeline。Slurm 上先在 CPU 分区执行 `bash build.sh /path/to/private-build`，再把 CE_BUILD_DIR 指向该目录。hopper.sbatch 提供 build 和 profile 两阶段入口。独立 GPU 主机可省略 CE_BUILD_DIR 就地编译。

```bash
./01_run_h800_copy_engine.sh --gpu 4
./02_run_h800_copy_engine_fine_grained_chunk.sh --gpu 8
./02_run_h800_copy_engine_fine_grained_chunk.sh --gpu 4 --chunk-mib 2
```

脚本 02 可通过 `--chunk-mib` 单独补测 1、2、4、16 或 64 MiB。Slurm 使用 `hopper.sbatch ENV chunk 4 2` 或 `hopper.sbatch ENV chunk 8 2` 只测 2 MiB，默认扫描范围保持不变。

支持 `--cta 1|2|4|6|8` 覆盖默认的 4 卡 4 CTA 和 8 卡 2 CTA。可用 `--dry-run` 查看矩阵。01 每卡一次拷贝。02 每卡按 1、4、16、64 MiB 切分。每档先进行一次 eager 初始化和一次整轮图预热，再采集十次图回放。独立通信基准不运行模型、RMSNorm、梯度累加或层同步。AG 流发布分叉事件，RS 流发布完成事件，AG 流汇合并记录完成事件。所有 rank 都确认本轮结束后才放行下一轮。轮间包含主机等待，不能用整段 trace 时间直接算带宽。双流并发不保证首条 LDMC 与第一块拷贝同一时刻发生。

默认结果根为仓库 results，可通过 RESULTS_ROOT 指定。其下使用 `scale-down/03-motivation/01-ag-rs-overlap/02-copy-engine/h800`，分为 `01-copy-engine` 与 `02-copy_engine_fine_grained_chunk`。每档保留 trace.nsys-rep、SQLite、时间线、日志和下列 CSV。

- channels.csv 按代理 PID 和设备号核对每个 AG 载荷的 Async Memcpy 通道。4 字节同步标记单独排除。
- rounds.csv 记录每卡十轮首末拷贝与 RS kernel 的时间跨度和交集，单位 ns。检查全局轮次无交叉、每轮有重叠、RS grid 数量和 CTA 数。重叠时长包含 kernel 内部等待及拷贝间空档。
- nvlink-intervals.csv 使用 20 kHz 采样，按每卡每方向 200 GB/s 计算 RX/TX 占用率，包含请求、响应和协议字节。按时间戳与 rounds.csv 对齐，排除无效区间。这是整卡链路流量。

仅 status 为 PASS 的档位通过了通道、轮次、指标和最后一轮每块首尾数据抽查。保留失败现场。
