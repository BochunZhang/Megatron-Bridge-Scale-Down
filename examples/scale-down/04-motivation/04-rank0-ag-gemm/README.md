# GB200 上只调 GPU 0 的 AllGather 和 ReduceScatter pause

测量全局 rank 0 改变通信发射节奏时，该卡 BF16 GEMM 的速度。每个 rank 在自己的 GPU 上执行相同形状的 GEMM，参加完整的集合通信。只有全局 rank 0 扫描 pause，其他 rank 始终为 0，包括其他节点上的 local rank 0。以 `run.json` 的 rank 0 UUID 识别目标卡，CUDA 设备顺序可能与 nvidia-smi 序号不同。

启动、测量、分析和结果目录独立于 02 和 03，沿用公共的多节点同步和 GB200 GPU Metrics 配置。一次联合运行先测 GEMM 独跑和 1 CTA 占位，再分别测 STMC AllGather 和 LDMC ReduceScatter SUM。**每次回放只执行一个方向**，AG 和 RS 各自有全卡零 pause 对照。不启动 CE 或延迟探针。

## 运行

从 Bridge 根目录执行。先预览 DP32、每节点 4 卡的配置，预览不访问 GPU。

```bash
d=examples/scale-down/04-motivation/04-rank0-ag-gemm
bash "$d/run_gb200_rank0_ag_rs_gemm.sh" --gpu 32 --nnode 8 --dry-run
```

实际运行需在每个节点配置相同的 `MASTER_ADDR`、`MASTER_PORT`、可硬链接的共享结果目录和不同的 `NODE_RANK`（0 至 7）。在所有节点同时运行同一命令。只在 node0 采集 Nsight Systems。下例用 `--report-only` 延后分析，去掉它会在 node0 自动生成 CSV。

```bash
bash "$d/run_gb200_rank0_ag_rs_gemm.sh" --gpu 32 --nnode 8 --report-only
```

DP32 的默认 pause 沿用 04-motivation 两个方向各 13 档，单位为 SM cycles。预热后默认共 28 组配置，每组 5 次回放，每次 10 个 GEMM。

```text
AG  0,512,1024,1536,2048,2560,3072,3584,4096,5120,6144,7168,7680
RS  0,256,512,768,1024,1280,1536,1792,2048,3072,3584,4096,4608
```

也可只测一个方向。以下为单机 4 卡短测。联合入口可同时传 `--ag-pause`、`--rs-pause`，或用 `--pause` 为所选方向设置同一列表。列表未包含 0 时会补上全卡零 pause 对照。

```bash
bash "$d/run_gb200_rank0_ag_gemm.sh" --gpu 4 --ag-pause 0,2048,4096 --groups 2
bash "$d/run_gb200_rank0_rs_gemm.sh" --gpu 4 --rs-pause 0,1024,2048 --groups 2
```

- 支持总卡数 4、8、16、32、64。默认 `--cta 1 --size-mib 8192 --warmup 2 --groups 5 --kernels 10 --metric 100000`。`--ag-cta` 和 `--rs-cta` 可单独覆盖。大小按每卡 AG 完整输出或 RS 完整输入计，DP32 的分片为 256 MiB。两方向使用独立缓冲区。每个 rank 按 rank 0 的扫描值标记回放，校验本地 Plan 中编码的集合通信类型、pause 和 QoS。测量前检查每档全部 AG 分片、RS 归约输出和每次 GEMM 的输出样本。
- 计算对应 Qwen3.5-27B 的 B1 FC2 dX。M/N/K 为 4096/17408/5120，TE `general_gemm`，NN 布局，各次计算用互不重叠的输入输出。所有配置捕获 CUDA Graph。两个方向均使用 `PlanRecordFirst`，计算流等启动事件，最后才等通信结束。相邻 GEMM 用 external event 串行化。关闭外部 GEMM margin 以匹配原始 B1。无 RMSNorm 前反向或 FSDP3 训练层边界，对应 margin 和强同步开关不适用。
- 需要同一 NVLS 域的 152 SM GB200、PyTorch 2.13、TE 2.21、Ninja、CUDA Toolkit、GPU metrics 和锁频权限。跨节点还需 IMEX。使用专用 GPU，脚本锁定 SM 1800 MHz，退出时重置本次所用设备的频率锁，已有自定义锁频不会恢复。检查各节点 `clocks.csv`。
- 固定加载 `nccl/nccl-2.32.3-persistent-multimem-ag-rs-v5-after-stg/build/lib/libnccl.so.2`，覆盖外部同名环境设置，不搜索其他安装。[V5 补丁](../../../../install/patches/nccl-2.32.3-persistent-multimem-ag-rs-v5-after-stg.patch) 将 RS 主循环的 pause 放到每 8 个 pack 的 STG 写回指令之后。启动前检查版本标记，进程内核对实际加载路径，各节点的库 SHA256 必须一致。缺库时按[构建说明](../../../../install/README-nccl-2.32.3-persistent-multimem-ag-rs.md)执行 `bash install/install-nccl-2.32.3-persistent-multimem-ag-rs.sh --arch sm_100 --rs-pause-position after-stg`。
- 使用带 `MultimemGraphBatch`、`SMPlaceholder` 的 MCore，例如 `core_v0.19.0_scale_down` 的 `b5c7b6db81927c2bff48b41617f144f43564ce91`。可用 `MEGATRON_LM_DIR`、`NSYS_BIN` 指定路径。推荐 Nsight Systems 2026.6.1。

## 只打包 node0

等全部节点退出后，在共享结果目录可见的任一节点执行一次。默认选择结果根目录下最近修改的一个批次，打印选中的路径和 ZIP 路径。若该批次不完整则报错。可传一个或多个明确的运行目录或其 `node0` 子目录，不会连带打包其他批次。

```bash
bash "$d/simplify.sh"
# 分开运行时可明确选择两次实验
bash "$d/simplify.sh" "$ag_run" "$rs_run" -o rank0-node0.zip
```

默认结果根目录为 `results/scale-down/04-motivation/04-rank0-ag-gemm/`，运行和打包时均可用 `--results-root DIR` 更换。ZIP 只保留每次选定运行 `node0/` 下对应的 `.nsys-rep`、`run.json`，以及存在的 `command.txt`、`clocks.csv`、`benchmark.log` 和 `rank0-summary.csv`。另附 `manifest.json`。其他节点目录、扩展、SQLite、NCCL 日志、逐核 CSV 均不打包。全局各 rank 的 pause 核验值在 node0 的 `run.json` 中。

下载并解压 ZIP 后，从 Bridge 根目录分析各报告。保留报告与 `run.json` 在同一目录。

```bash
for report in /path/to/unpacked/dp*/node0/*.nsys-rep; do
    uv run --no-sync python "$d/analyse.py" "$report"
done
```

## 读结果

先看 `rank0-summary.csv`，每行一个配置，仅含全局 rank 0。逐核时间、采样数及筛选原因在 `rank0-kernels.csv`。两张表都以同一次回放的 NVTX 和 CUDA Graph 相关 ID 关联 GPU 时间线。

| 字段 | 含义 |
| --- | --- |
| `kernel_us`、`tflops` | 入选 GEMM 时间中位数及按 2MNK 换算的吞吐，排除相邻 kernel 间隙和 AG 尾部等待 |
| `vs_ag0_pct`、`vs_rs0_pct`、`vs_solo_pct` | 分别相对本方向全零 pause、同卡独跑的耗时变化百分比，负数表示更快。跨方向项留空 |
| `tx_requests_gbps`、`rx_requests_gbps` | 本卡发出的请求数据、收到的请求数据。检验 rank 0 调速是否改变本卡发射速率以及其余卡送达的流量 |
| `rx_responses_gbps`、`tx_responses_gbps` | RS 时本卡收到的归约响应数据、为其他卡发出的响应数据 |
| `dram_read_gbps`、`dram_write_gbps` | 整卡 DRAM 读和写，含计算与通信，按 32 B/sector 换算 |
| `kept`、`total`、`kept_groups` | 入选数、总数、有入选 kernel 的回放组数。同组 kernel 为相关样本 |
| `all_kernel_us`、`ag_us`、`rs_us` | 未筛选的 GEMM 中位数、包含同步和等待的对应 Plan 时长中位数 |

沿用 02 的逐核筛选。通信 Plan 必须完整覆盖 GEMM，且至少有一个完整落在 GEMM 内的采样区间。AG 看 RX Requests，RS 看 TX Responses，所有完整区间的对应带宽都须严格大于 10 GB/s。带宽先逐核取区间中位数，再跨入选核取中位数。保留未入选记录。若某档零入选，输出明细并报错。图缺失、选核或网格变化、计算相交、计数器采样断档均停止分析。

**解释限制**　其他卡固定零 pause 只能控制参数。AG 对照 RX Requests 相近时的 TX Requests，RS 对照 TX Responses 相近时的 RX Responses，同时检查入选比例和未筛选时间。仅凭本实验无法分离 SM 指令、L2、HBM、组播反压或功耗的独立贡献，也不能把计算增益直接视作训练加速。
