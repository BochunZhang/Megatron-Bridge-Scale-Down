# Qwen3.5 27B · GB200 全注意力端到端测试

[09 · AG/RS mbarrier 对照](../03-qwen-27b/mbarrier.md) 使用独立 NCCL 构建，固定 strong sync 和零 pause，比较串行、分 CTA 并发、同 CTA 8+8、6+6、4+4 warp 各自独立推进和读后同步。

在本目录执行。支持 8、16、32、64 张 GB200。多节点时每个节点运行相同命令，指定总卡数和 `--nnode`，设置各自的 `NODE_RANK`、共同的 `MASTER_ADDR` 和共享结果目录。所有 GPU 需在同一个 NVLS 域内。沿用 [03 的 NCCL 和 MCore 环境](../03-qwen-27b/README.md)。dry-run 也检查本机可见 GPU。

```bash
bash run_gb200_00_fsdp_no_overlap_baseline.sh --gpu 8 --nnode 2
bash run_gb200_01_fsdp_ag_rs_overlap_benefit.sh --gpu 8 --dry-run
bash run_gb200_01_fsdp_ag_rs_overlap_benefit.sh --gpu 8
bash run_gb200_01_fsdp_ag_rs_overlap_benefit.sh --gpu 8 --sync
bash run_gb200_07_fsdp_ag_rs_reduce_sm.sh --gpu 16 --nnode 4 --sync
bash run_gb200_08_fsdp_ag_rs_slow_down.sh --gpu 16 --nnode 2 --sync
```

默认关闭前向和反向层边界的 FSDP 强同步。每个入口都接受 `--sync`。节点间启动协调始终保留。原始结果和精简包共用以下父目录，`--results-root DIR` 可替换默认父目录 `results/scale-down/03-motivation/02-fsdp3-influence-on-training`。

| 模式 | 父目录下的路径 |
|---|---|
| 默认 | `05-qwen-27b-end-to-end/gb200/` |
| `--sync` | `05-qwen-27b-end-to-end-sync/gb200/` |

## 实验矩阵

00–08 各组在 DP8 下均使用 48 层，DP16、DP32 和 DP64 使用 64 层。开启 `--sync` 时层数不变。DP8 与其他规模的模型深度不同，不能直接用迭代时间计算扩展效率。

沿用 03 的 CTA 和 pause 参数。所有层均使用 Full Attention，head dim 256，BF16，序列长度 4096，MBS 1，GBS 4×DP，TP/PP/CP/EP 均为 1。使用 mock 数据，关闭重计算和卸载。每次训练 10 步，Nsys 采集第 7–8 步。保持 full_iteration CUDA Graph、persistent 通信和通信优先启动。C 表示每方向配置的 CTA 数。

| 组 | 内容 | RMSNorm 前向 / 反向 SM margin |
|---|---|---|
| 00 | 无重叠基线和占位对照，默认占用 1 个 SM，可用 `--placeholder-sms N` 调整 | 基线 0 / 0，占位 N / N |
| 01 | AG/RS 串行、并发、并发加 AG pause | C / C，并发时用 C / 2C |
| 02、03 | FSDP2 RS-only，分别扫描 CTA 和 pause | 0 / C |
| 04、05 | FSDP3 AG-only，分别扫描 CTA 和 pause | C / C |
| 06 | 共享 CTA 的 AG/RS warp 划分 | C / C |
| 07 | 零 pause 并发扫描，反向每方向 CTA 数 C 在 8、16、32、64 卡下分别取 4/2/1、2/1、1、1。前向取 C，8 卡时至少为 2 | 前向 AG 实际 CTA 数 / 2C |
| 08 | 分开设置前向 AG、反向 AG 和 RS 的 pause | 前向 AG 实际 CTA 数 / 2C |

检查每个 case 的 config.yaml、train.log 和 Nsys 报告。确认 10 步完成、loss 有限、图回放和通信启动依赖符合配置。按相同卡数、组别和同步模式比较稳定迭代时间、吞吐与显存峰值，单列采集窗口。02、03 保留完整参数副本，需单独检查显存余量。遇到 OOM 保留失败记录，不自动降层或切换执行模式。

## 逐次下载

每次训练结束后，节点 0 打印本次的 `Download:` 路径。无需等整个扫描结束。以下三个目录的下级路径均为 `<run>/<case>/node0/`，默认模式和 `--sync` 模式使用相同布局。

- `<实验名>/` 保留原始结果。
- `<实验名>_log/` 只复制节点 0 的 `train.log`。失败时若有非空日志也会保留，日志存在不代表训练成功。
- `<实验名>_simplify/` 在本次训练所有节点成功后发布，包含节点 0 的 Nsys 报告、日志和可用配置。

即使使用 `--nsys all`，两种下载版本也只收集节点 0。已发布的 case 不会被后续训练覆盖。
