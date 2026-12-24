# Qwen3.5 27B · GB200 pause 扫描

沿用 [03 的环境与 NCCL 要求](../03-qwen-27b/README.md)。设置 `MEGATRON_LM_DIR` 指向 `core_v0.19.0_scale_down` 的 `e41927b00` 或兼容 checkout。01 的 6+6 CTA 需要支持 split 6 的 NCCL，06 需要支持 16 warp 拆分的版本。

在本目录执行。每次选择一组和一个 DP，所有节点指定同一 `MASTER_ADDR`、各自的 `NODE_RANK` 和共享结果根目录。以下示例按每节点 4 卡计算。`--dry-run` 仍会检查可见 GPU。

```bash
bash run_gb200_01_fsdp_ag_rs_overlap_benefit.sh --gpu 4 --dry-run
bash run_gb200_03_fsdp_rs_slow_down_benefit.sh --gpu 32 --nnode 8
bash run_gb200_05_fsdp_ag_slow_down_benefit.sh --gpu 64 --nnode 16
bash run_gb200_06_fsdp_warp_specification_benefit.sh --gpu 64 --nnode 16 --ag-warps 4 --pause 0,1024,2048,3072
```

## 默认扫描

表中是正 pause 值，单位为 SM cycles。每行每种配置先跑一次 0 对照。01 只跑 overlap，06 默认按 AG/RS 8/8、6/10、4/12 各自的列表运行。未列出的规模不启动训练。

| 组 | GPU | 正 pause |
|---|---:|---|
| 01 并发 AG | 4 | 1024、2048、3072、4096、5120、6144、8192 |
| 01 | 8 | 4096、6144、8192、10240 |
| 01 | 16 | 2048、4096、5120、6144、7168 |
| 01 | 32 | 3072、4096、5120、6144、7168 |
| 01 | 64 | 6144、8192、10240、12288、14336 |
| 03 RS-only | 8 | 1024、2048、2560、3072 |
| 03 | 16 | 1280、1536、3072、4096、5120 |
| 03 | 32 | 2048、3072、3584、4096、4608 |
| 03 | 64 | 6144、7168、7680、8192、8704 |
| 05 AG-only | 8 | 512、1024、1536 |
| 05 | 16 | 2048、2304、2560、2816、3072、3584 |
| 05 | 32 | 4096、5120、6144、6656、7168、7680 |
| 05 | 64 | 2048、4096、6144、7168、8192、9216、10240、11264、12288、13312 |

| 06 GPU | 8/8 | 6/10 | 4/12 |
|---:|---|---|---|
| 16 | 1024、2048、2560、3072 | 768、1024、1536、2048 | 512、768、1024、1280 |
| 32 | 2048、3072、4096、5120、6144 | 1024、1536、2048、2560、3072 | 512、1024、1536、2048 |
| 64 | 4096、6144、8192、10240、12288 | 2048、3072、4096、5120 | 1024、1536、2048、2560、3072 |

- `--pause` 接受单值或逗号列表，完整替换所选配置的扫描值。需要对照时显式写入 0。06 可用 `--ag-warps 4|6|8` 单选一种拆分。
- 01、06 只对混合 AG/RS 批次中的 AG 限速。03 为 FSDP2，仅设置 RS pause。05 只累加本地梯度分片，仅用于通信干扰测量。

## 05 前反向独立扫描

默认 `--phase both` 沿用 03 的前反向共用 pause，按上表扫描。`--phase fwd` 只扫前向，反向固定为 0。`--phase bwd` 只扫反向，前向固定为 0。两个独立模式均需将 `MEGATRON_LM_DIR` 指向含 `0fd13d867` 或等效支持 `MCORE_FSDP_BWD_AG_PAUSE_CYCLES` 的 MCore。实际训练会先检查该能力，dry-run 仅预览参数。目录名 `ag-only-fwdN-bwdM` 记录两个方向的周期。

仅反向时默认包含 0 对照。8 卡另扫 1024、2048、3072、3584，16 卡扫 4096、5120、6144、7168、8192，32 卡扫 8192、10240、12288、14336、16384，64 卡扫 8192、12288、16384、20480、24576、26624。

```bash
bash run_gb200_05_fsdp_ag_slow_down_benefit.sh --gpu 64 --nnode 16 --phase fwd
bash run_gb200_05_fsdp_ag_slow_down_benefit.sh --gpu 64 --nnode 16 --phase bwd
```

## 配置与验收

8 层全注意力，BF16，序列 4096，MBS 1，GBS 为 4×DP。固定 full_iteration CUDA Graph、comm-first 和逐层强同步。01 对 4/8/16/32/64 卡分别用 C=6/4/2/1/1 CTA，可用 `--cta` 覆盖，前向和反向 RMSNorm margin 分别为 C 和 2C。03、05、06 都固定单 CTA，margin 分别为 0/1、1/1、1/1。

训练 10 步，第 7–8 步采集 Nsys。检查第 10 步无跳步及 NaN，核对环节对应的 CTA、通信先启动与层末等待。比较同组同规模的 0 对照、前后向计算时间、通信暴露次数及 AG/RS 各自的 NVLink 低带宽尾段。

默认根目录为 `results/scale-down/03-motivation/02-fsdp3-influence-on-training/04-qwen-27b-pause-sweep`。可用 `--results-root DIR` 替换。保留 `gb200/<实验名>/dp…/<case>/node…` 和 `<实验名>_simplify` 布局。默认采集 node0，`--nsys all` 采集所有节点，精简副本仍只含 node0。
