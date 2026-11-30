# Qwen 27B 单层低精度 TP overlap

该矩阵默认从 Qwen3.5-27B text recipe 裁出一个 gated full-attention decoder layer，也可选择 Qwen3.8-27B。使用 mock 数据、随机初始化、`seq=4096`、`CP=PP=EP=1`，两组均开启 sequence parallelism、Transformer Engine TP overlap 和 CUDA Graph。每个 case 跑 20 步，两个布局均为 MBS 1、每个 DP rank 每步一个 microbatch。

| 入口 | 默认 GPU 数 | 默认 TP | 默认 DP | 默认 GBS |
| --- | ---: | ---: | ---: | ---: |
| [DDP + distributed optimizer](01_run_ddp_tp_precision.sh) | 4 | 4 | 1 | 1 |
| [Megatron FSDP-3](02_run_fsdp-3_tp_precision.sh) | 16 | 4 | 4 | 4 |

DDP 固定 4 卡，保留 optimizer step 内同步参数路径，使用 Transformer Engine 捕获 attention 和 MLP。FSDP-3 使用 `optim_grads_params` 和 `full_iteration` CUDA Graph，forward 和 backward 按需聚合参数，optimizer 更新本地分片。

两个入口默认依次尝试下表的五种精度。`--precision` 可选择其中几项。每个 case 启动前通过 `nvidia-smi --reset-gpu-clocks` 恢复自动频率。

| `--precision` | Linear | Dot-product attention |
| --- | --- | --- |
| `bf16` | BF16 | BF16 |
| `mxfp8` | MXFP8 | BF16 |
| `nvfp4` | NVFP4 | BF16 |
| `mxfp8-linear-fp8-dpa` | MXFP8 | cuDNN FP8 forward 和 backward |
| `nvfp4-linear-fp8-dpa` | NVFP4 | cuDNN FP8 forward 和 backward |

两项 FP8 DPA 使用 TE 的 `Float8CurrentScaling` attention 路径，保留各自的 Linear recipe。数据并行的参数通信使用 BF16。 [Transformer Engine DPA 实现](https://github.com/NVIDIA/TransformerEngine/blob/v2.21/transformer_engine/pytorch/attention/dot_product_attention/dot_product_attention.py)

默认 `--head-dim 256` 对应原模型形状。历史 GB200 测试在 `D=256` 的 FP8 DPA 后端选择失败，`D=128` 已在 TP overlap 关闭的对照中运行。可用 `--head-dim 128` 为同一轮所有精度缩小 QKV 和输出投影的 head dimension，结果目录记录该维度。 [已有 TFLOP/s 实验](../05-tflops/README.md)

TE 2.21 的 Userbuffers activation all-gather 支持 FP8 和 MXFP8，NVFP4 未实现。矩阵为两项 NVFP4 仍请求 TP overlap。有后端错误时，启动器保留失败日志并尝试后续精度，最终返回非零状态。 [Transformer Engine Userbuffers 实现](https://github.com/NVIDIA/TransformerEngine/blob/v2.21/transformer_engine/pytorch/module/base.py#L621-L756)

## 启动

从 Bridge 根目录执行，沿用 [FSDP 启动器](../04-fsdp3-comm/README.md) 的 GB200 环境。`${MEGATRON_LM_DIR}` 可指定 Megatron-LM 源码，存在相邻的 `megatron-lm` checkout 时默认使用它。

```bash
study=examples/scale-down/01-analyse/06-low-precision-tp
bash "$study/01_run_ddp_tp_precision.sh" --dry-run
bash "$study/01_run_ddp_tp_precision.sh" --head-dim 128
bash "$study/01_run_ddp_tp_precision.sh" --model qwen38-27b --head-dim 128 \
    --precision bf16,mxfp8,mxfp8-linear-fp8-dpa
```

FSDP-3 默认 16 卡、TP=4、FSDP-3 组大小为 4。用 `--gpus`、`--tp`、`--fsdp` 调整布局，GPU 数等于 TP 乘以 FSDP-3 组大小。给出两项时会推导第三项。只设 GPU 数或 TP 时，另一项取默认值。只设 `--fsdp` 时，按 TP=4 推导 GPU 数。GBS 等于 FSDP-3 组大小。

`--nproc-per-node` 默认是 4，须为 TP 的整数倍并整除 GPU 总数。多节点运行时，各节点执行同一命令并设置相同的 `MASTER_ADDR`（rank 0 的地址）、`MASTER_PORT` 和 `RUN_DATE`（`YYMMDD-HHMMSS`）。每个节点设置自己的 `NODE_RANK`，从 0 起编号。矩阵从 `MASTER_PORT` 开始为五个精度使用连续五个端口。

```bash
bash "$study/02_run_fsdp-3_tp_precision.sh" --head-dim 128
bash "$study/02_run_fsdp-3_tp_precision.sh" --gpus 8 --tp 2 --fsdp 4 --head-dim 128
```

## 取数

结果写入 `results/01-analyse/06-low-precision-tp/$RUN_DATE/`。每个 case 的 `nodeN/` 保留 `launch.json`、`config.yaml`、`command.txt`、`train.log` 和 `run_info.txt`。默认 `--profile nsys` 在 node 0 捕获第 8 个训练 step，展开 CUDA Graph 内的 kernel，保存原始 `.nsys-rep` 供本地分析。SQLite 导出和 Nsight 统计均关闭。显式使用 `--profile none` 可以采集无 profiler 的训练日志，CUDA Graph 仍开启。单层模型的完整 step 耗时也包含 embedding、LM head 和 loss。
