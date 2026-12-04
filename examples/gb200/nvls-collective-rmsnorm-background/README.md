# NVLS AG / RS 与背景 RMSNorm 的重叠

每卡对 `[4096, 7168]` 的 BF16 输入执行带可学习缩放权重的 RMSNorm 前向，每个 token 沿完整的 7168 维归一化。Transformer Engine 的融合内核使用 `eps=1e-6`，每轮复用输入、权重和预分配的 BF16 输出。输入和输出各占 56 MiB，权重为 7168 个 BF16 元素。计时后将输出采样与 FP32 参考公式比对。

通信和采集设置沿用 [GEMM 基线](../nvls-collective-gemm-background/README.md)。默认使用 4 张 GPU，AG 和 RS 各使用独立的 NCCL communicator、对称内存和高优先级 CUDA stream，逻辑载荷各为每卡 1024 MiB。计算流与通信流由同一个 CUDA event 放行。每组默认测 10 轮，每轮发射 20 次 RMSNorm。运行需要支持所选 GPU 的 CUDA PyTorch、Transformer Engine、NCCL 及 Nsight Systems 环境。

## 运行

```bash
# 依次运行 AG + RS、AG + RS + RMSNorm
bash examples/gb200/nvls-collective-rmsnorm-background/run_benchmark.sh --gpus 4

# 运行与 GEMM 大流量套件对应的 13 组
bash examples/gb200/nvls-collective-rmsnorm-background/run_gb200_rmsnorm_influence_on_large_flow.sh --gpus 4
```

`--dry-run` 预览启动命令，`--case-id NN` 选择套件中的单组。第 02 组测纯 RMSNorm，第 03 / 04 组分别测 AG + RS + RMSNorm 的 eager 和 CUDA Graph 路径，第 11 / 12 组使用相同的 Green Context SM 配额对照。套件也包含单项 AG 或 RS 及启动延迟用例。直接使用 `run_benchmark.sh` 时，`--rmsnorm` 或 `--no-rmsnorm` 可单选计算模式，`--no-ag --no-rs` 可单跑 RMSNorm。用 `--rmsnorm-count N` 调整每轮次数，用 `--delay-rmsnorm US` 延迟每轮第一次 RMSNorm 启动。

## 通信影响对照

```bash
# 在相同 Green Context SM 配额下比较纯 RMSNorm 与通信并跑
bash examples/gb200/nvls-collective-rmsnorm-background/run_gb200_comm_influence_on_rmsnorm.sh --dry-run

# 扫描 AG pause 对 RMSNorm 的影响
bash examples/gb200/nvls-collective-rmsnorm-background/run_gb200_comm_with_pause_influence_on_rmsnorm.sh --dry-run
```

两个通信影响入口默认 4 卡，每项通信每卡 4096 MiB。每个 case 采集 10 轮，每轮执行 512 次 RMSNorm。用 `--rmsnorm-count N` 调整每轮次数，用 `--rounds N` 调整计时轮数。无 pause 套件共 23 组，第 22 / 23 组在相同 SM 配额下分别测纯 RMSNorm 和 AG + RS + RMSNorm。

带 pause 的套件默认 4 卡共 37 组，包含 AG + RS + RMSNorm、AG + RMSNorm 和各自配对的纯 RMSNorm。它沿用 GEMM pause 套件的编号、pause 值和 Green Context 配额，默认使用 CUDA Graph 与 `2.32.3-cta-pause`。两套结果都写入 RMSNorm 的结果目录。去掉 `--dry-run` 开始采集，可用 `--case-id NN` 单独运行一组。 [Pause 用例表](../nvls-collective-gemm-background/README.md#ag-pause-下通信对-gemm-的影响)

## 结果

默认结果位于 `results/gb200/nvls-collective-rmsnorm-background/`，每个 rank 的计时 JSON 包含 `rmsnorm_ms`、`rmsnorm_completion_ms` 和 `rmsnorm_shape`。比较有无通信的 RMSNorm 耗时时，请用 trace 核对实际重叠区间。

```bash
nsys export --type=sqlite --output="$case_dir/trace.sqlite" "$report"
python examples/gb200/nvls-collective-rmsnorm-background/analyse_nsys.py \
    --sqlite "$case_dir/trace.sqlite" --output-dir "$case_dir" --ranks 4 \
    --mode rmsnorm --size-mib 1024 --frequency-hz 20000 --rounds 10
```

示例假定在单机采集所有 4 个 rank。按采集设置填写 `--mode rmsnorm` 或 `--mode no-rmsnorm` 以及 `--no-ag`、`--no-rs`。多机或单 rank 采集时，`--ranks` 填该报告的 rank 数，`--rank-offset` 填报告中的首个全局 rank。`--rmsnorm-count N` 可用于校验 trace 中的每轮计算次数。
