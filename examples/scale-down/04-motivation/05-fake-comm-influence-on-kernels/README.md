# GB200 和 H800 上 fake AG / RS 对 GEMM 和 RMSNorm 的影响

沿用 [02 的算子、调度和采样](../02-comm-influence-on-kernels/README.md)。各 rank 依次运行独跑、单 CTA 占位、fake AG 和 fake RS，所有 rank 采用相同的 pause。每组只运行一个方向的 persistent Plan，不执行 CE AG。

GB200 和 H800 都使用专用的 [NCCL 2.32.3-persistent-fake-comm 安装脚本](../../../../install/install-nccl-2.32.3-persistent-fake-comm.sh)。[完整补丁](../../../../install/patches/nccl-2.32.3-persistent-fake-comm.patch)直接应用到 NVIDIA NCCL `v2.32.3-1`，保留 V6 的实验语义和 `comm_variant=v6-fake` 结果标签。旧版 `-v6-fake` 库需要用新脚本重新构建。**仅用于本实验，禁止用于训练。**

| 方向 | V6 去掉的本地数据访问 | 保留的通信和寄存器依赖 | 每个 warp 的 pause 位置 |
| --- | --- | --- | --- |
| AG | 从发送分片读取 payload | 按分片内 32 位字序号 `i` 生成 `i ^ ((rank + 1) << 24)`，将结果交给 `multimem.st` | 每 8 次向量 STMC 后 |
| RS | 将归约结果写到接收分片 | 保留 `multimem.ld_reduce`。对 8 个 16 B 包中对应的 4 个字分别异或，合并检查结果 | 采用 V5 的 `after-stg`，用检查替代 STG，随后再开始计时 |

每轮每个 warp 处理 4096 B。pause 为 0 时仍保留这些读写依赖，检查结束后直接进入下一轮。前后零散字节也采用 fake 路径，沿用原来的尾部节奏。AG 仍会写入 multicast 目标，RS 仍会读取参与归约的输入，Plan 描述符和同步标志也有访存。寄存器依赖可以从 SASS 核对，实际 scoreboard stall 和 HBM 流量需要在目标 GPU 上测量。

## H800 单机 4 卡或 8 卡

默认 8 卡。四个算子都预留 1 SM，覆盖独跑、占位、AG 和 RS。两个 GEMM 设置 `NVTE_EXT_MARGIN_SM=1`，向 TE 请求 131 SM。RMSNorm 的前后向 margin 均为 1，只执行前向。O dX 只测带 margin 的版本。保留完整 CUDA Graph 和通信先启动的依赖，独立算子没有训练层间同步。

| 入口后缀 | 形状 | 算子 |
|---|---|---|
| `gemm_with_margin` | 4096 × 17408 × 5120 | FC2 dX |
| `gemm_more_wave_with_margin` | 4096 × 6144 × 5120 | O dX |
| `rmsnorm` | 98304 × 256 | Q RMSNorm |
| `rmsnorm_hidden` | 4096 × 5120 | Hidden RMSNorm |

默认扫描在原有短周期基础上补齐 4096、8192、16384，单位为 SM cycles。DP8 的 AG 为 `0,512,1024,1536,3072,4096,8192,16384`，RS 为 `0,1024,2048,2560,3072,4096,8192,16384`。每个算子共 18 个配置。所有 rank 同步切换 pause，RS 固定在寄存器检查后暂停。可用 `--pause` 或 `--ag-pause` 和 `--rs-pause` 自定义。

```bash
d=examples/scale-down/04-motivation/05-fake-comm-influence-on-kernels
bash "$d/h800.sbatch" --dry-run profile
bash "$d/run_h800_fake_comm_influence_on_gemm_with_margin.sh" --gpu 8 --dry-run
```

H800 单机可用 `bash install/install-nccl-2.32.3-persistent-fake-comm.sh --arch sm_90 --host-test` 构建。默认 SDK 为 `nccl/nccl-2.32.3-persistent-fake-comm/build-sm_90`，自定义安装时用 `NCCL_PREFIX` 指定该目录。只监测频率，GPU 节点只采集报告。沿用 [04 的 GH100 计数器](../04-rank0-pause-influence/h800-user-data.config)，在所有可见卡上采集 DRAM sector 和 NVLink 用户字节。用 `bash "$d/simplify.sh" "$RESULTS_ROOT/h800"` 打包，在本地用 `uv run --no-sync python "$d/analyse.py" REPORT.zip` 分析。H800 数据不计算 GB200 峰值百分比。

### SuperPOD

每次使用新的共享作业目录和独立 Git 工作树。按 [04 的 SuperPOD 说明](../04-rank0-pause-influence/README.md#superpod) 准备 `bridge/`、`mcore/`、`sources.txt` 和环境变量。另从 NVIDIA NCCL 的 origin 检出干净的 `v2.32.3-1` 到 `nccl/`，将 Bridge 与 NCCL 两行来源写入 `sdk-sources.txt`，格式为绝对路径、分支或标签、完整 SHA。提交前核实来源和独立的 MCore 构建路径。

```bash
job=bridge/examples/scale-down/04-motivation/05-fake-comm-influence-on-kernels/h800.sbatch
sdk=$(sbatch --parsable -A "$HPC_ACCOUNT" -p cpu -N1 -n1 -c8 -t 01:00:00 "$job" "$HOPPER_ENV" sdk)
cpu=$(sbatch --parsable -A "$HPC_ACCOUNT" -p cpu -N1 -n1 -c8 -t 00:30:00 \
    --dependency="afterok:$sdk" --kill-on-invalid-dep=yes "$job" "$HOPPER_ENV" build)
sbatch -A "$HPC_ACCOUNT" -p normal -N1 -n1 -c32 --gpus-per-node=8 --mem=256G -t 00:30:00 \
    --dependency="afterok:$cpu" --kill-on-invalid-dep=yes "$job" "$HOPPER_ENV" profile
```

`sdk` 在作业独立的 `nccl/build-sm_90` 下编译并校验 `persistent-fake-comm`，`build` 编译并检查两次扩展加载，`profile` 在 GPU 上复核后跑完整扫描。若只需要四档 `0,4096,8192,16384`，把最后一个参数换成 `profile-margin1`。

## GB200 构建与运行

从 Bridge 根目录执行。使用与 02 相同的 GB200、NVLS、PyTorch、TE、Nsys 和锁频环境。MCore 需要带 `MultimemGraphBatch` 和 `ncclMultimemPlanRecordFirst` 的分支，例如 `core_v0.19.0_scale_down` 的 `b5c7b6db81927c2bff48b41617f144f43564ce91`。可用 `MEGATRON_LM_DIR` 指定。

```bash
installer=install/install-nccl-2.32.3-persistent-fake-comm.sh
bash "$installer" --arch sm_100 --host-test
unset FSDP3_PERSISTENT_NCCL_LIB

d=examples/scale-down/04-motivation/05-fake-comm-influence-on-kernels
bash "$d/run_gb200_fake_comm_influence_on_gemm.sh" --gpu 4 --dry-run
bash "$d/run_gb200_fake_comm_influence_on_gemm.sh" --gpu 4 --pause 0,512,1024
bash "$d/run_gb200_fake_comm_influence_on_gemm_more_wave.sh" --gpu 4
bash "$d/run_gb200_fake_comm_influence_on_gemm_more_wave_with_margin.sh" --gpu 4
bash "$d/run_gb200_fake_comm_influence_on_rmsnorm.sh" --gpu 4 --ag-pause 0,1024 --rs-pause 0,256,512
bash "$d/run_gb200_fake_comm_influence_on_rmsnorm_hidden.sh" --gpu 4
```

- 默认预加载 `nccl/nccl-2.32.3-persistent-fake-comm/build/lib/libnccl.so.2`。使用 `--dest` 自定义安装目录时，将 `FSDP3_PERSISTENT_NCCL_LIB` 设为对应库的绝对路径。用 `bash "$installer" --arch sm_100 --check-only` 复核已有构建。`--dry-run` 只显示选库路径，正式运行才会在锁频前检查版本标记，拒绝 V4、V5 和旧 V6。
- 05 启动器自动设置 `NCCL_MULTIMEM_FAKE_COMM=1`，选择 `after-stg`，拒绝 `before-stg` 和 CE 粒度选项。缺少开关时，库会拒绝 persistent 任务。
- `--gpu` 支持 4、8、16、32、64。多节点在各节点设置相同的 `MASTER_ADDR`、`MASTER_PORT`、共享结果目录和各自的 `NODE_RANK`。例如 8 节点每节点 4 卡使用 `--gpu 32 --nnode 8 --nsys all`。两方向的默认 pause 扫描与 02 一致，单位为 SM cycles。可用 `--cta` 或 `--ag-cta`、`--rs-cta` 分别设置 1、2、4、6、8 个 CTA。
- 默认 8192 MiB 完整张量，每次 CUDA Graph 回放包含 10 个串行计算 kernel，每个配置预热 2 次、测量 5 次。计算等待通信 cluster 就绪，图末等待 Plan 完成。前向 RMSNorm margin 为两方向 CTA 数的较大值，本实验不执行反向和训练层间同步。
- 验收时读回图中 Plan 的方向和 pause，要求 QoS 关闭。预热后和采集结束后检查计算抽样、AG 全量原始位模式以及 RS 输出是否仍为 `-1`。RS 输入按目标分片填充相同正值，使 8 路 XOR 为零，避免编译器删除没有写回的 LDMC。检查失败会触发设备 trap。任意随机 RS 输入不符合该测试约定。

## 采集与对照

默认结果在 `results/scale-down/04-motivation/05-fake-comm-influence-on-kernels/`。添加 `--report-only` 可暂缓 SQLite 导出，随后用 `bash "$d/simplify.sh"` 打包，使用 `uv run --no-sync python "$d/analyse.py" REPORT.zip` 分析。多节点全部采集时打包也传 `--nsys all`。四张 CSV 用 `comm_variant=v6-fake` 标记，rank 配置同时记录 `rs_pause_position=after-stg` 和 `rs_pause_site=after-xor`。

GB200 和 H800 的 `.nsys-rep` 均在 GPU Metrics 下记录 `NVLink TX User Data` 和 `NVLink RX User Data`。每个方向的请求和响应都保留 `Bytes`、`GB/s` 和 Nsys 原生 `Throughput %`。默认 `--metric 100000`，约每 10 µs 一次。`--report-only` 也会采集。

与 02 的 V5 对照时保持 GPU 数、CTA、算子、margin、频率和通信大小一致。对照 `kernels.csv` 和 `groups.csv` 的覆盖率、耗时与实测方向带宽。AG 看 NVLink RX Requests，RS 看 TX Responses。相同 pause 下实际带宽可能不同，`comm_bus_gbps` 只按逻辑通信量换算。
