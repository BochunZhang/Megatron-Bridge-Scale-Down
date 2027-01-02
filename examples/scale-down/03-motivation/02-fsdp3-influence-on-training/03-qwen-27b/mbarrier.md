# 09 · Qwen3.5 27B 的 AG / RS mbarrier 对照

原 01 和 06 的入口及默认库保留。09 同时提供 03 的 8 层实验和 05 的端到端实验。每档 CTA 运行 8 组。每档 W 依次运行关闭和开启 mbarrier 两组，固定每个 CTA 的 warp 划分和计算侧 SM 预留。C 默认先取同平台、同 DP 的 01 首档，再运行 C=2，自动去重。GB200 DP16 额外运行 C=4，默认顺序为 2 → 4。DP32/64 默认顺序为 1 → 2。这三个规模各运行 16 组。指定 `--cta 1|2|4|6` 时仅运行指定档。

`--reverse` 将整轮测试倒序执行，所有节点须使用相同参数。GB200 DP16 先跑 CTA=4，再跑 CTA=2。DP32/64 先跑 CTA=2，再跑 CTA=1。每档依次运行 mbarrier 4+4、warp 4+4、mbarrier 6+6、warp 6+6、mbarrier 8+8、warp 8+8、Overlap、Serial。指定 `--cta 1 --lock --reverse` 只倒序跑 CTA=1，并锁频到 1800 MHz。正序和逆序分两次启动，使用不同运行时间戳或结果根目录。

H800 09 对照实验可加 `--no-sm-margin`，将所有组的前向和反向 RMSNorm、TE GEMM 的 SM margin 显式设为 0，通信 CTA 数保持不变。保留 full_iteration、comm-first 和逐层 strong sync。请单独指定结果目录，汇总时同样给 `summarize_mbarrier.py` 加 `--no-sm-margin` 校验三项设置。

默认沿用系统时钟策略。加 `--lock` 时，每个节点对训练可见的 GPU 设置 1800 MHz 核心频率，所有档位共享，HBM 不变。需要调频权限，设置失败时停止。退出时重置为自动调频，不会恢复此前的自定义锁频。记录的 `gpu_clocks=1800,1800` 为请求值，功耗或温度限制仍可能影响实际频率。

| 顺序 | 反向混合批次 | 物理 CTA 数 | 前向 / 反向 RMSNorm margin |
|---|---|---:|---:|
| 01-serial | 先 RS 后 AG | C | C / C |
| 02-overlap | 分 CTA 并发，两个方向各 C | 2C | C / 2C |
| warp-W-W | 同 CTA，W 个 AG warp 和 W 个 RS warp 独立推进 | C | C / C |
| mbarrier-W-W | 同 CTA，warp i 与 i+W 读后写前汇合 | C | C / C |

W 依次为 8、6、4。混合批次每 CTA 分别启动 512、384、256 个线程，CTA 数不变。八组使用同一份新库，AG 和 RS 的 pause 都为零。仅三个 mbarrier 组设置 `NCCL_MULTIMEM_MBARRIER=1`。固定 BF16、FSDP3、全注意力、序列 4096、MBS 1、GBS 4×DP、full_iteration CUDA Graph、comm-first 和前反向逐层 strong sync。09 在端到端入口也默认启用 strong sync，结果进入 `05-qwen-27b-end-to-end-sync`。H800 的 TE GEMM margin 取反向值。分 CTA 与共享 CTA 的资源占用不同，应单列两者的差异。

沿用 [07 的 loads / release-acquire](../../04-motivation/07-ag-rs-sync/README.md)。混合批次使用同一 CTA 内的 W 个共享内存 mbarrier，每对 warp 的两个 leader 先交换按地址对齐和 CTA 分配后的循环上界。每个共同的 4 KiB tile 在 AG 本地读和 RS LDMC 后、AG STMC 和 RS 本地写之前同步一次。两边各自处理剩余 tile、标量头尾和没有配对的任务。保留原来的跨卡同步、图启动依赖及梯度累加顺序。该同步控制本地 warp 的推进，不能说明 NVLink 在途事务已经排空。

## 构建与正确性

默认从 `uv run --no-sync python` 的导入路径定位已安装的 Megatron-LM，包括可编辑安装。仅需覆盖安装版本时才设置 `MEGATRON_LM_DIR`。请使用支持 6+6 的 `core_v0.19.0_scale_down`。旧版 `fa657bea` 不接受 12 个 warp。每个微批的前向入口 AG、反向入口 AG 和反向末尾排空 RS 使用标准 NCCL，参见[入口和尾部规则](README.md#入口-ag-和反向末尾-rs)。只有同时包含 RS 和 AG 的批次进入 warp kernel。单方向批次仍用原有 16 warp 路径。

在 Bridge 根目录重新构建。已有旧补丁目录时，先保留旧目录，给安装命令指定新的 `--dest`，并将 `FSDP3_PERSISTENT_NCCL_LIB` 指向新库。GB200 选 sm_100，H800 选 sm_90。默认在独立的 `nccl/nccl-2.32.3-persistent-multimem-ag-rs-mbarrier` 下应用当前 persistent 补丁及增量补丁，NCCL 基线为 `12df1a11afad322be5a204a2db890161cbf8131d`。如显式设置了 `FSDP3_PERSISTENT_NCCL_LIB`，须指向该构建的 libnccl.so.2。旧库缺少必要符号会在训练前报错。

```bash
installer=install/install-nccl-2.32.3-persistent-multimem-ag-rs.sh
arch=sm_100
bash "$installer" --arch "$arch" --mbarrier
```

在同一 NVLS 域的 4 卡环境先做逐元素验证。图测试检查实际捕获的 mbarrier kernel、通信启动事件和三次回放，包含不等长、非对齐和最后一轮单独 RS。FIFO 测试覆盖图捕获前的动态队列。使用 SuperPOD 时执行项目规定的 Git 同步、独立 MCore / allocator 构建及校验，在 CPU 分区构建，在 GPU 分区运行测试。

```bash
for w in 8 6 4; do
  for mode in --smoke-test --graph-test; do
    bash "$installer" --arch "$arch" --mbarrier --check-only "$mode" 4 \
        --warp-specialization "$w" "$w" --ctas 2 --ag-type bf16 --rs-type bf16 --op sum || exit 1
  done
done
```

## 运行与读数

多节点在每个节点设置独立 NODE_RANK、相同 MASTER_ADDR 和共享结果目录。下例的 GB200 每节点 4 卡。05 沿用 GB200 DP8 的 48 层、DP16/32/64 的 64 层，以及 H800 DP4 的 6 层和 DP8 的 10 层。短模型用 03 目录下同名入口。

```bash
suite=examples/scale-down/03-motivation/02-fsdp3-influence-on-training
bash "$suite/05-qwen-27b-end-to-end/run_gb200_09_fsdp_ag_rs_overlap_mbarrier.sh" --gpu 32 --nnode 8 --lock
bash "$suite/05-qwen-27b-end-to-end/run_h800_09_fsdp_ag_rs_overlap_mbarrier.sh" --gpu 4 --cta 2
```

对一个完整的 `dp*-cta*-09-*` 目录运行汇总，可用原始结果或 `09_fsdp_ag_rs_overlap_mbarrier_simplify` 下载包。只含日志的包缺少配置和报告。指定 --nsys 时检查节点 0 每档的两个 warp 组是否分别执行了 `_warp_specialization` 和 `_warp_mbarrier`。省略时仅提供日志时间对照。

```bash
uv run --no-sync python "$suite/script/summarize_mbarrier.py" "$run_dir" --nsys nsys
```

每组训练 10 步，汇总要求正常退出、图捕获完成、loss 有限且步数齐全。取第 5、6、10 步的迭代时间中位数，避开预热、捕获、第 7–8 步采集窗口和第 9 步可能的 profiler 退出开销。保留全部 10 步原始时间。吞吐变化为 `T对照 / T同步 − 1`，耗时降幅为 `1 − T同步 / T对照`。正值代表改善。核对 Nsys 中实际图节点、入口等待、末尾 RS 和各组 loss / grad norm，按同一硬件与 CTA 配置重复测量后再判断收益。
