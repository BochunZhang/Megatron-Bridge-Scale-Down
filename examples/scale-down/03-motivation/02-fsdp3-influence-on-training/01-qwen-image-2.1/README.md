# Qwen-Image 2.1 · H20 / H800 FSDP3

从本目录执行。使用 Megatron-LM 68ef19660 和 persistent NCCL v4-wait，单节点单 DP 组。

```bash
bash run_h800.sh --gpu 4 --cta 4 --dry-run
bash run_h800.sh --gpu 8 --cta 2
bash run_h800_pause.sh --gpu 4 --cta 1 --resolution 768
```

4 卡支持每路 1、2、4 CTA，8 卡支持 1、2 CTA。默认跑 512、768、1024 三档正方形图像。每档依次运行串行、并行零暂停、并行历史 AG pause，RS 始终为 0。历史值来自 [H800 原表](../../../../../results/01-analyse-h800/motivation/fsdp3-ag-rs-conflict/fb-comparison.csv)，新配置的最优值待测。独立 pause 入口只测历史值的 50%、75%、100%、125%、150%。

两种 GPU 使用相同入口参数。将 `run_h800.sh` 换成 `run_h20.sh` 即可。默认 BF16，`--precision fp8-linear` 使用 FP8 线性层和 BF16 attention，`--precision fp8-linear-fp8-dpa` 使用 FP8 线性层和 FP8 attention。两种 FP8 模式都用 FP8 参数 AG 和 BF16 RS。每种精度独立输出。用 `--ag-pause-cycles N --resolution 512` 单独复测一个并行点。

8 层、MBS 1、每卡 4 个微批次、训练 10 步，Nsys 采集第 7 至 8 步之间的窗口。默认整步 CUDA Graph、通信先启动、FSDP3 逐层强同步。TE 2.21 的 128 维 Q/K RMSNorm general kernel 在前反向均为每行一个 CTA，走普通 launch，无需全 SM 同时就绪。沿用 27B 的前向不预留、反向串行 C 和并行 2C 的设置以减少争用。用轨迹核实实际 kernel 和网格。

H800 的串行和并行重叠组启用 `ddp.fsdp3_add_after_compute=true`。持久化路径将 RS 的独立输出分片保留至层边界。累加流等本层计算流和对应通信网格都完成后执行 Add，下一层同步等待 Add。最后一层在反向收尾时排空。检查 Nsys 时确认 Add 起点不早于两个前驱的终点，并比较完整层耗时。H20 保留原有调度。

`--include-no-overlap` 在每个分辨率增加通信完成后才计算的基线，单跑可用 `run_h800_no_overlap.sh` 或 `run_h20_no_overlap.sh`。该模式按 MCore 约束关闭 launch-first 和 AG/RS overlap，清除两向 margin，保留 Graph 和 strong sync。

SuperPOD 每个 GPU 作业用独立工作树，先在 CPU 运行 `hopper.sbatch ENV build`，GPU 以 afterok 依赖运行 `hopper.sbatch ENV profile DP CTA PRECISION`。Image 每份 12 个报告，传 `qwen27b` 时执行 27B 默认五组。每个分辨率和精度按 GPU、CTA 汇总 L2–7 的 persistent / compute active 毫秒，另列 no-overlap。以相同配置反向耗时和 AG/RS 尾部差做 pause 复测，未测的点不作最优结论。
