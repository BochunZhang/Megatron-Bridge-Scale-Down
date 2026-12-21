# Qwen-Image 2.1 · H800 FSDP3

从本目录执行。使用支持逐层强同步的 Megatron-LM 95990a7f5，单节点单 DP 组。

```bash
bash run_h800.sh --gpu 4 --cta 4 --dry-run
bash run_h800.sh --gpu 8 --cta 2
bash run_h800_pause.sh --gpu 4 --cta 1 --resolution 768
```

4 卡支持每路 1、2、4 CTA，8 卡支持 1、2 CTA。默认跑 512、768、1024 三档正方形图像。每档依次运行串行、并行零暂停、并行历史 AG pause，RS 始终为 0。历史值来自 [H800 原表](../../../../../results/01-analyse-h800/motivation/fsdp3-ag-rs-conflict/fb-comparison.csv)，新配置的最优值待测。独立 pause 入口只测历史值的 50%、75%、100%、125%、150%。

8 层 BF16，MBS 1，每卡 4 个微批次，训练 10 步，Nsys 采集第 7 到 8 步之间的窗口。整步 CUDA Graph 开启 FSDP3 逐层强同步，使用高优先级 DP 流。图模式不支持 eager 的通信启动等待。前向不预留 SM，反向串行预留 C，并行预留 2C。核对 config.yaml、图重放、逐层同步 AllReduce、通信 grid 和 RMSNorm backward 时间线后再比较 L2–7。

SuperPOD 每个 GPU 作业使用独立的干净 bridge 和 mcore 工作树。按 hopper.sbatch 头部说明准备 sources.txt 和 sdk.sha256，CPU 运行 build，GPU 以 afterok 依赖运行 profile DP CTA。每个作业在 run-作业号 下生成 9 份报告，索引见 reports.txt。
