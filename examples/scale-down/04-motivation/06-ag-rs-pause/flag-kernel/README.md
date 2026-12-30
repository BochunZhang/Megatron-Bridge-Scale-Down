# 在四卡 persistent AllGather 上比较独立写入和 NVBit 插桩

2026-12-30。GB200 和 H800 分开报告。每端单进程四卡，BF16 每卡 128 MiB，AG STMC，Shared15 V5，每卡 4 CTA，U=8，256 B L2 persisting。沿用通信先启动的 CUDA Graph，GPU 0 图外控制流等待所有 worker 首个 tile 后抖动 250–300 µs。没有模型层，RMSNorm margin、FSDP3 层间同步均不适用。前台不等待暂停 ACK。

## 启动

GB200 在已分配四卡的开发环境、Bridge 根目录执行，参数为本机推送且已同步的完整 Bridge SHA。基座为 results/gb200-pause-01，首次输出到 results/gb200-kernel-01。可用第二个参数指定新的重试目录。

```bash
suite=examples/scale-down/04-motivation/06-ag-rs-pause/flag-kernel
bash "$suite/gb200.sh" "$BRIDGE_SHA" results/gb200-tail-01
```

若 DSW 无法访问官方发布站，可将未改动的 aarch64 官方压缩包放入 `results/nvbit-182-c8d2459f-aarch64.tar.bz2`。GB200 入口优先使用显式 NVBIT_ARCHIVE，其次检查该缓存，二者都未设置时在线下载。所有来源均执行相同的完整 SHA256 校验。

H800 在 SuperPOD 登录节点新建的共享 jobs 子目录执行，bridge 为与 origin 同步的干净 checkout。参见 [H800 指南](../../../../../h800.md)。沿用 h800-bitmap 的 SHA 核验、独立 MCore 和 allocator 构建检查。CPU 构建、normal 四卡采集、CPU 复算打包以 afterok 连接，输出在 flag-kernel 下。使用此前已配置的 SCALE_DOWN_ENV_NAME。

```bash
bash "bridge/$suite/h800.sh" "$STACK" "$HPC_ACCOUNT" "$BRIDGE_BRANCH" "$BRIDGE_SHA" \
    "$MCORE_BRANCH" "$MCORE_SHA" "$MCORE_ORIGIN"
```

[构建脚本](nvbit.sh)从 [NVlabs 官方 1.8.2](https://github.com/NVlabs/NVBit/releases/tag/v1.8.2) 取得与 CPU 架构匹配的包并核验 SHA256。也可预设 NVBIT_ARCHIVE 为已下载的官方 tar.bz2 路径。使用现有 CUDA 13.0、nvdisasm 和 NCCL 2.32.3-1。补丁只应用在运行副本上。

## 对照

独立编译的 [pausePlaceholder](placeholder.cu) 只做约 500 µs 的时间占位，记录起止时间，不访问 flag。固定 1 CTA、1 线程，入口和唯一无条件 EXIT 都只执行一次。此处模拟高优先级通信的持续时间，后台为真实四卡 AG。不能推广为真实多 CTA 通信的最后一个 CTA 退出保证。

|组|置 1|清 0|额外控制 kernel 数|进程|
|---|---|---|---:|---|
|A|默认流写|默认流写|0|native|
|C|waitWorkers 尾部|默认流写|0|native|
|D|独立 kernel|默认流写|1|native|
|K|独立 kernel|独立 kernel|2|native|
|L|与 K 相同|与 K 相同|2|加载 NVBit，无插桩|
|N|占位 kernel 首指令前|同一 kernel 的 EXIT 前|0|NVBit 动态插桩|
|T|waitWorkers 正常返回的条件 EXIT 前|占位 kernel 的 EXIT 前|0|NVBit 动态插桩|

T 与 N 在各自的进程内预热，使用同一可执行文件和相同清零方式。T 沿用未内联置位的 Stream 路径，主机不提交置位或清零。运行时识别 pre_write 时间戳写回后紧邻的条件 EXIT，跳过超时、非首线程、未计时返回和源码融合路径的最终 EXIT。仅执行该退出的线程 0 写 flag。独立预热预填 ACK，检查未计时返回不置位、计时返回在启动占位 kernel 之前恰好写入一次，随后验证占位退出时清零。实测不增加 launch、同步或 ACK 等待。分析端将该 EXIT 偏移与本轮原始 SASS 对照，缺少证据则报错。

重点看同周期的 N−T 和 C−T 配对差。T 的 dispatch 只包含从 pre_write 到插桩写前的指令，包括前序时间戳落盘和插桩序言。N 的该区间还跨过 kernel 边界。on_to_local 和 on_to_foreground 均从实际写前标记起算，local_minus_fg 为正表示本卡停发晚于前台开始。T 即使缩短了本地暂停，也要同时看前台是否推迟及全组是否仍有重叠。

独立写入和插桩都使用 st.relaxed.sys.global.u32，只有 flag 本身传递请求，不发布附带数据。D 对 A/C 隔离置位路径，D 对 K 隔离恢复路径，L 对 K 检查工具加载影响。L 和 N 独立进程配对，可能受到进程间漂移影响。工具只绑定 GPU 0 的固定地址，首次插桩在无通信预热时完成。检查装载、目标名、两处 SASS 偏移、设备端单次命中、起止次序、全部停发、恢复游标、回零和全量输出。H800 若有明确不支持的证据，保留日志并单列 C；不把 C 记作 NVBit 成功。未命中、超时和数据错误需排查。NVBit 与 Nsys 不能合采，本次使用设备时钟，不据此判断 NVLink 静默。

各进程先 0、768，再 512、576，各点 32 对无置位和置位回放，按 repeat 匹配 jitter 和 seed。主指标从 waitWorkers 的 pre_write 到本地 60 个 seen 最大值，group 取校时后 240 个 seen 最大值。on_span 和 off_span 只包围写指令，不代表完成可见性。恢复从占位工作结束到最晚 next。时延单位 µs，P95 采用 inclusive 插值。local_after_fg 统计占位开始后才本地全停的次数。BusBW 按无置位回放各轮最慢 rank 毫秒数的中位数计算，检查同周期 A 的 95% 和本地 P95 低于 10 µs。

ZIP 包含原始逐 warp 记录、计划、日志、SASS、结果表与哈希。解压后运行 `sha256sum -c contents.sha256`，在副本运行 `python3 "$suite/measure.py" analyze EXTRACTED_DIR` 复算。原始 SDK、NVBit 发布包、工具和可执行文件保留在运行机。
