# GB200 四卡 Shared15 V5 暂停请求对照

从 Bridge 根目录执行。第三个参数为本机已推送、开发机通过 `git pull` 同步的完整 Bridge SHA。使用新目录，失败保留现场。开发机不执行其他 Git 命令。核对 pull 输出和归档内 sources.sha256。

```bash
suite=examples/scale-down/04-motivation/06-ag-rs-pause/flag-fence
bash "$suite/gb200.sh" results/gb200-pause-01 results/gb200-flag-01 "$BRIDGE_SHA"
```

使用原 SDK 的静态库，在独立副本上依次应用 unroll 和本目录补丁，只重新编译 persistent TU 和测试程序。CUDA 13.0，NCCL 2.32.3-1，单进程四卡，每卡 4 CTA，每 CTA 15 个 worker 和一个 controller，BF16 每卡 128 MiB AG STMC，U=8。通信 CUDA Graph 先启动，GPU 0 控制流在图外。保留 256 B L2 persisting 窗口。无模型层，RMSNorm margin 和 FSDP3 层间同步不适用。

|路径|plan 首列|置 1 操作|
|---|---:|---|
|A|0|waitWorkers 后调用 cuStreamWriteValue32，flags=0|
|B|1|waitWorkers 的线程 0 使用 st.release.sys.global.u32|
|C|2|同一位置使用 st.relaxed.sys.global.u32|

该 flag 为 GPU 0 bitmap 起点加 128 B 的独立对齐 u32。控制器用同一地址的 ld.acquire.sys 读取单个值。首 tile ACK 使用各自的 release/acquire，payload、续传游标、计时记录都不通过置 1 发布。只有此处适用 C。前台不等待 ACK，运行约 500 µs，清零仍使用默认流写入。V5 的组播 OR/AND、读模式和 CTA 内同步均保持原样。参见 [CUDA 13.0 流写入枚举](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-driver-api/group__CUDA__TYPES.html) 和 [PTX 内存模型](https://docs.nvidia.com/cuda/archive/13.0.0/parallel-thread-execution/index.html#memory-consistency-model)。

- primary 先测 0、768，knee 再测 512、576。每配置 32 对无置位和置位回放，轮内打乱顺序，种子和抖动匹配。无置位只执行通信图，BusBW 取 402.653184 MB 除以各轮最慢 rank 毫秒数的中位数。以同周期 A 的 95% 和满载 A 的 95% 分别判断。
- flag.csv 的原始时间单位为 ns。各轮按 GPU 0 的 pre_write 到本地 60 个 seen 最大值计时。全组取 240 个校时后 seen 最大值，保留校时上下界。observed 是 CTA 0 发布者首次读到 1 后的标记。post_write 只标记写指令之后的位置。B/C 可以在 kernel 退出前生效。summary.csv 与 paired.csv 的时延单位为 µs，P95 用 inclusive 插值，配对收益为前者减后者。recovery 从前台结束到全组最晚 next。
- diagnostic 单独在空载和满载下测 32 对同流事件。空对照把写入放在第二个事件之后。空载预填 ACK，满载正常握手。回放完成后读取时间，事件区间包含排队及观测开销。
- capture 每配置另测 16 次，200 kHz 采集四卡 RX Requests。用 Nsys foreground.start 减去设备 work_begin 与 pre_write 的差来估算起点。保留起止两端对齐差，超过 5 µs 剔除静默值。暂停前 −100 到 −10 µs 取每卡中位速率。持续静默从最后一张卡进入持续零值到 +450 µs，至少 15 µs，检查采样间隔和恢复。保留带符号的时间。采样和 kernel 入口都有误差，零计数不能证明在途事务已排空。
- 解压后先运行 `sha256sum -c contents.sha256`，可在副本上运行 `python3 "$suite/measure.py" analyze RUN` 从逐 warp 和 RX 记录复算。原始 Nsys 报告、SQLite 与编译目录留在开发机。核对 api.txt、latency.ptx、wait.sass 和输出校验日志后再判断。A/B 包含流边界变化，B/C 隔离 store 内存序。
