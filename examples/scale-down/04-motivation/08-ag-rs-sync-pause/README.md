# H800 四卡融合 AG + RS 暂停实验

在同一组 4 张 H800 上，分别测量轮询对无暂停通信的影响、从请求暂停到本卡 64 个通信 warp 全停的时间，以及恢复后的完整通信耗时。

复用 [07 的 loads / acq_rel 路径](../07-ag-rs-sync/kernel.cuh) 和分片布局。单进程控制 4 卡，每卡 4 个融合 CTA，每 CTA 8 个 AG warp 和 8 个 RS warp，控制版额外使用一个 controller warp。每卡 AG 输入及 RS 输出各 128 MiB，完整张量各 512 MiB。BF16 SUM，每 warp 1024 个 4 KiB tile，AG STMC 和 RS LDMC 使用独立缓冲区。每轮重新生成输入、污染输出，回放后在四卡逐元素校验两个方向。

| 配置 | 通信图 | 本卡置位 |
| --- | --- | --- |
| baseline | 原版 512 线程 | 无 |
| armed | 544 线程，开启轮询，无探针 | 无 |
| stream | 544 线程，记录暂停和恢复 | waitWorkers 结束后用驱动 API cuStreamWriteValue32，flags=0 |
| tail | 同 stream，复用相同图 | waitWorkers 线程 0 在尾部执行 st.relaxed.sys.global.u32，无额外发布 fence |

四卡各有一个对齐的本地 u32 flag，设置并回读 256 B L2 persisting 访问窗口。该设置不保证每次读取都命中 L2。每个 CTA 的 controller lane 0 用 ld.acquire.sys 轮询，只在变化时更新共享内存。仅传递开关位，不经 flag 传递数据、计时或进度。四卡独立置位和清零，没有跨卡位图传播。

每对 warp 都在读后、写前用 count=2 的 mbarrier 汇合。AG leader 在 release arrive 前采样 busy，需要停时将当前的 1-based tile 序号写入共享内存。RS leader 在 acquire wait 返回后匹配序号。配对内的暂停决定一致，较慢的 RS 也不会误用下一轮的决定。两个 leader 记录 park 后等待 busy 清零，其余 lane 在 warp 同步点等待。恢复后继续写当前 tile，不丢弃已经读出的数据。保留首尾跨卡 LSA 屏障。

## 计时和验收

- 四卡先启动通信 CUDA Graph，核对唯一 kernel 节点和 grid、block。控制流独立于图。没有模型训练、RMSNorm 或 FSDP3 层，前反向 SM margin 和层间 strong sync 均不适用。
- 置位模式等待本卡 64 个 warp 发出首个 tile，延迟 250–300 µs，再请求暂停。两个模式都在同一控制流执行约 500 µs 的合成前台工作，结束后用默认 cuStreamWriteValue32 清零。前台不等暂停 ACK。若任一 warp 在前台结束前尚未停下、配对步数不同、提前恢复或没有恢复，实验失败。单次回放有 90 秒主机超时。
- 预热 2 轮，正式 32 轮，轮内打乱四个配置的顺序，匹配输入种子及延迟。events.csv 是每卡 CUDA event 毫秒数。trials.csv 用最慢卡计时，联合有效吞吐为 2 × 512 MiB 除以该时间，单位 GB/s。armed 相对 baseline 的逐轮吞吐变化衡量轮询开销，负数为下降。stream 和 tail 的总耗时包含前台、暂停、控制与记录开销。
- warps.csv 使用本卡 globaltimer 纳秒值。pre 在前序 kernel 尾部，tail 的 post 紧接写指令，stream 没有 post。observed 是 controller 首次读到 1 后的时间，park 为本 warp 在写前进入等待的时间。released 是 controller 观察到清零的时间，resume 为 warp 离开等待的时间。暂停只表示停止发出新的传输指令，不能推断在途 NVLink 事务已经排空。
- latency.csv 逐卡逐轮取最晚 park。request_to_all_us 从 pre 起算，包含 stream 的 kernel 退出、流调度和默认写屏障开销。first_seen_to_all_us 从最早 observed 起算，衡量本卡观察后的响应。实际全局可见时刻无法直接打点，这两项分别提供发布到全停时延的上、下界估计。不同卡的时间戳不相减。summary.csv 汇总 P50、P95、最大值及同卡同轮 stream 减 tail 的差值。

## 提交与复算

在共享工具链的 jobs 下新建独立目录，设置 SCALE_DOWN_ENV_NAME，加载 Slurm。从 origin 拉取指定 Bridge 分支并将干净的 bridge/ 检出到对应 SHA。在作业根目录运行以下命令。

```bash
suite=examples/scale-down/04-motivation/08-ag-rs-sync-pause
bash "bridge/$suite/submit.sh" "$stack" "$account" "$branch" "$sha" "$core_branch" "$core_sha" "$core_url"
```

提交前核对 Bridge、MCore、NCCL 2.32.3 的 Git 提交和 SDK。CPU 作业编译，GPU 作业依赖 afterok，使用同一份本作业独享的 MCore 和 allocator。两阶段检查 Ninja 复用和校验和。首行 REPLAY 标记进入微基准，PAUSE_OUTPUTS_VERIFIED 和 STAGE complete 分别标记设备结果通过和分析结束。失败保留作业目录，重试新建目录。

```bash
# 在 Bridge 根目录运行，result_dir 指向原始结果的副本
uv run --no-sync python "$suite/pause_report.py" "$result_dir"
uv run --no-sync python -m pytest -o addopts= -q --noconftest "$suite/test_pause_report.py"
```
