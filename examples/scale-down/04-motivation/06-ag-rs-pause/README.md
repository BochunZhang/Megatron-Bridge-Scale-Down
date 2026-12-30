# GB200 四卡 Shared15 响应测试

比较前序 kernel 源码置位、NVBit 前序出口或前台入口插桩、独立 kernel 发布 flag，请用 [bitmap 多卡测量](../../05-design/01-bitmap/README.md)。

比较 1、2、4、8 路展开并分别搜索暂停周期，请使用 [GB200 与 H800 四卡实验入口](unroll/README.md)。本页原始实验保持 8 路展开。

使用单节点四张同一 NVLink 域的 GB200，单进程运行。请先取得节点分配，保留调度器设定的 CUDA_VISIBLE_DEVICES。不要用四个进程启动。需要 Bash、Git、GNU make、G++、Python 3.10+、支持 sm_100a 的 CUDA 开发工具链和驱动。采集另需带 GPU Metrics 权限的 Nsight Systems。避免其他负载或采样器共用 GPU。

在本文所在目录运行。离线包随附固定版本 nccl.bundle。在仓库直接运行时可设置 NCCL_SOURCE 为带 v2.32.3-1 标签的本地 Git 仓库绝对路径，未提供时安装器从 GitHub 拉取。编译产物放在新目录，不改系统 NCCL。推荐使用无空格绝对路径。

```bash
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
bash gb200.sh all "$PWD/run-01"
```

也可以分阶段执行，使用另一个全新目录。build 与 post 不占用 GPU，需要各阶段使用相同的路径和工具链。若单独运行 post，使用与 capture 相同的 nsys 版本。

```bash
run="$PWD/run-02"
JOBS=8 bash gb200.sh build "$run"
bash gb200.sh device "$run"
bash gb200.sh capture "$run"
bash gb200.sh post "$run"
```

- build 从 NCCL 2.32.3-1 的 12df1a11afad322be5a204a2db890161cbf8131d 构建独立 bitmap probe，核对导出符号、架构和 host test。device 核对加载路径，执行 960 次无置位和 960 次置位，输出 device.md。设备条件不满足会失败。
- capture 生成 16 份报告共 512 次置位。post 导出 SQLite、验证配对、生成 response.md 和 results.tar.gz。保留原始目录。post 可重跑，会重建导出和汇总。失败时保留日志，避免在同一目录重复采集。无采集权限时先执行 build 和 device，设备计时不能替代链路 T50。
- 离线复算可把 results.tar.gz 解到空目录，运行 `python3 response.py 解压目录`。只复算设备结果加 `--device`。不需要 CUDA、Nsys 或第三方 Python 包。results.sha256 覆盖顶层结果，原始 nsys-rep、SQLite、SDK 留在测量节点。
- device_trials.csv 保留逐轮状态和 ns 时间，handoffs.csv 按 CTA 记录第 1、8、15 个 worker 观察到暂停的时间，起点为本 CTA 写 shared busy 前标记。after 为末批标记晚于该起点的 warp 数。warp-summary.csv 分卡汇总，rank 0 为发起端。summary.csv 是 V5 减 V4 配对分析，含 OR、AND、恢复、T50 和有效数。silence.csv 保留采集状态。检查缺样、漏检、晚停、提前恢复和 profile.log 告警。报告生成成功不代表所有指标有效。
- 复用 H800 八点，CTA 1 至 4 分别采用 AG 1024/4096/7168/10240 和 RS 1024/768/8192/3584 cycles。每卡 BF16 128 MiB，CUDA Graph，通信先启动，GPU 0 置位后运行 500 µs 合成 kernel 再清位。无训练层、RMSNorm 或 FSDP3 层间同步。每 CTA 15 个 worker，1 个 controller。两版都无显式 alias fence，V4 用 release.sys，V5 用 relaxed.sys。对照仅反映这组固定周期下的表现。
- T50 从写入区间中点估计，按连续三个采样区间低于或等于基线一半的首个区间计算。零流量为四卡目标计数器共同持续为零至 450 µs 的起点，至少持续 15 µs。AG 取 RX Requests，RS 取 TX Responses。200 kHz 名义步长 5 µs，检查 links.csv 的 step_ns 和上下界。恢复从前台结束计至全组下一批标记，不代表恢复至满带宽。

## 从 Bridge 仓库制作离线包

在本目录运行 `bash package.sh /path/to/nccl-2.32.3 gb200-bitmap.tar.gz`，使用含完整 v2.32.3-1 历史的本地 Git 仓库。脚本展开共用源码的符号链接，附带固定标签的 Git bundle。将包传到节点，执行 `tar xzf gb200-bitmap.tar.gz && cd gb200-bitmap && sha256sum -c SHA256SUMS`。离线包无需 Bridge checkout，仍需要本机 CUDA 工具链。
