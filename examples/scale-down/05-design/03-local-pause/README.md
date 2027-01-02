# 03 · 本卡暂停

从 Bridge 根目录运行 `bash examples/scale-down/05-design/03-local-pause/run.sh`。本测试单独编译，只有 rank 0 的本地计数器通过 red.global.add.u32 成对加一和减一。控制 warp 将状态变化发布到 CTA 内，数据 warp 在各自的 4 KiB 边界等待，清位后原地继续。前台无需等待停发确认，保持 100 µs。其他卡没有暂停请求。无 bitmap、退出或重发。

[测试配置、带宽口径和恢复时间](../02-sm-checkpoint/README.md#02-和-03-的公共指标)

### 可选的四卡融合测试

GB200 入口加 `--mbarrier` 可切换到默认 10 CTA、每 CTA 8 对 AG/RS warp 和 1 个控制 warp 的融合测试。[命令、独立功能范围及带宽对照](../../05-desgin-scenario/README.md#融合-ag--rs-的---mbarrier-模式)。
