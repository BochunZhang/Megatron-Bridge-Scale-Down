# persistent-kernel-with-pause

独立 CUDA 版本，直接使用 NCCL 对称窗口的 multicast 地址。入口在 [persistent.cuh](persistent.cuh)，[multimem.cuh](multimem.cuh) 提供 BF16 AllGather STMC 和 ReduceScatter LDMC SUM。一个 launch 持续处理一项传输的所有轮次，直到本卡完成或收到让出请求。没有 TP QoS 参数，不替换训练的 NCCL 队列或旧版 kernel。

## 控制接口

每个 rank 独占一个清零、128 B 对齐的 Requests。仅 local 和 global 两个 u32 有效。调用方对这段内存启用 CUDA persisting L2 access policy，示例在 Graph 每个 kernel 节点上设置并回读属性。该属性只提示缓存策略。

| 操作 | 设备端调用 | 作用 |
|---|---|---|
| 局部暂停、恢复 | `change(&r->local, +1)`、`change(&r->local, -1)` | 低 31 位引用计数，只阻止本卡发起新轮次 |
| 全局暂停、恢复 | `change(&r->global, +1)`、`change(&r->global, -1)` | CTA 0 在零与非零之间切换时对本 rank 的 multicast 位做 OR 或 AND |
| 让出 SM | `requestYield(r)` | 原子 OR 设置 local 最高位，优先于两种暂停 |
| 续传 | `clearYield(r)` 后重新 launch | 原子 AND 清除最高位，保留所有暂停引用 |

调用者保证计数增减配对且不溢出。让出位由单个外部调度者持有，直到旧 kernel 结束。计数操作使用 `red.global.add.u32`，减一传入 0xffffffff，不附加硬件 fence，也不能靠它发布其他内存。多播保留 01-bitmap 的系统作用域和别名 fence。暂停或退出时所有线程在 CTA 屏障后执行系统 fence，排空当前轮。这些成本计入响应时延。

## 断点契约

1. 每卡传入相同 rank 顺序的本地 bitmap 副本及其 multicast 地址，最多 64 个 rank。每组独占 bitmap，每个 rank 只有一个发布者。每个 CTA 有一个初始为零的 Cursor。生产调用可传 NoHooks{}。
2. 在 `persistentKernelWithPause<<<blocks, threads, 0, stream>>>(control, task, hooks)` 中，warp 0 轮询，其他 warp 处理同一轮。threads 与 MultimemTransfer 模板参数必须一致，为大于 32 的整 warp 倍数。每个 pack 是 16 B。AG 从本地分片写到所有卡的对应区域，RS 从所有卡对应区域归约到本地分片。输入需预先就绪且保持不变。
3. CTA 只在整轮完成后写入下一轮编号和本 rank 的发布状态。发送中的寄存器、共享内存和 barrier 无需序列化。普通暂停保持驻留，持续轮询，包括本地暂停期间的全局请求。让出时每个 CTA 独立保存并退出。
4. 外部引擎等待旧 launch 完成后，在同一流或显式依赖下执行前台工作、清位、重发。保留原 task、控制区、窗口、输入输出、grid/block 和每个 CTA 的 Cursor。只重发让出的 rank。若退出时仍持有全局暂停，其他卡会等到该 rank 重发并清除 bitmap。退出期间没有后台发布者，不能依赖它传播新请求。
5. 计数器为电平信号。需保证暂停生效时保持到收到 ACK。只向仍在运行的任务发请求，尾部已经完成的 CTA 不再响应。外部引擎负责所有 rank 完成后的同步和窗口回收。

[测试和实机验收](../02-sm-checkpoint/README.md)

默认启用批量读取、双槽控制和并行轮询。原版对照需同时使用 `persistentKernelWithPause<false, false>` 和 `MultimemTransfer<threads, 8, false>`。各配置见[版本对照](../02-sm-checkpoint/README.md#优化版本对照)。
