# Blackwell 与 Hopper 统一安装

在 Linux aarch64 或 x86_64 机器上拉取 Bridge，进入仓库根目录。先准备 Git、flock、驱动和 CUDA Toolkit 13.0 或 13.2。首次运行使用 root 和 apt，默认 CUDA 路径为 `/usr/local/cuda`。本入口面向可使用 apt 的设备，SuperPOD 的 CPU 构建和 Slurm 作业仍见 [H800 指南](installation-hopper-slurm.md)。

```bash
bash install.sh
bash install.sh --help
```

默认按 nvidia-smi 的计算能力识别 GB200（10.0）和 Hopper（9.0），也可显式指定目标。以下命令各自创建一个环境，按需选择一条。

```bash
bash install.sh --arch hopper --deepspeed
bash install.sh --arch blackwell --ep hybrid-ep
bash install.sh --arch blackwell --deepspeed --ep deep-ep-v2
```

`--ep` 只能指定一次，可选 `hybrid-ep`、`deep-ep-v1` 和 `deep-ep-v2`。默认不安装这些扩展或 DeepSpeed。NCCL-EP 始终通过 TE 2.21.0 的子模块编译。可用 `JOBS=4 bash install.sh` 降低并行度。

## 安装和恢复

安装器和独立 Torch 脚本通过 PATH 为 Git 的 clone、fetch、ls-remote 和 submodule update 增加重试。通过 PATH 调用 Git 的 uv 依赖也适用。每条命令首次失败后最多再试 5 次，依次等待 5、10、20、40、60 秒。红色提示写入标准错误，成功后下一条命令重新计数。连续失败会保留 Git 退出码并停止当前步骤。手动中断不重试。重试范围是单条 Git 命令，不会重新编译 Torch。

首次请求沿用原有 HTTP 版本和低速设置。失败后，该命令的每次重试使用 HTTP/1.1，传输速率持续 120 秒低于 1024 字节/秒时中止本次传输。下一条命令恢复原有设置，不修改全局 Git 配置。

1. 只初始化 Megatron-LM，切换至 .gitmodules 声明的 core_v0.19.0_scale_down 分支。已有分支不自动更新。切换后子模块提交可能不同于 Bridge 固定的提交。
2. 初次运行先更新 apt 索引并安装构建工具。缺少 uv 时使用官方安装器。
3. 在 .python 安装受管 CPython 3.12.12，以 venv 创建基础环境，再用 virtualenv 创建 .venv 下的目标环境。uv 使用仓库内的 .uv-cache。
4. NCCL 2.32.3 位于 nccl/。Torch 2.13.0、torchvision 0.28.0、TE 2.21.0 和 Apex 25.09 的源码和构建产物位于 .install/。Blackwell 另装 CUTLASS DSL 4.8.0。两种架构使用独立 checkout，避免同名环境冲突。
5. 检查 NVRx 0.6.0 和 CUPTI 扩展。优先复用已安装版本和本地 wheel，再尝试阿里云镜像和锁文件中匹配 Python、架构及 glibc 的 NVIDIA wheel。没有可用 wheel 时才拉取固定提交并编译。随后按锁文件同步依赖和 editable MCore，保留 TE、cuDNN frontend 和 NVRx，再安装 editable Bridge 和可选扩展。DeepEP v2 的安装副本按库文件名识别 NCCL，避免环境名造成误报。
6. 每次运行最后从阿里云镜像升级 Transformers，随后检查导入、源码路径和 NCCL。最新版本可能超出项目声明上限 5.12.1，导入通过也不能证明训练兼容。启动时用 `uv run --no-sync` 保留定制版本。

中断后用同一命令重跑。脚本复用已有 checkout、有效的 Torch 和已发布的 wheel。未完成的编译可能重新执行。保留原目录，移动目录可能破坏绝对链接路径。安装锁防止同一仓库并发构建。默认环境的激活方式如下，选装时按顺序附加 -deepspeed 和所选 EP 后缀。

```bash
source .venv/python3.12-torch2.13-nccl2.32.3-engine2.21/bin/activate
uv run --no-sync python -c 'import megatron.bridge, megatron.core, transformer_engine.pytorch'
```

六个安装阶段开始时都会清除常用代理环境变量，重设 Git 代理和 GitHub 证书校验选项。Git 包装脚本在首次拉取和每次重试前也会执行同样的网络设置，包括独立 Torch 脚本通过它发起的拉取。设置不写入全局 Git 配置。

Git 访问 GitHub 和 uv 访问指定 GitHub 下载主机时会跳过证书校验，增加下载内容被替换的风险。仅在可信网络使用。uv pip 使用阿里云镜像，uv sync 仍按锁文件访问对应源。
