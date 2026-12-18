# 在 Hopper GPU 上安装 Scale-Down 环境

适用于 Linux x86_64 上的 Hopper GPU（H100、H800、H200，`sm_90`）。在 Megatron-Bridge 仓库根目录打开 Bash，选择一种方式安装。

- [手动安装](#manual) 给出从源码编译和安装的完整命令，不执行版本检查、GPU 测试或通信探针。
- [脚本安装](#scripts) 可以一键安装或分阶段运行，保留脚本内置的检查。

SuperPOD 用户请看 [Slurm 安装指南](installation-hopper-slurm.md)。Blackwell 用户请看 [Blackwell 安装指南](installation-blackwell.md)。

两种方式均使用 CUDA Toolkit 13.0.3（含 nvcc 和 CUPTI）、GCC/G++ 13、Python 3.12.12 和 uv。提前准备 NVIDIA 驱动、Git、make、binutils 和 uv，确保可以访问 GitHub 和 Python 包源。需要 torchvision 图像解码功能时，先安装 PNG、JPEG 和 WebP 开发包。

<a id="manual"></a>

## 方式一　手动安装

以下命令用于首次安装。在同一个 Bash 终端按顺序执行，按本机路径修改 `CUDA_HOME`。示例使用 4 个并行编译任务，可按内存调整 `JOBS`。

### 1. 创建 uv 环境

```bash
git submodule update --init 3rdparty/Megatron-LM
export BRIDGE_ROOT="$PWD"
export STACK="$BRIDGE_ROOT/.hopper-stack"
export CUDA_HOME=/usr/local/cuda-13.0
export JOBS=4
export MAX_JOBS="$JOBS" TORCH_CUDA_ARCH_LIST=9.0
export UV_PYTHON_INSTALL_DIR="$STACK/python" UV_CACHE_DIR="$STACK/uv-cache"
export UV_PROJECT_ENVIRONMENT="$BRIDGE_ROOT/.venv/python3.12-torch2.13-nccl2.32.3-engine2.21-hybird-ep"
export NCCL_HOME="$STACK/src/nccl-2.32.3/build-sm_90"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$NCCL_HOME/lib:$CUDA_HOME/extras/CUPTI/lib64:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

work="$STACK/build"
mkdir -p "$STACK/src" "$work"
uv python install 3.12.12
uv venv --python 3.12.12 "$UV_PROJECT_ENVIRONMENT"
source "$UV_PROJECT_ENVIRONMENT/bin/activate"
py="$VIRTUAL_ENV/bin/python"
```

### 2. 编译 NCCL 2.32.3

只构建 Hopper 所需的共享库和头文件。保留 `$NCCL_HOME`，编译和运行 Torch 都会用到它。

```bash
git clone --depth 1 -b v2.32.3-1 https://github.com/NVIDIA/nccl.git "$STACK/src/nccl-2.32.3"
make -C "$STACK/src/nccl-2.32.3" -j"$JOBS" src.build \
    CUDA_HOME="$CUDA_HOME" BUILDDIR="$NCCL_HOME" \
    NVCC_GENCODE="-gencode=arch=compute_90,code=sm_90"
```

### 3. 编译 PyTorch 2.13.0 和 torchvision 0.28.0

单独创建 Torch 编译环境，避免其 NumPy 和 setuptools 版本影响训练环境。以下各段沿用同一组目录变量。

```bash
torch_src="$work/torch/pytorch-v2.13.0"
vision_src="$work/torch/vision-v0.28.0"
wheels="$work/torch/wheels/torch-2.13.0-external-nccl"
raw="$work/torch/wheels/raw-torch-2.13.0"
mkdir -p "$wheels" "$raw"
git clone --depth 1 --recurse-submodules -b v2.13.0 https://github.com/pytorch/pytorch.git "$torch_src"
git clone --depth 1 --recurse-submodules -b v0.28.0 https://github.com/pytorch/vision.git "$vision_src"

uv venv --python "$py" "$work/torch/build-env"
bpy="$work/torch/build-env/bin/python"
UV_NO_CONFIG=1 uv pip install --python "$bpy" -r "$torch_src/requirements-build.txt"
UV_NO_CONFIG=1 uv pip install --python "$bpy" -r "$torch_src/requirements.txt" build wheel patchelf
```

从该版本 PyTorch 的构建配置读取 CUDA 13.0 依赖和 Triton 版本。去掉 `nvidia-nccl-cu13`，让训练进程使用第 2 步的共享库。

```bash
(
set -e
export PATH="$(dirname "$bpy"):$PATH" UV_NO_CONFIG=1
export PYTORCH_BUILD_VERSION=2.13.0+cu130 PYTORCH_BUILD_NUMBER=1
cd "$torch_src"
"$bpy" - "$work" <<'PY'
import importlib.util
import shlex
import sys
from pathlib import Path

def load(path):
    spec = importlib.util.spec_from_file_location(Path(path).stem, Path(path).resolve())
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

work = Path(sys.argv[1])
env = load(".ci/manywheel/build_env_setup.py").cuda_build_env("13.0", "x86_64")
matrix = load(".github/scripts/generate_binary_build_matrix.py")
reqs = [r.strip() for r in matrix.PYTORCH_EXTRA_INSTALL_REQUIREMENTS["13.0"].split("|")]
reqs = [r for r in reqs if not r.startswith("nvidia-nccl-")]
numpy = load(".ci/manywheel/build_install_deps.py").numpy_pin()
(work / "cuda-build.txt").write_text("\n".join([*reqs, f"numpy=={numpy}"]) + "\n")
triton = Path(".ci/docker/triton_version.txt").read_text().strip()
env["PYTORCH_EXTRA_INSTALL_REQUIREMENTS"] = " | ".join([*reqs, f"triton=={triton}"])
(work / "torch.env").write_text("".join(f"export {k}={shlex.quote(v)}\n" for k, v in env.items()))
PY
uv pip install --python "$bpy" -r "$work/cuda-build.txt"
)
```

为 cuDNN 和 cuSPARSELt 创建链接器需要的无版本库名，随后构建 Torch wheel。括号将构建变量限制在子进程内。

```bash
(
set -e
export PATH="$(dirname "$bpy"):$PATH"
source "$work/torch.env"
for name in cudnn cusparselt; do
    src="$work/torch/build-env/lib/python3.12/site-packages/nvidia/$name"
    dest="$work/torch/$name"
    mkdir -p "$dest/lib"
    ln -sfn "$src/include" "$dest/include"
    for so in "$src"/lib/lib*.so.*; do
        ln -sf "$so" "$dest/lib/$(basename "$so")"
        ln -sf "$so" "$dest/lib/$(basename "${so%%.so.*}").so"
    done
done
export USE_CUDA=1 USE_NCCL=1 USE_SYSTEM_NCCL=1 USE_STATIC_NCCL=0
export NCCL_ROOT="$NCCL_HOME" NCCL_ROOT_DIR="$NCCL_HOME"
export NCCL_INCLUDE_DIR="$NCCL_HOME/include" NCCL_LIB_DIR="$NCCL_HOME/lib"
export CUDNN_ROOT="$work/torch/cudnn" CUDNN_ROOT_DIR="$work/torch/cudnn"
export CUDNN_INCLUDE_DIR="$CUDNN_ROOT/include" CUDNN_LIB_DIR="$CUDNN_ROOT/lib"
export CUSPARSELT_ROOT="$work/torch/cusparselt"
export CUSPARSELT_INCLUDE_DIR="$CUSPARSELT_ROOT/include" CUSPARSELT_LIBRARY="$CUSPARSELT_ROOT/lib"
export TORCH_CUDA_ARCH_LIST=9.0 BUILD_TEST=0 USE_FBGEMM=1 USE_GOLD_LINKER=OFF
export PYTORCH_BUILD_VERSION=2.13.0+cu130 PYTORCH_BUILD_NUMBER=1 TORCH_PACKAGE_NAME=torch
export GPU_ARCH_TYPE=cuda GPU_ARCH_VERSION=13.0 DESIRED_CUDA=cu130 MAX_JOBS="$JOBS"
cd "$torch_src"
"$bpy" -m build --wheel --no-isolation --outdir "$raw"
)
```

用 PyTorch 自带的 wheel 工具写入 CUDA 库的 RUNPATH，移除随包安装的 NCCL 搜索目录。然后把 Torch 安装到训练环境，再编译 torchvision。

```bash
PATH="$(dirname "$bpy"):$PATH" "$bpy" - "$torch_src" "$raw" "$wheels" <<'PY'
import importlib.util
import shutil
import sys
from pathlib import Path

src, raw, wheels = map(Path, sys.argv[1:])
spec = importlib.util.spec_from_file_location("repair_wheel", src / ".ci/manywheel/repair_wheel.py")
repair = importlib.util.module_from_spec(spec)
spec.loader.exec_module(repair)
repair.PATCHELF = shutil.which("patchelf")
paths = repair.cuda_rpaths("13.0").split(":")
paths.remove("$ORIGIN/../../nvidia/nccl/lib")
rpath = ":".join([*paths, "$ORIGIN"])
repair.repair_wheel(next(raw.glob("torch-*.whl")), wheels, repair.detect_libgomp(),
                    [], [], [], f"{rpath}:$ORIGIN/lib", rpath, force_rpath=False)
PY
UV_NO_CONFIG=1 uv pip install --python "$py" "$wheels"/torch-*.whl build wheel packaging ninja pyyaml "setuptools<80"
(
cd "$vision_src"
export BUILD_VERSION=0.28.0+cu130 PYTORCH_VERSION=2.13.0 FORCE_CUDA=1
"$py" -m build --wheel --no-isolation --outdir "$wheels"
)
UV_NO_CONFIG=1 uv pip install --python "$py" "$wheels"/torchvision-*.whl
```

### 4. 编译 Transformer Engine 2.21.0

使用训练环境中 Torch 配套的 cuDNN，另装 cuDNN frontend 1.29.0。以下编译参数在第 5 步仍会用到。

```bash
te="$STACK/src/TransformerEngine-v2.21.0"
git clone --depth 1 --recurse-submodules -b v2.21.0 https://github.com/NVIDIA/TransformerEngine.git "$te"
UV_NO_CONFIG=1 uv pip install --python "$py" \
    'nvidia-cudnn-frontend==1.29.0' 'cmake>=3.21' 'pybind11[global]' \
    ninja pip wheel packaging einops importlib-metadata onnx onnxscript pydantic nvdlfw-inspect

export CUDA_PATH="$CUDA_HOME" FORCE_CUDA=1 NVCC_THREADS=1
export NVTE_FRAMEWORK=pytorch NVTE_CUDA_ARCHS=90 NVTE_WITH_NCCL_EP=0
export NVTE_NO_LOCAL_VERSION=1 NVTE_RELEASE_BUILD=0 NVTE_WITH_CUTEDSL=0
export CUDNN_HOME="$VIRTUAL_ENV/lib/python3.12/site-packages/nvidia/cudnn"
export CUDNN_PATH="$work/bridge-cudnn"
mkdir -p "$CUDNN_PATH/lib" "$work/te-wheels"
ln -sfn "$CUDNN_HOME/include" "$CUDNN_PATH/include"
for so in "$CUDNN_HOME"/lib/lib*.so.*; do
    ln -sf "$so" "$CUDNN_PATH/lib/$(basename "$so")"
    ln -sf "$so" "$CUDNN_PATH/lib/$(basename "${so%%.so.*}").so"
done
export CUDNN_INCLUDE_PATH="$CUDNN_PATH/include" CUDNN_LIBRARY_PATH="$CUDNN_PATH/lib"
export CPATH="$CUDNN_INCLUDE_PATH${CPATH:+:$CPATH}"
export CPLUS_INCLUDE_PATH="$CUDNN_INCLUDE_PATH:$CUDA_HOME/include:$CUDA_HOME/include/cccl:$NCCL_HOME/include${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
export LIBRARY_PATH="$CUDNN_LIBRARY_PATH:$NCCL_HOME/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
export LD_LIBRARY_PATH="$CUDNN_HOME/lib:$LD_LIBRARY_PATH"
export NVTE_CMAKE_EXTRA_ARGS="-DCUDNN_INCLUDE_DIR=$CUDNN_INCLUDE_PATH -DNCCL_INCLUDE_DIR=$NCCL_HOME/include"
UV_NO_CONFIG=1 uv build --wheel --no-build-isolation --python "$py" --out-dir "$work/te-wheels" "$te"
UV_NO_CONFIG=1 uv pip install --python "$py" --no-deps "$work"/te-wheels/transformer_engine-*.whl
```

### 5. 安装 Megatron-Core 和 Megatron-Bridge

先从源码构建 NVRx 的 CUPTI 扩展。随后用 `--inexact` 保留本地安装的包，跳过锁文件中的 TE、cuDNN frontend 和 NVRx。Bridge 的隔离构建环境通过约束文件使用第 3 步生成的 Torch wheel。

```bash
nvrx="$STACK/src/nvidia-resiliency-ext-0.6.0"
git clone --depth 1 -b v0.6.0 https://github.com/NVIDIA/nvidia-resiliency-ext.git "$nvrx"
UV_NO_CONFIG=1 uv build --wheel --python "$py" --out-dir "$work/nvrx-wheels" "$nvrx"
UV_NO_CONFIG=1 uv pip install --python "$py" --no-deps "$work"/nvrx-wheels/nvidia_resiliency_ext-*.whl

export FAST_HADAMARD_TRANSFORM_FORCE_BUILD=TRUE UV_CONCURRENT_BUILDS=1
uv sync --frozen --inexact --only-group build --no-install-package nvidia-cudnn-frontend
uv sync --frozen --inexact --group build --extra te --no-install-project \
    --no-install-package transformer-engine --no-install-package nvidia-cudnn-frontend \
    --no-install-package nvidia-resiliency-ext
printf 'torch @ file://%s\n' "$wheels"/torch-*.whl > "$work/bridge-build-constraints.txt"
UV_NO_CONFIG=1 uv pip install --python "$py" --no-deps --editable . \
    --build-constraints "$work/bridge-build-constraints.txt"
```

### 6. 按需安装扩展

**Apex 25.09** 用于融合权重梯度计算。移除该扩展在 CUDA 13 下不支持的旧架构列表，沿用 `TORCH_CUDA_ARCH_LIST=9.0`。

```bash
(
set -e
apex="$STACK/src/apex-25.09"
git clone --depth 1 -b 25.09 https://github.com/NVIDIA/apex.git "$apex"
sed -i '440,446s/version_dependent_macros + cc_flag,/version_dependent_macros,/' "$apex/setup.py"
export APEX_CPP_EXT=1 APEX_CUDA_EXT=1 APEX_ALL_CONTRIB_EXT=0
export APEX_PARALLEL_BUILD=1 NVCC_APPEND_FLAGS=--threads=1
export CPATH="$CUDA_HOME/include:$CUDA_HOME/include/cccl:$CPATH"
UV_NO_CONFIG=1 uv build --wheel --no-build-isolation --python "$py" --out-dir "$work/apex-wheels" "$apex"
UV_NO_CONFIG=1 uv pip install --python "$py" --no-deps "$work"/apex-wheels/apex-*.whl
)
```

**HybridEP** 用于 MoE token 分发。以下命令假设系统提供 ibverbs 和 mlx5 开发包，Torch 已安装 NVSHMEM 3.4.5。保留 RDMA 目录供运行时编译使用。

```bash
(
set -e
ep="$STACK/src/DeepEP-hybrid-34152ae"
git init "$ep"
git -C "$ep" remote add origin https://github.com/deepseek-ai/DeepEP.git
git -C "$ep" fetch --depth 1 origin 34152ae28f80bcc3ee38d7a12cb2ad87cfd4ea72
git -C "$ep" checkout --detach FETCH_HEAD
git -C "$ep" submodule update --init --recursive --depth 1
git -C "$ep" apply --unidiff-zero "$BRIDGE_ROOT/install/patches/hybridep-34152ae-hopper-build.patch"
export RDMA_CORE_HOME="$work/rdma-core" HYBRID_EP_MULTINODE=1
mkdir -p "$RDMA_CORE_HOME"
ln -sfn /usr/include "$RDMA_CORE_HOME/include"
ln -sfn /usr/lib/x86_64-linux-gnu "$RDMA_CORE_HOME/lib"
export CPATH="$CUDA_HOME/include/cccl:$CUDA_HOME/include:$CPATH"
unset NVSHMEM_DIR
UV_NO_CONFIG=1 uv pip install --python "$py" ninja setuptools wheel pynvml
UV_NO_CONFIG=1 uv build --wheel --no-build-isolation --python "$py" --out-dir "$work/ep-wheels" "$ep"
UV_NO_CONFIG=1 uv pip install --python "$py" --no-deps "$work"/ep-wheels/deep_ep-*.whl
)
```

**Nsight Systems CLI 2026.6.1** 用于采集性能数据。使用 curl、ar 和 tar 将 NVIDIA 官方包解到仓库根目录。

```bash
base=https://developer.download.nvidia.com/devtools/repos/ubuntu2204/amd64
pkg=NsightSystems-linux-cli-public-2026.6.1.251-39333969.deb
mkdir -p "$work/nsys"
curl -fL "$base/$pkg" -o "$work/nsys/nsys.deb"
ar p "$work/nsys/nsys.deb" data.tar.gz | tar -xz -C "$work/nsys"
mv -T "$work/nsys/opt/nvidia/nsight-systems-cli/2026.6.1" "$BRIDGE_ROOT/NsightSystems-2026.6.1"
```

<a id="scripts"></a>

## 方式二　调用脚本安装

在仓库根目录设置 CUDA 路径和编译并行度。以下两种调用方式任选其一，无需先执行手动安装。

```bash
export CUDA_HOME=/usr/local/cuda-13.0
export JOBS=4
```

**一键安装** 使用 [hopper-setup.sh](../../install/hopper-setup.sh) 创建环境、编译基础组件并验收。需要可用的 Hopper GPU。可见至少两张 GPU 时，[Torch 构建脚本](../../install/install-torch-2.13.0-nccl-2.32.3-hopper.sh) 还会运行双卡通信测试。

```bash
bash install/hopper-setup.sh all
```

**分阶段安装** 适合分别安排编译时间。每步成功后再运行下一条。若中途失败，修复后可重跑该阶段，再继续后面的命令。`all` 会从头执行。

```bash
bash install/hopper-setup.sh init
bash install/hopper-setup.sh nccl
bash install/hopper-setup.sh torch
bash install/hopper-setup.sh te
bash install/hopper-setup.sh bridge
```

`te` 和 `bridge` 分别调用 [install-bridge-hopper.sh](../../install/install-bridge-hopper.sh) 的 `--te-only` 和 `--bridge-only`。单独验收时可运行 `bash install/hopper-setup.sh verify`，它会检查模块导入、NCCL 加载路径和 TE 的 BF16 前向与反向结果。

**可选扩展** 按需选择以下命令。`all` 不安装这些组件。HybridEP 需要 ibverbs 和 mlx5 开发包，Nsight Systems 需要 curl、ar 和 tar。

```bash
source install/hopper-env.sh
bash install/install-apex-hopper.sh
bash install/install-hybridep-hopper.sh
bash install/hopper-setup.sh nsys
```

## 日常使用

两种方式共用 `.venv/python3.12-torch2.13-nccl2.32.3-engine2.21-hybird-ep` 和 `.hopper-stack`。请保留后者，其中包含训练所需的 NCCL 共享库和本地 wheel。新终端中进入仓库根目录，按实际 CUDA 路径加载[环境脚本](../../install/hopper-env.sh)。

```bash
export CUDA_HOME=/usr/local/cuda-13.0
source install/hopper-env.sh
```

运行训练程序时使用 `uv run --no-sync python`，以保留手动编译的 Torch 和 TE。
