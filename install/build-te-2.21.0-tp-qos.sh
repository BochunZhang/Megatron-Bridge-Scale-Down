#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# Reuse a matching TE 2.21.0 Ninja build. Compile and relink in a private copy.
set -euo pipefail
[[ $# == 3 ]] || { echo "Usage: $0 TE_SOURCE NINJA_BUILD NEW_OUTPUT" >&2; exit 2; }
src=$(realpath "$1")
cache=$(realpath "$2")
mkdir "$3"
out=$(realpath "$3")
patch=$(realpath "$(dirname "$0")/patches/transformer-engine-2.21.0-tp-qos.patch")
unit=transformer_engine/common/comm_gemm_overlap/userbuffers
[[ $(git -C "$src" rev-parse HEAD) == 7457e47d26d9d02dfb783007335dfbe75e1b90a8 ]]
cd "$out"
mkdir -p "$unit"
cp "$src/$unit"/userbuffers.{cu,h} "$unit/"
echo "9e23eb78ac784c392fec7f4841af02b7d7621b780bd2b7c3d4569a425f252e80  $unit/userbuffers.cu" | sha256sum -c -
git apply --check "$patch"
git apply "$patch"
ninja -C "$cache" -t commands libtransformer_engine.so > original-commands.txt
# Only use the original build's object files as inputs. Never run ninja in build mode.
uv run --no-sync python - "$src" "$cache" "$unit" <<'PY'
import shlex
import subprocess
import sys
from pathlib import Path

src, cache, unit = map(Path, sys.argv[1:])
commands = [shlex.split(line) for line in Path("original-commands.txt").read_text().splitlines()]
source = str(src / unit / "userbuffers.cu")
compile_cmd, = [line for line in commands if source in line and "-c" in line]
link_cmd, = [line for line in commands if "-shared" in line and "libtransformer_engine.so" in line]
obj = compile_cmd[compile_cmd.index("-o") + 1]
if not obj.endswith("userbuffers.cu.o") or link_cmd.count(obj) != 1:
    raise RuntimeError("Unexpected Userbuffers target")
compile_cmd[compile_cmd.index(source)] = str(Path.cwd() / unit / "userbuffers.cu")
Path(obj).parent.mkdir(parents=True)
if link_cmd[:2] == [":", "&&"] and link_cmd[-2:] == ["&&", ":"]:
    link_cmd = link_cmd[2:-2]
if any(word in ("&&", ";", "|") for word in compile_cmd + link_cmd):
    raise RuntimeError("Unsupported composite command")
link_cmd = [str(cache / arg) if arg.endswith(".o") and arg != obj else arg for arg in link_cmd]
if link_cmd[link_cmd.index("-o") + 1] != "libtransformer_engine.so":
    raise RuntimeError("Unexpected TE link target")
Path("build-commands.txt").write_text(shlex.join(compile_cmd) + "\n" + shlex.join(link_cmd) + "\n")
subprocess.run(compile_cmd, check=True)
subprocess.run(link_cmd, check=True)
PY
nm -D --defined-only libtransformer_engine.so > exports.txt
grep -w nvte_set_tp_qos_v1 exports.txt
# Keep the Python package and extension paired with the rebuilt core library.
pkg=$(uv run --no-sync python -c 'import sysconfig,sys;sys.stdout.write(sysconfig.get_path("purelib"))')/transformer_engine
test -s "$pkg/__init__.py"
mkdir -p overlay/transformer_engine
for file in "$pkg"/*; do
    [[ "${file##*/}" == libtransformer_engine.so ]] || ln -s "$file" overlay/transformer_engine/
done
ln -s ../../libtransformer_engine.so overlay/transformer_engine/
sha256sum libtransformer_engine.so > te.sha256
