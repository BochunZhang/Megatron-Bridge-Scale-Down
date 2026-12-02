# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Select and verify the NCCL-EP library used by Transformer Engine."""

import ctypes
import os
from pathlib import Path


EP_VERSIONS = ("0.2.0", "0.3.0")
EP_V3_BUILD_ROOT = Path(__file__).resolve().parents[3] / "nccl/nccl-extensions-v0.2.0/build"


def _libraries_at(home: Path) -> set[Path]:
    return {
        library.resolve()
        for directory in ("lib", "lib64")
        for library in (home / directory).glob("libnccl_ep.so*")
        if library.is_file()
    }


def _default_v3_home() -> Path:
    # install-nccl-2.32.3-ep-0.3.0.sh leaves a separate prefix per build.
    candidates = []
    for home in EP_V3_BUILD_ROOT.glob("nccl-2.32.3.*"):
        library = home / "lib/libnccl_ep.so.0.3.0"
        linker_name = home / "lib/libnccl_ep.so"
        if (
            linker_name.resolve() == library.resolve()
            and library.is_file()
            and library.stat().st_size > 0
            and (home / "include/nccl_ep/device/ht_ep.cuh").is_file()
        ):
            candidates.append((library.stat().st_mtime_ns, home))
    if not candidates:
        raise RuntimeError(
            f"No NCCL-EP 0.3.0 build found under {EP_V3_BUILD_ROOT}. "
            "Run install/install-nccl-2.32.3-ep-0.3.0.sh or set --nccl-ep-home to its installed prefix."
        )
    return max(candidates)[1]


def configure_nccl_ep(version: str, explicit_home: Path | None) -> Path | None:
    """Configure the library and JIT headers before importing Transformer Engine."""
    home = explicit_home
    if home is None and version == "0.3.0":
        inherited_home = os.environ.get("NCCL_EP_HOME")
        home = Path(inherited_home) if inherited_home else _default_v3_home()

    os.environ.pop("NCCL_EP_JIT_SOURCE_DIR", None)
    if home is None:
        # TE 2.21 ships 0.2.0. Select it even in a shell previously used for a v3 run.
        os.environ.pop("NCCL_EP_HOME", None)
    else:
        home = home.resolve()
        if not _libraries_at(home) or not (home / "include/nccl_ep").is_dir():
            raise RuntimeError(f"Expected a NCCL-EP library and JIT headers in {home}")
        os.environ["NCCL_EP_HOME"] = str(home)
    return home


def _loaded_libraries() -> set[Path]:
    libraries = set()
    with Path("/proc/self/maps").open(encoding="utf-8") as maps:
        for line in maps:
            fields = line.split(maxsplit=5)
            if len(fields) == 6:
                path = Path(fields[5].strip())
                if path.name.startswith("libnccl_ep.so"):
                    libraries.add(path.resolve())
    return libraries


def require_loaded_nccl_ep(expected_version: str, *, home: Path | None) -> tuple[Path, str]:
    """Query the mapped EP library's native version and reject a mismatched build."""
    libraries = _loaded_libraries()
    if len(libraries) != 1:
        raise RuntimeError(f"Expected exactly one loaded libnccl_ep, found {sorted(libraries)}")
    (library,) = libraries
    if home is not None and library not in _libraries_at(home):
        raise RuntimeError(f"Expected NCCL-EP from {home}, but Transformer Engine loaded {library}")

    handle = ctypes.CDLL(str(library), mode=os.RTLD_NOW | os.RTLD_NOLOAD)
    get_version = handle.ncclEpGetVersion
    get_version.argtypes = [ctypes.POINTER(ctypes.c_int)]
    get_version.restype = ctypes.c_int
    number = ctypes.c_int()
    status = get_version(ctypes.byref(number))
    if status != 0:
        raise RuntimeError(f"ncclEpGetVersion failed for {library} with NCCL status {status}")
    major, remainder = divmod(number.value, 10000)
    minor, patch = divmod(remainder, 100)
    version = f"{major}.{minor}.{patch}"
    if version != expected_version:
        raise RuntimeError(f"Expected NCCL-EP {expected_version}, but {library} reports {version}")
    return library, version
