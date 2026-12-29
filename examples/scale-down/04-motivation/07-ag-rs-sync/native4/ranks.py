# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Launch one worker per local GPU with rendezvous outside timed graph replays."""

import os
import socket
import subprocess
import sys
from pathlib import Path
from typing import Callable


def _receive(peer: socket.socket, length: int) -> bytes:
    data = bytearray()
    while len(data) < length:
        chunk = peer.recv(length - len(data))
        if not chunk:
            raise RuntimeError("Worker exited during rendezvous")
        data.extend(chunk)
    return bytes(data)


def main(
    binary: Path,
    phase: str,
    *,
    local_ranks: range = range(4),
    broadcast: Callable[[bytes], bytes] | None = None,
    barrier: Callable[[], None] | None = None,
    log_fd: int | None = None,
) -> None:
    """Distribute communicator IDs and join all ranks on replay boundaries."""
    workers = []
    peers = []
    # The coordinator's PyTorch may use a different NCCL build.
    env = os.environ.copy()
    if "AGRS_LIBRARY_PATH" in env:
        env["LD_LIBRARY_PATH"] = env.pop("AGRS_LIBRARY_PATH")
    try:
        for rank in local_ranks:
            parent, child = socket.socketpair()
            parent.settimeout(240)
            peers.append(parent)
            with child:
                fd = child.fileno()
                workers.append(
                    subprocess.Popen([binary, str(rank), str(fd), phase], pass_fds=(fd,), stdout=log_fd, env=env)
                )
        ids = _receive(peers[0], 256) if local_ranks.start == 0 else bytes(256)
        if broadcast is not None:
            ids = broadcast(ids)
        for rank, peer in zip(local_ranks, peers, strict=True):
            if rank:
                peer.sendall(ids)
        while True:
            messages = {_receive(peer, 1) for peer in peers}
            if messages == {b"D"}:
                break
            if messages != {b"R"}:
                raise RuntimeError(f"Rank mismatch {messages}")
            if barrier is not None:
                barrier()
            for peer in peers:
                peer.sendall(b"R")
        for worker in workers:
            if worker.wait(timeout=30):
                raise RuntimeError(f"Worker {worker.pid} failed")
    finally:
        for peer in peers:
            peer.close()
        for worker in workers:
            if worker.poll() is None:
                worker.kill()
            worker.wait()


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve(), sys.argv[2])
