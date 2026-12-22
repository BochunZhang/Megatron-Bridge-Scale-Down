# Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Single-node rendezvous for the native workers. Keep CUDA out of the parent."""

import select
import socket
import subprocess
import sys
from pathlib import Path


def _receive(peer: socket.socket, size: int, workers: list[subprocess.Popen]) -> bytes:
    while not select.select([peer], [], [], 1)[0]:
        if any(worker.poll() is not None for worker in workers):
            raise RuntimeError("Rank exited before rendezvous")
    data = peer.recv(size, socket.MSG_WAITALL)
    if len(data) != size:
        raise RuntimeError("Incomplete message from rank")
    return data


def main(build: Path, devices: int, ctas: str, chunk: str) -> None:
    """Broadcast communicator IDs and release each barrier after every rank arrives."""
    workers = []
    peers = []
    try:
        for rank in range(devices):
            parent, child = socket.socketpair()
            peers.append(parent)
            with child:
                command = [
                    build / "benchmark",
                    str(rank),
                    str(devices),
                    ctas,
                    chunk,
                    str(child.fileno()),
                    build / "nccl-ce-worker",
                ]
                workers.append(subprocess.Popen(command, pass_fds=(child.fileno(),)))
        ids = _receive(peers[0], 256, workers)
        for peer in peers[1:]:
            peer.sendall(ids)
        # Setup, eager warmup, graph warmup, reset, profiler start, ten rounds, stop, validation.
        for _ in range(17):
            for peer in peers:
                if _receive(peer, 1, workers) != b"R":
                    raise RuntimeError("Bad barrier message")
            for peer in peers:
                peer.sendall(b"R")
        for worker in workers:
            if worker.wait():
                raise RuntimeError(f"Worker {worker.pid} failed")
    finally:
        for peer in peers:
            peer.close()
        for worker in workers:
            if worker.poll() is None:
                worker.kill()
            worker.wait()


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]), *sys.argv[3:])
