# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Launch four native NCCL ranks with a local barrier outside each event interval."""

import socket
import subprocess
import sys
from pathlib import Path


def _receive(peer: socket.socket, length: int) -> bytes:
    data = bytearray()
    while len(data) < length:
        chunk = peer.recv(length - len(data))
        if not chunk:
            raise RuntimeError("Worker exited during rendezvous")
        data.extend(chunk)
    return bytes(data)


def main(binary: Path, phase: str) -> None:
    """Distribute communicator IDs and join all ranks on replay boundaries."""
    workers = []
    peers = []
    try:
        for rank in range(4):
            parent, child = socket.socketpair()
            parent.settimeout(240)
            peers.append(parent)
            with child:
                fd = child.fileno()
                workers.append(subprocess.Popen([binary, str(rank), str(fd), phase], pass_fds=(fd,)))
        ids = _receive(peers[0], 256)
        for peer in peers[1:]:
            peer.sendall(ids)
        while True:
            messages = {_receive(peer, 1) for peer in peers}
            if messages == {b"D"}:
                break
            if messages != {b"R"}:
                raise RuntimeError(f"Rank mismatch {messages}")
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
