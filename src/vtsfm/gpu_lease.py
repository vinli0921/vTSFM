"""Experimental: share one GPU between co-located vTSFM servers by deadline.

Several vTSFM servers (one per model) on one GPU otherwise launch their
forward passes whenever their own scheduler is ready, and the GPU time-slices
between their CUDA contexts. With a lease, each worker asks a small
coordinator before it runs a scheduled step and releases the lease after the
step's results are on the device. The coordinator grants waiting steps in
earliest-deadline order, where a step's deadline is the time it asked plus
its model's latency target (VTSFM_GPU_LEASE_TARGET_MS). A model whose forecasts
are fast and whose target is tight therefore does not wait behind a long call
of another model that has slack.

Start one coordinator per GPU and point every server at it:

    python -m vtsfm.gpu_lease /tmp/vtsfm-gpu0.sock &
    VTSFM_GPU_LEASE=/tmp/vtsfm-gpu0.sock VTSFM_GPU_LEASE_TARGET_MS=70 vtsfm serve ...

The lease orders whole steps; it does not split or preempt a running call.
Forecast values are unchanged because each step still runs alone on its model.
Deadlines use time.monotonic(), which all processes on one Linux host share.
"""

import argparse
import heapq
import itertools
import os
import socket
import threading
import time


LEASE_ENV = 'VTSFM_GPU_LEASE'
TARGET_ENV = 'VTSFM_GPU_LEASE_TARGET_MS'


class LeaseCoordinator:
    """Grant up to `holders` leases at a time, earliest deadline first.

    Each client connection may hold or wait for one lease. A connection that
    closes gives back its lease, or leaves the queue, so a crashed worker
    cannot hold the GPU.
    """

    def __init__(self, path, holders=1):
        if holders < 1:
            raise ValueError('holders must be at least 1')
        self.path = path
        self.holders = holders
        self._lock = threading.Lock()
        self._waiting = []  # heap of (deadline, sequence, connection)
        self._holding = set()
        self._sequence = itertools.count()
        self.grants = []  # (deadline, client name) in grant order, for tests and traces
        self._server = None
        self._closed = threading.Event()

    def start(self):
        if os.path.exists(self.path):
            os.unlink(self.path)
        self._server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._server.bind(self.path)
        self._server.listen()
        threading.Thread(target=self._accept, daemon=True).start()
        return self

    def close(self):
        self._closed.set()
        if self._server is not None:
            self._server.close()
        if os.path.exists(self.path):
            os.unlink(self.path)

    def _accept(self):
        while not self._closed.is_set():
            try:
                connection, _ = self._server.accept()
            except OSError:
                return
            threading.Thread(target=self._serve, args=(connection,), daemon=True).start()

    def _serve(self, connection):
        name = None
        try:
            for line in connection.makefile('r'):
                command, _, argument = line.strip().partition(' ')
                if command == 'HELLO':
                    name = argument
                elif command == 'ACQ':
                    with self._lock:
                        heapq.heappush(self._waiting, (float(argument), next(self._sequence), connection, name))
                        self._grant()
                elif command == 'REL':
                    with self._lock:
                        self._holding.discard(connection)
                        self._grant()
                else:
                    raise ValueError(f'Unknown lease command {command!r}')
        except (OSError, ValueError):
            pass
        finally:
            with self._lock:
                self._holding.discard(connection)
                self._waiting = [entry for entry in self._waiting if entry[2] is not connection]
                heapq.heapify(self._waiting)
                self._grant()
            connection.close()

    def _grant(self):
        while self._waiting and len(self._holding) < self.holders:
            deadline, _, connection, name = heapq.heappop(self._waiting)
            try:
                connection.sendall(b'GO\n')
            except OSError:
                continue
            self._holding.add(connection)
            self.grants.append((deadline, name))


class LeaseClient:
    """One worker's connection to the coordinator."""

    def __init__(self, path, target_ms, name=None):
        if not target_ms > 0:
            raise ValueError(f'{TARGET_ENV} must be a positive number of milliseconds')
        self.target = target_ms / 1000
        self._socket = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._socket.connect(path)
        self._reader = self._socket.makefile('r')
        if name:
            self._socket.sendall(f'HELLO {name}\n'.encode())

    def acquire(self, deadline=None):
        deadline = time.monotonic() + self.target if deadline is None else deadline
        self._socket.sendall(f'ACQ {deadline!r}\n'.encode())
        if self._reader.readline().strip() != 'GO':
            raise RuntimeError('GPU lease coordinator closed the connection')

    def release(self):
        self._socket.sendall(b'REL\n')

    def close(self):
        # The reader keeps the descriptor open, so shut the socket down first.
        try:
            self._socket.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self._reader.close()
        self._socket.close()


def client_from_environment(environment=os.environ, name=None):
    """Return a LeaseClient when VTSFM_GPU_LEASE is set, else None."""
    path = environment.get(LEASE_ENV)
    if not path:
        return None
    try:
        target = float(environment.get(TARGET_ENV, ''))
    except ValueError:
        raise ValueError(f'{LEASE_ENV} requires {TARGET_ENV} in milliseconds') from None
    return LeaseClient(path, target, name=name)


def main(argv=None):
    parser = argparse.ArgumentParser(description='Run the experimental GPU lease coordinator for one GPU.')
    parser.add_argument('path', help='Unix socket path the co-located servers share')
    parser.add_argument('--holders', type=int, default=1, help='Steps that may run on the GPU at once')
    args = parser.parse_args(argv)
    coordinator = LeaseCoordinator(args.path, args.holders).start()
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        pass
    finally:
        coordinator.close()


if __name__ == '__main__':
    main()
