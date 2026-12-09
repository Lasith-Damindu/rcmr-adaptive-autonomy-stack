"""Sliding history window + experience-replay buffer for AD-NODE.

The paper (Sec. 4.2) uses two distinct buffers:

  - HistoryBuffer (sliding window of length M)
        Feeds the AdaptiveModule h to infer z_tilde_k each control step.

  - ReplayBuffer (unbounded / FIFO)
        Stores transitions (x_k, u_k, x_{k+1}) for online dynamics learning.
        "We use experience replay buffers to record all the observations for
         online learning ... allows the model to refine its predictions and
         adapt to distributional shifts."  (paper Sec. 4.2)
"""
from __future__ import annotations

from collections import deque
import threading
from typing import Optional

import numpy as np
import torch


class HistoryBuffer:
    """Fixed-length FIFO of (x, u) pairs used to compute z_tilde_k each step."""

    def __init__(self, history_len: int, state_dim: int, ctrl_dim: int):
        self.M = history_len
        self.state_dim = state_dim
        self.ctrl_dim = ctrl_dim
        self._buf: deque[np.ndarray] = deque(maxlen=history_len)
        self._lock = threading.Lock()

    def push(self, x: np.ndarray, u: np.ndarray) -> None:
        with self._lock:
            self._buf.append(np.concatenate([x.astype(np.float32),
                                             u.astype(np.float32)]))

    def is_full(self) -> bool:
        return len(self._buf) == self.M

    def as_tensor(self, device: str = 'cpu') -> Optional[torch.Tensor]:
        """Return (M, state_dim+ctrl_dim) tensor, or None if not yet full."""
        with self._lock:
            if len(self._buf) < self.M:
                # zero-pad on the left so the network always sees fixed M
                pad = self.M - len(self._buf)
                arr = np.zeros((self.M, self.state_dim + self.ctrl_dim),
                               dtype=np.float32)
                if len(self._buf) > 0:
                    arr[pad:] = np.stack(list(self._buf), axis=0)
            else:
                arr = np.stack(list(self._buf), axis=0)
        return torch.from_numpy(arr).to(device)

    def __len__(self) -> int:
        return len(self._buf)


class ReplayBuffer:
    """Experience replay buffer of (x, u, x_next) triples for online learning."""

    def __init__(self, capacity: int = 100_000,
                 state_dim: int = 6, ctrl_dim: int = 2):
        self.capacity = capacity
        self.state_dim = state_dim
        self.ctrl_dim = ctrl_dim
        self._x = np.zeros((capacity, state_dim), dtype=np.float32)
        self._u = np.zeros((capacity, ctrl_dim), dtype=np.float32)
        self._xn = np.zeros((capacity, state_dim), dtype=np.float32)
        self._idx = 0
        self._size = 0
        self._lock = threading.Lock()

    def push(self, x: np.ndarray, u: np.ndarray, x_next: np.ndarray) -> None:
        with self._lock:
            i = self._idx
            self._x[i] = x
            self._u[i] = u
            self._xn[i] = x_next
            self._idx = (self._idx + 1) % self.capacity
            self._size = min(self._size + 1, self.capacity)

    def __len__(self) -> int:
        return self._size

    def sample(self, batch_size: int, device: str = 'cpu'):
        with self._lock:
            if self._size == 0:
                raise RuntimeError("ReplayBuffer is empty")
            idx = np.random.randint(0, self._size, size=batch_size)
            x = self._x[idx]
            u = self._u[idx]
            xn = self._xn[idx]
        return (torch.from_numpy(x).to(device),
                torch.from_numpy(u).to(device),
                torch.from_numpy(xn).to(device))
