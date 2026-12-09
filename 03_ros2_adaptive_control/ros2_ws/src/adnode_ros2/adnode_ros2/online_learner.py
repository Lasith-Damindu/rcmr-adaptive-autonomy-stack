"""Background online dynamics learner.

Section 4.2 of the paper:

    "As new observations {(x_k, u_k, x_{k+1})} become available during execution,
     we update the parameters in the dynamics model on the fly to reduce
     prediction errors. ... we use experience replay buffers to record all
     the observations for online learning."

Because the paper does not specify exactly which weights are updated, we
default to fine-tuning **only the StateNet f_theta** (encoder & adaptive
module are kept fixed at their Phase-2 weights).  This matches the spirit of
"adapt the dynamics model on the fly" while keeping the latent representation
stable.  The set of trainable parameters can be overridden via `train_params`.
"""
from __future__ import annotations

import threading
import time
from typing import Iterable

import torch
import torch.nn.functional as F

from .buffers import ReplayBuffer
from .dynamics import ADNodeDynamics


class OnlineLearner:
    """Periodically samples from the replay buffer and takes optimizer steps."""

    def __init__(self,
                 dynamics: ADNodeDynamics,
                 replay: ReplayBuffer,
                 lr: float = 1e-4,
                 batch_size: int = 64,
                 update_period_s: float = 0.5,
                 min_buffer_for_update: int = 256,
                 train_params: Iterable[torch.nn.Parameter] | None = None,
                 device: str = 'cpu'):
        self.dyn = dynamics
        self.replay = replay
        self.lr = lr
        self.batch_size = batch_size
        self.update_period_s = update_period_s
        self.min_buffer_for_update = min_buffer_for_update
        self.device = device

        if train_params is None:
            # Default: fine-tune only the state net.
            train_params = list(self.dyn.modules.state_net.parameters())
        self.opt = torch.optim.Adam(list(train_params), lr=lr)

        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self.last_loss: float | None = None
        self.update_count: int = 0

    # Run
    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._loop, name='ADNode-OnlineLearner',
                                        daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def _loop(self) -> None:
        while not self._stop_evt.is_set():
            time.sleep(self.update_period_s)
            if len(self.replay) < self.min_buffer_for_update:
                continue
            self._update_step()

    # One update
    def _update_step(self) -> None:
        x, u, x_next = self.replay.sample(self.batch_size, device=self.device)
        # Use the cached z (broadcast across batch) -- consistent with what MPPI sees.
        z = self.dyn.latent.detach().expand(x.shape[0], -1)

        # Need gradients here, so temporarily enable.
        self.dyn.modules.state_net.train()
        with torch.enable_grad():
            x_pred = x.clone()
            h = self.dyn.dt / self.dyn.n_substeps
            for _ in range(self.dyn.n_substeps):
                dx = self.dyn.modules.state_net(x_pred, u, z)
                x_pred = x_pred + h * dx
            loss = F.mse_loss(x_pred, x_next)
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.dyn.modules.state_net.parameters(), 5.0)
            self.opt.step()
        self.dyn.modules.state_net.eval()

        self.last_loss = float(loss.detach().cpu())
        self.update_count += 1
