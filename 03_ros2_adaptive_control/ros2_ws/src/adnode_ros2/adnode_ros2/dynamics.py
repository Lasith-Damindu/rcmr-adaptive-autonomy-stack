"""AD-NODE composite dynamics with Forward-Euler integration.

Implements Equation 1 of the paper:

    dx/dt   = f_theta(x(t), u(t), z)
    x_{k+1} = x_k + integral_{t=k}^{t=k+1} f_theta(...) dt

Section 5.1 of the paper specifies the **Forward Euler** integrator for AD-NODE.
We expose a single `step()` method that performs one MPC time-step using `n_substeps`
sub-Euler steps of size `dt / n_substeps` so that the integrator stays stable when
the controller dt is large (e.g. 0.1 s).

The class is fully batched: shapes (B, ...) propagate through MPPI rollouts.
"""
from __future__ import annotations

from typing import Optional

import torch

from .models import ADNodeModules, ADNodeConfig


class ADNodeDynamics:
    """Wraps the three networks + Forward-Euler integration for use by MPPI."""

    def __init__(self,
                 modules: ADNodeModules,
                 dt: float = 0.1,
                 n_substeps: int = 4,
                 device: str = 'cpu'):
        self.modules = modules.to(device)
        self.modules.eval()
        self.dt = float(dt)
        self.n_substeps = int(n_substeps)
        self.device = device
        self._cached_z: Optional[torch.Tensor] = None  # latest z_tilde from history

    # Z update
    @torch.no_grad()
    def update_latent_from_history(self, history: torch.Tensor) -> torch.Tensor:
        """Run the adaptive module h on the M-step history -> z_tilde, cache it.

        history : (M, state_dim + ctrl_dim) torch tensor on `device`
        returns : (latent_dim,) cached z
        """
        z = self.modules.adaptive(history.to(self.device))
        self._cached_z = z.squeeze(0)
        return self._cached_z

    @torch.no_grad()
    def set_latent(self, z: torch.Tensor) -> None:
        self._cached_z = z.to(self.device)

    @property
    def latent(self) -> torch.Tensor:
        if self._cached_z is None:
            return torch.zeros(self.modules.cfg.latent_dim, device=self.device)
        return self._cached_z

    # Step
    @torch.no_grad()
    def step(self, x: torch.Tensor, u: torch.Tensor,
             z: Optional[torch.Tensor] = None) -> torch.Tensor:
        """One control-period rollout via Forward Euler with n_substeps sub-steps.

        x : (B, state_dim)  current state batch
        u : (B, ctrl_dim)   control held constant over the period (zero-order hold)
        z : (B, latent_dim) optional per-sample latent; defaults to cached z broadcast.

        returns x_next : (B, state_dim)
        """
        if z is None:
            z = self.latent.expand(x.shape[0], -1)
        h = self.dt / self.n_substeps
        for _ in range(self.n_substeps):
            dx = self.modules.state_net(x, u, z)
            x = x + h * dx
            # keep heading wrapped in [-pi, pi] for numerical stability
            x = self._wrap_heading(x)
        return x

    # Rollout
    @torch.no_grad()
    def rollout(self,
                x0: torch.Tensor,
                u_seq: torch.Tensor,
                z: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Roll a batch of N control sequences forward over horizon H.

        x0    : (state_dim,)
        u_seq : (N, H, ctrl_dim)
        returns trajectories : (N, H + 1, state_dim)
        """
        n, horizon, _ = u_seq.shape
        x = x0.to(self.device).expand(n, -1).clone()
        traj = torch.empty(n, horizon + 1, x0.shape[-1], device=self.device)
        traj[:, 0] = x
        for t in range(horizon):
            x = self.step(x, u_seq[:, t], z)
            traj[:, t + 1] = x
        return traj

    # Utils
    @staticmethod
    def _wrap_heading(x: torch.Tensor) -> torch.Tensor:
        """Wrap state[:, 2] (theta) to [-pi, pi]."""
        theta = x[..., 2]
        wrapped = torch.atan2(torch.sin(theta), torch.cos(theta))
        x = x.clone()
        x[..., 2] = wrapped
        return x


def make_default_dynamics(dt: float = 0.1,
                          device: str = 'cpu',
                          cfg: Optional[ADNodeConfig] = None) -> ADNodeDynamics:
    """Convenience factory: build with default dimensions, randomly initialised weights.

    Useful for first-launch sanity tests before any pretraining.  Replace the
    state_dict by loading checkpoints from the offline trainers.
    """
    modules = ADNodeModules(cfg)
    return ADNodeDynamics(modules, dt=dt, device=device)
