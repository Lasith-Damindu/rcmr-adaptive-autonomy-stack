"""MPPI controller that uses AD-NODE dynamics for rollouts.

Implements the MPPI variant given in the paper (Sec. 4.2):

    sample      :  {u_{k:k+H-1}^{(i)}}_{i=1}^{N}
    propagate   :  trajectories using x_{k+1} = ODESolve(x_k, u_k, f, t_k, t_{k+1})
                                             ~~ Forward Euler with f = AD-NODE state net
    cost        :  J^{(i)} = sum_{i=k}^{k+H-1} l(x_i, u_i)  +  l_f(x_{k+H})
    weighting   :  w^{(i)} = exp(-J^{(i)} / lambda) / sum_j exp(-J^{(j)} / lambda)
    optimal     :  u_k^* = sum_i w^{(i)} u_k^{(i)}

We use a Gaussian-perturbation MPPI around a nominal sequence that is shifted
forward by one step at each control invocation (warm-start).

For path-tracking (the RCMR platform use-case mirroring rcmr_path_recorder/raceline.csv),
the cost is the standard look-ahead waypoint cost:

    l = w_xy * ||(x,y) - p_ref||^2  +  w_yaw * angdiff(theta, yaw_ref)^2
        + w_v * (v - v_ref)^2  +  w_u * ||u||^2
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch

from .dynamics import ADNodeDynamics


@dataclass
class MPPIConfig:
    horizon: int = 15                     # H
    num_samples: int = 256                # N
    lam: float = 1.0                      # MPPI temperature lambda
    sigma_v: float = 0.25                 # std-dev of forward-velocity perturbation
    sigma_w: float = 0.50                 # std-dev of turn-rate perturbation
    v_max: float = 1.0
    v_min: float = 0.0
    w_max: float = 1.5
    w_min: float = -1.5
    # Cost weights (path-tracking; tunable from ROS params)
    w_xy: float = 5.0
    w_yaw: float = 0.5
    w_v: float = 0.05
    w_u: float = 0.01
    w_terminal: float = 10.0
    v_ref: float = 0.4                    # cruising forward velocity
    # Online exploration: probability of replacing u_k^* with a random action.
    # The paper notes "enable a robot to select between a random action and u_k^*"
    eps_explore: float = 0.0


class MPPIController:
    """Sampling-based MPPI controller using AD-NODE for rollouts."""

    def __init__(self,
                 dynamics: ADNodeDynamics,
                 cfg: MPPIConfig | None = None,
                 device: str = 'cpu'):
        self.dyn = dynamics
        self.cfg = cfg or MPPIConfig()
        self.device = device
        # Nominal control sequence (gets warm-started each step).
        self.u_nom = torch.zeros(self.cfg.horizon, self.dyn.modules.cfg.ctrl_dim,
                                 device=device)
        # Mid-points of the control box (for clamping).
        self._u_low = torch.tensor([self.cfg.v_min, self.cfg.w_min], device=device)
        self._u_high = torch.tensor([self.cfg.v_max, self.cfg.w_max], device=device)
        self._sigma = torch.tensor([self.cfg.sigma_v, self.cfg.sigma_w], device=device)

    # Step
    @torch.no_grad()
    def __call__(self,
                 x_now: np.ndarray,
                 ref_path: np.ndarray) -> np.ndarray:
        """Compute one optimal control given current state and reference horizon.

        x_now   : (state_dim,) numpy array
        ref_path: (H, 3) numpy array of [x_ref, y_ref, yaw_ref] (already aligned
                  with the prediction horizon; caller picks the look-ahead window).

        returns u_star : (ctrl_dim,) numpy array
        """
        cfg = self.cfg
        H = cfg.horizon
        N = cfg.num_samples
        x0 = torch.as_tensor(x_now, dtype=torch.float32, device=self.device)
        ref = torch.as_tensor(ref_path, dtype=torch.float32, device=self.device)

        # 1. Sample N control sequences as nominal + Gaussian noise.
        noise = torch.randn(N, H, self.dyn.modules.cfg.ctrl_dim,
                            device=self.device) * self._sigma
        u_seq = self.u_nom.unsqueeze(0) + noise
        u_seq = torch.maximum(self._u_low, torch.minimum(u_seq, self._u_high))

        # 2. Roll out under AD-NODE dynamics.
        traj = self.dyn.rollout(x0, u_seq)        # (N, H+1, state_dim)

        # 3. Compute trajectory costs.
        costs = self._trajectory_cost(traj, u_seq, ref)

        # 4. MPPI weighting.
        beta = torch.min(costs)
        w = torch.exp(-(costs - beta) / cfg.lam)
        w = w / (w.sum() + 1e-9)                  # (N,)

        # 5. Weighted average -> updated nominal sequence.
        u_opt = (w.view(N, 1, 1) * u_seq).sum(dim=0)   # (H, ctrl_dim)

        # 6. Optional epsilon-greedy exploration (paper Sec. 4.2).
        u0 = u_opt[0]
        if cfg.eps_explore > 0.0 and float(np.random.rand()) < cfg.eps_explore:
            u0 = torch.tensor([
                float(np.random.uniform(cfg.v_min, cfg.v_max)),
                float(np.random.uniform(cfg.w_min, cfg.w_max)),
            ], device=self.device)

        # 7. Warm-start: shift the nominal forward by one and pad with zeros.
        self.u_nom = torch.cat([u_opt[1:], torch.zeros(1, u_opt.shape[1],
                                                       device=self.device)], dim=0)

        return u0.cpu().numpy().astype(np.float32)

    # Cost
    def _trajectory_cost(self,
                         traj: torch.Tensor,
                         u_seq: torch.Tensor,
                         ref: torch.Tensor) -> torch.Tensor:
        """Sum-of-stage + terminal cost; returns (N,)."""
        cfg = self.cfg
        H = cfg.horizon
        # traj is (N, H+1, state_dim).  Stage cost over t = 1..H.
        xy = traj[:, 1:, 0:2]           # (N, H, 2)
        yaw = traj[:, 1:, 2]            # (N, H)
        v = traj[:, 1:, 3:5]            # (N, H, 2) world-frame velocity
        speed = torch.linalg.norm(v, dim=-1)   # (N, H)

        # Reference can be shorter than H if near end of path; broadcast & clip.
        ref_h = min(H, ref.shape[0])
        ref_xy = ref[:ref_h, 0:2].unsqueeze(0)         # (1, ref_h, 2)
        ref_yaw = ref[:ref_h, 2].unsqueeze(0)          # (1, ref_h)

        # Stage costs (only over first ref_h steps; remaining steps reuse last ref).
        if ref_h < H:
            ref_xy = torch.cat([ref_xy,
                                ref[-1:, 0:2].unsqueeze(0).expand(1, H - ref_h, 2)],
                               dim=1)
            ref_yaw = torch.cat([ref_yaw,
                                 ref[-1:, 2].unsqueeze(0).expand(1, H - ref_h)],
                                dim=1)

        d_xy2 = ((xy - ref_xy) ** 2).sum(dim=-1)        # (N, H)
        d_yaw = torch.atan2(torch.sin(yaw - ref_yaw),
                            torch.cos(yaw - ref_yaw))   # wrap-safe (N, H)
        d_v = (speed - cfg.v_ref) ** 2                  # (N, H)
        u_cost = (u_seq ** 2).sum(dim=-1)               # (N, H)

        stage = (cfg.w_xy * d_xy2
                 + cfg.w_yaw * d_yaw ** 2
                 + cfg.w_v * d_v
                 + cfg.w_u * u_cost)                    # (N, H)
        cost = stage.sum(dim=1)                          # (N,)

        # Terminal cost: distance to last reference point.
        d_term = ((traj[:, -1, 0:2] - ref_xy[0, -1]) ** 2).sum(dim=-1)
        cost = cost + cfg.w_terminal * d_term
        return cost
