"""Neural-network modules for AD-NODE.

Three modules following Section 4 of the paper:

  - Encoder g(e_k) -> z_k         : maps privileged environmental factors to a latent vector.
  - AdaptiveModule h({(x_i,u_i)}) -> z_tilde_k : 1D CNN over the M-step state-action history.
  - StateNet f_theta(x, u, z) -> dx/dt : the Neural-ODE right-hand side.

The paper does not publish the exact layer widths in the (truncated) HTML we could fetch,
so the defaults below are sensible engineering choices clearly exposed as constructor args.
You can override every dimension when constructing the modules.

State / control conventions (paper Sec. 5.3, 2-D differential-drive robot):
  state x = [x, y, theta, x_dot, y_dot, omega]^T,  state_dim = 6
  control u = [u_forward, u_turn]^T,               ctrl_dim  = 2
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn as nn


# Default dimensions for the RCMR platform / 2-D differential-wheel robot.
STATE_DIM_DEFAULT = 6     # [x, y, theta, x_dot, y_dot, omega]
CTRL_DIM_DEFAULT = 2      # [u_forward, u_turn]
ENV_DIM_DEFAULT = 3       # privileged factors: e.g. (mu_sliding, mu_turning, mu_rolling)
LATENT_DIM_DEFAULT = 8    # latent z dimension (paper does not publish exact value)


# Helper MLP builder
def _build_mlp(in_dim: int, hidden: Sequence[int], out_dim: int,
               activation: nn.Module = nn.SiLU) -> nn.Sequential:
    """Build a feed-forward MLP: in_dim -> hidden[0] -> ... -> out_dim."""
    layers: list[nn.Module] = []
    prev = in_dim
    for h in hidden:
        layers.append(nn.Linear(prev, h))
        layers.append(activation())
        prev = h
    layers.append(nn.Linear(prev, out_dim))
    return nn.Sequential(*layers)


# Module 1: Environmental Encoder g(e) -> z
class EnvEncoder(nn.Module):
    """Phase-1 encoder.

    Maps privileged environmental information e_k (e.g. friction coefficients,
    contact-state, wind vector) to the latent variable z_k that conditions the
    dynamics network.
    """

    def __init__(self,
                 env_dim: int = ENV_DIM_DEFAULT,
                 latent_dim: int = LATENT_DIM_DEFAULT,
                 hidden: Sequence[int] = (64, 64)):
        super().__init__()
        self.env_dim = env_dim
        self.latent_dim = latent_dim
        self.net = _build_mlp(env_dim, hidden, latent_dim)

    def forward(self, e: torch.Tensor) -> torch.Tensor:
        """e: (..., env_dim) -> z: (..., latent_dim)."""
        return self.net(e)


# Module 2: Adaptive Module h(history) -> z_tilde
class AdaptiveModule(nn.Module):
    """Phase-2 adaptive module.

    Section 4.3 of the paper: a 1-D CNN that consumes the M-step history of
    (state, action) pairs and outputs the latent estimate z_tilde_k.

    Input layout
    ------------
    history shape : (B, M, state_dim + ctrl_dim)        with M = window length
    The CNN operates over the time axis (treated as the convolutional length),
    with each scalar feature of (x_i, u_i) treated as a separate channel
    ("treating them as separate channels further enhances feature extraction"
    -- paper Sec. 4.3).
    """

    def __init__(self,
                 state_dim: int = STATE_DIM_DEFAULT,
                 ctrl_dim: int = CTRL_DIM_DEFAULT,
                 history_len: int = 20,
                 latent_dim: int = LATENT_DIM_DEFAULT,
                 cnn_channels: Sequence[int] = (32, 32, 32),
                 kernel_size: int = 3):
        super().__init__()
        self.state_dim = state_dim
        self.ctrl_dim = ctrl_dim
        self.history_len = history_len
        self.latent_dim = latent_dim
        self.in_channels = state_dim + ctrl_dim

        layers: list[nn.Module] = []
        prev_c = self.in_channels
        for c in cnn_channels:
            layers.append(nn.Conv1d(prev_c, c, kernel_size=kernel_size, padding=kernel_size // 2))
            layers.append(nn.SiLU())
            prev_c = c
        self.cnn = nn.Sequential(*layers)

        # Global average over time -> MLP head -> z
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(prev_c, 64),
            nn.SiLU(),
            nn.Linear(64, latent_dim),
        )

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        """history: (B, M, state_dim + ctrl_dim) -> z_tilde: (B, latent_dim)."""
        if history.dim() == 2:                       # (M, F) -> (1, M, F)
            history = history.unsqueeze(0)
        # Reshape to (B, channels=F, length=M)
        x = history.transpose(1, 2)
        x = self.cnn(x)
        return self.head(x)


# Module 3: StateNet f_theta(x, u, z) -> dx/dt   (the Neural-ODE RHS)
class StateNet(nn.Module):
    """Right-hand side of the Neural ODE:  dx/dt = f_theta(x, u, z).

    Output is the time derivative of the state.  Following Equation 1 of the paper,
    we do NOT model x_{k+1} directly; we model the derivative and integrate.
    """

    def __init__(self,
                 state_dim: int = STATE_DIM_DEFAULT,
                 ctrl_dim: int = CTRL_DIM_DEFAULT,
                 latent_dim: int = LATENT_DIM_DEFAULT,
                 hidden: Sequence[int] = (128, 128, 128)):
        super().__init__()
        self.state_dim = state_dim
        self.ctrl_dim = ctrl_dim
        self.latent_dim = latent_dim
        in_dim = state_dim + ctrl_dim + latent_dim
        self.net = _build_mlp(in_dim, hidden, state_dim)

    def forward(self,
                x: torch.Tensor,
                u: torch.Tensor,
                z: torch.Tensor) -> torch.Tensor:
        """All tensors broadcast on the leading batch dim.

        x : (..., state_dim)
        u : (..., ctrl_dim)
        z : (..., latent_dim)        -- the latent for the *current* segment
        """
        h = torch.cat([x, u, z], dim=-1)
        return self.net(h)


# Convenience container so the runtime node has one object to load.
@dataclass
class ADNodeConfig:
    state_dim: int = STATE_DIM_DEFAULT
    ctrl_dim: int = CTRL_DIM_DEFAULT
    env_dim: int = ENV_DIM_DEFAULT
    latent_dim: int = LATENT_DIM_DEFAULT
    history_len: int = 20         # M in the paper
    encoder_hidden: tuple = (64, 64)
    state_hidden: tuple = (128, 128, 128)
    cnn_channels: tuple = (32, 32, 32)
    cnn_kernel: int = 3


class ADNodeModules(nn.Module):
    """Bundle of the three networks so a single state_dict can be saved/loaded."""

    def __init__(self, cfg: ADNodeConfig | None = None):
        super().__init__()
        cfg = cfg or ADNodeConfig()
        self.cfg = cfg
        self.encoder = EnvEncoder(cfg.env_dim, cfg.latent_dim, cfg.encoder_hidden)
        self.adaptive = AdaptiveModule(cfg.state_dim, cfg.ctrl_dim,
                                       cfg.history_len, cfg.latent_dim,
                                       cfg.cnn_channels, cfg.cnn_kernel)
        self.state_net = StateNet(cfg.state_dim, cfg.ctrl_dim, cfg.latent_dim,
                                  cfg.state_hidden)
