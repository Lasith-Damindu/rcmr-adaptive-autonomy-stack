"""Smoke tests for AD-NODE building blocks.

These tests do *not* require ROS; they validate tensor shapes and the
forward pass of every module so a fresh checkout boots cleanly.
Run with:  pytest -q test/
"""
import numpy as np
import torch

from adnode_ros2.models import (
    ADNodeConfig, ADNodeModules,
    EnvEncoder, AdaptiveModule, StateNet,
)
from adnode_ros2.dynamics import ADNodeDynamics
from adnode_ros2.mppi import MPPIConfig, MPPIController
from adnode_ros2.buffers import HistoryBuffer, ReplayBuffer


def test_encoder_shapes():
    g = EnvEncoder(env_dim=3, latent_dim=8)
    e = torch.randn(4, 3)
    assert g(e).shape == (4, 8)


def test_adaptive_shapes():
    h = AdaptiveModule(state_dim=6, ctrl_dim=2, history_len=20, latent_dim=8)
    hist = torch.randn(2, 20, 8)
    assert h(hist).shape == (2, 8)


def test_state_net_shapes():
    f = StateNet(state_dim=6, ctrl_dim=2, latent_dim=8)
    x = torch.randn(5, 6)
    u = torch.randn(5, 2)
    z = torch.randn(5, 8)
    assert f(x, u, z).shape == (5, 6)


def test_dynamics_step_and_rollout():
    cfg = ADNodeConfig()
    dyn = ADNodeDynamics(ADNodeModules(cfg), dt=0.1, n_substeps=2)
    x0 = torch.zeros(cfg.state_dim)
    u_seq = torch.zeros(8, 5, cfg.ctrl_dim)
    traj = dyn.rollout(x0, u_seq)
    assert traj.shape == (8, 6, cfg.state_dim)


def test_history_buffer_padding():
    buf = HistoryBuffer(history_len=4, state_dim=6, ctrl_dim=2)
    buf.push(np.zeros(6, dtype=np.float32), np.zeros(2, dtype=np.float32))
    t = buf.as_tensor()
    assert t.shape == (4, 8)
    assert torch.all(t[:3] == 0)


def test_replay_buffer_sample():
    rb = ReplayBuffer(capacity=10, state_dim=6, ctrl_dim=2)
    for _ in range(5):
        rb.push(np.ones(6, dtype=np.float32),
                np.ones(2, dtype=np.float32),
                np.zeros(6, dtype=np.float32))
    x, u, xn = rb.sample(3)
    assert x.shape == (3, 6) and u.shape == (3, 2) and xn.shape == (3, 6)


def test_mppi_outputs_action():
    cfg = ADNodeConfig()
    dyn = ADNodeDynamics(ADNodeModules(cfg), dt=0.1, n_substeps=2)
    mppi = MPPIController(dyn, MPPIConfig(horizon=5, num_samples=32))
    x_now = np.zeros(cfg.state_dim, dtype=np.float32)
    ref = np.array([[1.0, 0.0, 0.0]] * 5, dtype=np.float32)
    u = mppi(x_now, ref)
    assert u.shape == (cfg.ctrl_dim,)
    assert -1.5 - 1e-3 <= u[1] <= 1.5 + 1e-3
    assert 0.0 - 1e-3 <= u[0] <= 1.0 + 1e-3
