"""Phase 1 trainer: encoder g + state net f_theta with privileged information.

Paper Sec. 4.1: in Phase 1 we learn state evolution end-to-end with privileged
e_k feeding the encoder.  NODE is integrated with **Forward Euler**, and we
apply curriculum learning over a growing prediction horizon (1 -> H).

Expected dataset format (NumPy .npz file)
-----------------------------------------
    states   : (T, state_dim)        # contiguous trajectory or chunked
    actions  : (T, ctrl_dim)
    env      : (T, env_dim)          # privileged info per timestep
    episode  : (T,) int              # episode id, used for chunking

A trajectory is split into rollouts of length `chunk_len` for MSE supervision.

Usage
-----
    ros2 run adnode_ros2 train_phase1 -- \\
        --data data.npz --out checkpoints/phase1.pt \\
        --epochs 200 --lr 3e-4
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .models import ADNodeConfig, ADNodeModules


class ChunkDataset(Dataset):
    """Slices the (T,...) arrays into fixed-length chunks within episodes."""

    def __init__(self, npz_path: str, chunk_len: int):
        d = np.load(npz_path)
        self.states = d['states'].astype(np.float32)
        self.actions = d['actions'].astype(np.float32)
        self.env = d['env'].astype(np.float32)
        self.episode = d['episode'].astype(np.int64)
        self.chunk_len = chunk_len
        self.indices: list[int] = []
        for i in range(len(self.states) - chunk_len):
            if self.episode[i] == self.episode[i + chunk_len]:
                self.indices.append(i)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        s = self.indices[i]
        sl = slice(s, s + self.chunk_len + 1)
        return (self.states[sl], self.actions[s:s + self.chunk_len],
                self.env[s])


def euler_rollout(modules: ADNodeModules,
                  x0: torch.Tensor,
                  u_seq: torch.Tensor,
                  e: torch.Tensor,
                  dt: float,
                  n_substeps: int) -> torch.Tensor:
    """Roll x0 forward through u_seq using f_theta with z=g(e)."""
    z = modules.encoder(e)                          # (B, latent)
    h = dt / n_substeps
    x = x0.clone()
    out = [x]
    for t in range(u_seq.shape[1]):
        u = u_seq[:, t]
        for _ in range(n_substeps):
            dx = modules.state_net(x, u, z)
            x = x + h * dx
        out.append(x)
    return torch.stack(out, dim=1)                  # (B, T+1, state_dim)


def main(args=None):
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--epochs', type=int, default=200)
    p.add_argument('--batch', type=int, default=128)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--dt', type=float, default=0.1)
    p.add_argument('--substeps', type=int, default=4)
    p.add_argument('--chunk_max', type=int, default=10,
                   help='Max curriculum horizon (paper says 1 -> H growing).')
    p.add_argument('--device', default='cpu')
    args = p.parse_args(args=args)

    cfg = ADNodeConfig()
    modules = ADNodeModules(cfg).to(args.device)
    opt = torch.optim.Adam(modules.parameters(), lr=args.lr)

    # Curriculum: start at horizon 1, grow each "phase" of training.
    schedule = np.linspace(1, args.chunk_max, num=5).astype(int).tolist()
    epochs_per_phase = max(1, args.epochs // len(schedule))

    for phase, H in enumerate(schedule):
        ds = ChunkDataset(args.data, chunk_len=H)
        dl = DataLoader(ds, batch_size=args.batch, shuffle=True)
        for epoch in range(epochs_per_phase):
            running = 0.0
            count = 0
            for traj, u_seq, e in dl:
                traj = traj.to(args.device)            # (B, H+1, state_dim)
                u_seq = u_seq.to(args.device)
                e = e.to(args.device)
                pred = euler_rollout(modules, traj[:, 0], u_seq, e,
                                     args.dt, args.substeps)
                loss = F.mse_loss(pred[:, 1:], traj[:, 1:])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(modules.parameters(), 5.0)
                opt.step()
                running += float(loss.detach()) * traj.shape[0]
                count += traj.shape[0]
            print(f"[phase {phase} H={H}] epoch {epoch}: "
                  f"loss = {running / max(1, count):.6f}")

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    torch.save(modules.state_dict(), args.out)
    print(f"Saved Phase-1 weights to {args.out}")


if __name__ == '__main__':
    main()
