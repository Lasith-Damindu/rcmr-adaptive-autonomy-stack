"""Phase 2 trainer: adaptive module h with the state net frozen.

Paper Sec. 4.1 / Eq. 3:

    z_k        = g(e_k)
    z_tilde_k  = h({(x_i, u_i)}_{i=k-M}^{k-1})
    L          = L2(z_k, z_tilde_k)

We freeze g and f_theta (loaded from a Phase-1 checkpoint) and regress the
M-step state-action history onto the encoder's latent.

Usage
-----
    ros2 run adnode_ros2 train_phase2 -- \\
        --data data.npz --phase1 checkpoints/phase1.pt \\
        --out checkpoints/phase2.pt --epochs 100 --lr 3e-4
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .models import ADNodeConfig, ADNodeModules


class HistoryDataset(Dataset):
    """For each timestep k, return (M-step history of (x,u), e_k)."""

    def __init__(self, npz_path: str, history_len: int):
        d = np.load(npz_path)
        self.states = d['states'].astype(np.float32)
        self.actions = d['actions'].astype(np.float32)
        self.env = d['env'].astype(np.float32)
        self.episode = d['episode'].astype(np.int64)
        self.M = history_len
        self.indices: list[int] = []
        for k in range(history_len, len(self.states)):
            if self.episode[k] == self.episode[k - history_len]:
                self.indices.append(k)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        k = self.indices[i]
        hist_x = self.states[k - self.M:k]
        hist_u = self.actions[k - self.M:k]
        hist = np.concatenate([hist_x, hist_u], axis=-1)   # (M, state+ctrl)
        return hist, self.env[k]


def main(args=None):
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--phase1', required=True, help='Phase-1 checkpoint to seed g + f.')
    p.add_argument('--out', required=True)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--batch', type=int, default=256)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--device', default='cpu')
    args = p.parse_args(args=args)

    cfg = ADNodeConfig()
    modules = ADNodeModules(cfg).to(args.device)
    state = torch.load(args.phase1, map_location=args.device)
    modules.load_state_dict(state, strict=False)

    # Freeze encoder + state net per paper Sec. 4.1.
    for q in modules.encoder.parameters():
        q.requires_grad = False
    for q in modules.state_net.parameters():
        q.requires_grad = False

    opt = torch.optim.Adam(modules.adaptive.parameters(), lr=args.lr)

    ds = HistoryDataset(args.data, history_len=cfg.history_len)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True)

    for epoch in range(args.epochs):
        running = 0.0
        count = 0
        for hist, e in dl:
            hist = hist.to(args.device)              # (B, M, state+ctrl)
            e = e.to(args.device)                    # (B, env_dim)
            with torch.no_grad():
                z_target = modules.encoder(e)
            z_pred = modules.adaptive(hist)
            loss = F.mse_loss(z_pred, z_target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(modules.adaptive.parameters(), 5.0)
            opt.step()
            running += float(loss.detach()) * hist.shape[0]
            count += hist.shape[0]
        print(f"epoch {epoch}: L2(z, z_tilde) = {running / max(1, count):.6f}")

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    torch.save(modules.state_dict(), args.out)
    print(f"Saved Phase-2 weights to {args.out}")


if __name__ == '__main__':
    main()
