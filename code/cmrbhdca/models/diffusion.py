"""Conditional diffusion super-resolution baseline (SR3-style; Saharia et al. 2023).

The denoiser is a compact U-Net that receives the noisy HR image concatenated with
the bicubically up-sampled ten-channel LR stack (so it gets exactly the same input
information as the GAN models).  Training uses the epsilon-prediction objective of
Ho et al. (2020) with a cosine noise schedule (T = 1000) on random HR crops;
inference uses deterministic DDIM sampling (Song et al. 2021) with ``n_steps``
network evaluations on the full 512x512 image.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t, dim):
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    a = t.float()[:, None] * freqs[None]
    return torch.cat([torch.sin(a), torch.cos(a)], dim=1)


class ResBlockT(nn.Module):
    def __init__(self, cin, cout, tdim, groups=8):
        super().__init__()
        self.n1 = nn.GroupNorm(groups, cin)
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.t = nn.Linear(tdim, cout)
        self.n2 = nn.GroupNorm(groups, cout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, temb):
        h = self.c1(F.silu(self.n1(x)))
        h = h + self.t(temb)[:, :, None, None]
        h = self.c2(F.silu(self.n2(h)))
        return h + self.skip(x)


class UNet(nn.Module):
    def __init__(self, in_ch=1 + 10, out_ch=1, base=32, mults=(1, 2, 4, 4)):
        super().__init__()
        tdim = base * 4
        self.base = base
        self.temb = nn.Sequential(nn.Linear(base, tdim), nn.SiLU(), nn.Linear(tdim, tdim))
        self.inc = nn.Conv2d(in_ch, base, 3, padding=1)
        chs = [base * m for m in mults]
        self.down, self.pool = nn.ModuleList(), nn.ModuleList()
        prev = base
        for i, c in enumerate(chs):
            self.down.append(ResBlockT(prev, c, tdim))
            self.pool.append(nn.Conv2d(c, c, 3, stride=2, padding=1) if i < len(chs) - 1 else nn.Identity())
            prev = c
        self.mid = ResBlockT(prev, prev, tdim)
        self.up, self.upsample = nn.ModuleList(), nn.ModuleList()
        for i, c in reversed(list(enumerate(chs))):
            self.up.append(ResBlockT(prev + c, c, tdim))
            self.upsample.append(nn.Upsample(scale_factor=2, mode="nearest") if i > 0 else nn.Identity())
            prev = c
        self.out = nn.Sequential(nn.GroupNorm(8, prev), nn.SiLU(), nn.Conv2d(prev, out_ch, 3, padding=1))

    def forward(self, x, t):
        temb = self.temb(timestep_embedding(t, self.base))
        h = self.inc(x)
        skips = []
        for blk, pool in zip(self.down, self.pool):
            h = blk(h, temb)
            skips.append(h)
            h = pool(h)
        h = self.mid(h, temb)
        for blk, up in zip(self.up, self.upsample):
            h = blk(torch.cat([h, skips.pop()], 1), temb)
            h = up(h)
        return self.out(h)


def cosine_alphas_cumprod(T, s=0.008):
    steps = torch.arange(T + 1, dtype=torch.float64) / T
    f = torch.cos((steps + s) / (1 + s) * math.pi / 2) ** 2
    ac = f / f[0]
    betas = (1 - ac[1:] / ac[:-1]).clamp(max=0.999)
    return torch.cumprod(1 - betas, 0).float()


class SR3(nn.Module):
    """Wrapper exposing the same ``forward(lr_stack) -> sr`` interface as the GAN generators."""

    def __init__(self, in_ch=10, out_ch=1, scale=4, base=32, mults=(1, 2, 4, 4), T=1000, n_steps=50):
        super().__init__()
        self.scale, self.T, self.n_steps = scale, T, n_steps
        self.net = UNet(1 + in_ch, out_ch, base, tuple(mults))
        self.register_buffer("ac", cosine_alphas_cumprod(T), persistent=False)

    # images are handled in [-1, 1] inside the diffusion process
    def cond(self, lr_stack, size=None):
        size = size or (lr_stack.shape[-2] * self.scale, lr_stack.shape[-1] * self.scale)
        return F.interpolate(lr_stack, size=size, mode="bicubic", align_corners=False)

    def loss(self, lr_stack, hr):
        """Epsilon-prediction MSE.  hr in [0, 1]."""
        y0 = hr * 2 - 1
        c = self.cond(lr_stack, hr.shape[-2:])
        t = torch.randint(0, self.T, (hr.shape[0],), device=hr.device)
        a = self.ac[t][:, None, None, None]
        eps = torch.randn_like(y0)
        yt = a.sqrt() * y0 + (1 - a).sqrt() * eps
        return F.mse_loss(self.net(torch.cat([yt, c], 1), t), eps)

    @torch.no_grad()
    def forward(self, lr_stack, n_steps=None, generator=None):
        n_steps = n_steps or self.n_steps
        c = self.cond(lr_stack)
        y = torch.randn((c.shape[0], 1, *c.shape[-2:]), device=c.device, generator=generator)
        ts = torch.linspace(self.T - 1, 0, n_steps, device=c.device).long()
        for i, t in enumerate(ts):
            a = self.ac[t]
            a_prev = self.ac[ts[i + 1]] if i + 1 < len(ts) else torch.tensor(1.0, device=c.device)
            eps = self.net(torch.cat([y, c], 1), t.repeat(c.shape[0]))
            y0 = ((y - (1 - a).sqrt() * eps) / a.sqrt()).clamp(-1, 1)
            y = a_prev.sqrt() * y0 + (1 - a_prev).sqrt() * eps  # DDIM, eta = 0
        return (y + 1) / 2
