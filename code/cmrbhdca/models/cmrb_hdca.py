"""CMRB-HDCA generator (Fig. 1, Eqs. 2-4, Algorithm 1 of the manuscript).

The same class also builds the ablation variants:
    block='res',  hdca=False  -> SRGAN-style baseline trunk (no CMRB, no HDCA)
    block='cmrb', hdca=False  -> + CMRB only
    block='res',  hdca=True   -> + HDCA only
    block='cmrb', hdca=True   -> full model
All variants share the head, the up-sampler, the losses and the discriminator, so
only the trunk differs.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SE(nn.Module):
    """Squeeze-and-excitation channel re-weighting (Hu et al. 2018), Eq. (2) second factor."""

    def __init__(self, c, reduction=16):
        super().__init__()
        h = max(c // reduction, 4)
        self.fc1 = nn.Conv2d(c, h, 1)
        self.fc2 = nn.Conv2d(h, c, 1)

    def forward(self, x):
        w = F.adaptive_avg_pool2d(x, 1)
        return x * torch.sigmoid(self.fc2(F.silu(self.fc1(w))))


class CMRB(nn.Module):
    """Cross-Modal Residual Block.

    DWConv3x3 -> PWConv1x1 (C -> eC) -> SiLU -> SE -> PWConv1x1 (eC -> C) -> + X
    (Algorithm 1, line 8).  'Cross-modal' refers to mixing the heterogeneous
    derived channels (intensity, pyramid and edge/texture responses) of the
    ten-channel stack; they are not independent instruments.
    """

    def __init__(self, c=64, expansion=6, se_reduction=16):
        super().__init__()
        self.dw = nn.Conv2d(c, c, 3, padding=1, groups=c)
        self.pw1 = nn.Conv2d(c, expansion * c, 1)
        self.se = SE(expansion * c, se_reduction)
        self.pw2 = nn.Conv2d(expansion * c, c, 1)

    def forward(self, x):
        f = F.silu(self.pw1(self.dw(x)))
        f = self.se(f)
        return x + self.pw2(f)


class ResBlock(nn.Module):
    """SRGAN residual block (Conv-BN-PReLU-Conv-BN + skip), used for the ablation baseline."""

    def __init__(self, c=64):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1), nn.BatchNorm2d(c), nn.PReLU(c),
            nn.Conv2d(c, c, 3, padding=1), nn.BatchNorm2d(c),
        )

    def forward(self, x):
        return x + self.body(x)


class HDCA(nn.Module):
    """Hierarchical Dual-Context Attention, Eq. (4).

    Global context G: region-wise context vectors from adaptive average pooling at
    several hierarchical levels (1x1, 2x2, 4x4 regions), each passed through a
    bottleneck (1x1 conv C -> C/r -> C), re-projected to HxW and summed.
    Local context: sequential 3x3 -> 5x5 -> 7x7 convolutions (L1, L2, L3).
    Y = X * sigmoid(Conv1x1([X, L1, L2, L3, G])).
    """

    def __init__(self, c=64, levels=(1, 2, 4), reduction=4):
        super().__init__()
        self.levels = levels
        h = max(c // reduction, 8)
        self.bottlenecks = nn.ModuleList(
            nn.Sequential(nn.Conv2d(c, h, 1), nn.SiLU(), nn.Conv2d(h, c, 1)) for _ in levels
        )
        self.l1 = nn.Conv2d(c, c, 3, padding=1)
        self.l2 = nn.Conv2d(c, c, 5, padding=2)
        self.l3 = nn.Conv2d(c, c, 7, padding=3)
        self.fuse = nn.Conv2d(5 * c, c, 1)

    def forward(self, x):
        H, W = x.shape[-2:]
        g = 0
        for lv, bn in zip(self.levels, self.bottlenecks):
            ctx = bn(F.adaptive_avg_pool2d(x, lv))
            g = g + F.interpolate(ctx, size=(H, W), mode="nearest")
        l1 = F.silu(self.l1(x))
        l2 = F.silu(self.l2(l1))
        l3 = F.silu(self.l3(l2))
        a = torch.sigmoid(self.fuse(torch.cat([x, l1, l2, l3, g], dim=1)))
        return x * a


class Upsampler(nn.Module):
    def __init__(self, c, scale=4):
        super().__init__()
        layers = []
        for _ in range({2: 1, 4: 2, 8: 3}[scale]):
            layers += [nn.Conv2d(c, 4 * c, 3, padding=1), nn.PixelShuffle(2), nn.SiLU()]
        self.body = nn.Sequential(*layers)

    def forward(self, x):
        return self.body(x)


class CMRBHDCAGenerator(nn.Module):
    def __init__(self, in_ch=10, out_ch=1, c=64, n_blocks=12, scale=4, block="cmrb", hdca=True,
                 expansion=6, n_res_blocks=None):
        super().__init__()
        self.head = nn.Conv2d(in_ch, c, 3, padding=1)
        if block == "cmrb":
            blocks = [CMRB(c, expansion) for _ in range(n_blocks)]
        elif block == "res":
            blocks = [ResBlock(c) for _ in range(n_res_blocks or 16)]
        else:
            raise ValueError(block)
        self.trunk = nn.Sequential(*blocks)
        self.hdca = HDCA(c) if hdca else nn.Identity()
        self.fuse = nn.Conv2d(c, c, 1)
        self.up = Upsampler(c, scale)
        self.tail = nn.Conv2d(c, out_ch, 3, padding=1)

    def forward(self, x):
        f0 = self.head(x)
        fd = self.trunk(f0)
        f = self.fuse(self.hdca(fd) + f0)
        return self.tail(self.up(f))
