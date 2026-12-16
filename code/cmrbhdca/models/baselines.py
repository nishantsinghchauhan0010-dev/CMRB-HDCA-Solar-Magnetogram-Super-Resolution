"""Baseline super-resolution networks, re-implemented from their original papers and
adapted only at the input/output layers (10-channel input stack, 1-channel output).

Configuration actually used is documented in ``configs/*.yaml``.

    SRCNN     Dong et al. (2016), 9-5-5, 64/32 filters, operates on the bicubically
              up-sampled stack (as in the original method).
    RLFN      Kong et al. (2022), Residual Local Feature Blocks + ESA, 52 features,
              6 blocks (canonical RLFN configuration).
    SRResNet  Ledig et al. (2017) SRGAN generator, 16 residual blocks, 64 features (canonical).
    RRDBNet   Wang et al. (2018) ESRGAN generator; 64 features, growth 32, **2 RRDBs**
              (reduced from 23 to match the ~1.5 M parameter budget of the other models).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class Bicubic(nn.Module):
    """Bicubic interpolation of channel 0 (the processed magnetogram)."""

    def __init__(self, scale=4, **_):
        super().__init__()
        self.scale = scale
        self.dummy = nn.Parameter(torch.zeros(()), requires_grad=False)

    def forward(self, x):
        return F.interpolate(x[:, :1], scale_factor=self.scale, mode="bicubic", align_corners=False)


class SRCNN(nn.Module):
    def __init__(self, in_ch=10, out_ch=1, scale=4, f=(9, 5, 5), n=(64, 32)):
        super().__init__()
        self.scale = scale
        self.c1 = nn.Conv2d(in_ch, n[0], f[0], padding=f[0] // 2)
        self.c2 = nn.Conv2d(n[0], n[1], f[1], padding=f[1] // 2)
        self.c3 = nn.Conv2d(n[1], out_ch, f[2], padding=f[2] // 2)

    def forward(self, x):
        x = F.interpolate(x, scale_factor=self.scale, mode="bicubic", align_corners=False)
        return self.c3(F.relu(self.c2(F.relu(self.c1(x)))))


# ---------------------------------------------------------------- RLFN (RLFB + ESA)

class ESA(nn.Module):
    def __init__(self, c, esa_c=16):
        super().__init__()
        self.conv1 = nn.Conv2d(c, esa_c, 1)
        self.conv_f = nn.Conv2d(esa_c, esa_c, 1)
        self.conv2 = nn.Conv2d(esa_c, esa_c, 3, stride=2, padding=0)
        self.conv3 = nn.Conv2d(esa_c, esa_c, 3, padding=1)
        self.conv4 = nn.Conv2d(esa_c, c, 1)

    def forward(self, x):
        c1_ = self.conv1(x)
        c1 = self.conv2(c1_)
        v_max = F.max_pool2d(c1, kernel_size=7, stride=3)
        c3 = self.conv3(v_max)
        c3 = F.interpolate(c3, (x.size(2), x.size(3)), mode="bilinear", align_corners=False)
        cf = self.conv_f(c1_)
        return x * torch.sigmoid(self.conv4(c3 + cf))


class RLFB(nn.Module):
    def __init__(self, c, esa_c=16):
        super().__init__()
        self.c1 = nn.Conv2d(c, c, 3, padding=1)
        self.c2 = nn.Conv2d(c, c, 3, padding=1)
        self.c3 = nn.Conv2d(c, c, 3, padding=1)
        self.c5 = nn.Conv2d(c, c, 1)
        self.esa = ESA(c, esa_c)

    def forward(self, x):
        out = F.leaky_relu(self.c1(x), 0.05)
        out = F.leaky_relu(self.c2(out), 0.05)
        out = F.leaky_relu(self.c3(out), 0.05)
        return self.esa(self.c5(out + x))


class RLFN(nn.Module):
    def __init__(self, in_ch=10, out_ch=1, scale=4, c=52, n_blocks=6, esa_c=16):
        super().__init__()
        self.head = nn.Conv2d(in_ch, c, 3, padding=1)
        self.blocks = nn.Sequential(*[RLFB(c, esa_c) for _ in range(n_blocks)])
        self.conv = nn.Conv2d(c, c, 3, padding=1)
        self.up = nn.Sequential(nn.Conv2d(c, out_ch * scale * scale, 3, padding=1), nn.PixelShuffle(scale))

    def forward(self, x):
        f = self.head(x)
        return self.up(self.conv(self.blocks(f)) + f)


# ---------------------------------------------------------------- SRResNet (SRGAN G)

class _SRResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1), nn.BatchNorm2d(c), nn.PReLU(c),
            nn.Conv2d(c, c, 3, padding=1), nn.BatchNorm2d(c),
        )

    def forward(self, x):
        return x + self.body(x)


class SRResNet(nn.Module):
    def __init__(self, in_ch=10, out_ch=1, scale=4, c=64, n_blocks=16):
        super().__init__()
        self.head = nn.Sequential(nn.Conv2d(in_ch, c, 9, padding=4), nn.PReLU(c))
        self.blocks = nn.Sequential(*[_SRResBlock(c) for _ in range(n_blocks)])
        self.mid = nn.Sequential(nn.Conv2d(c, c, 3, padding=1), nn.BatchNorm2d(c))
        ups = []
        for _ in range(scale // 2):
            ups += [nn.Conv2d(c, 4 * c, 3, padding=1), nn.PixelShuffle(2), nn.PReLU(c)]
        self.up = nn.Sequential(*ups)
        self.tail = nn.Conv2d(c, out_ch, 9, padding=4)

    def forward(self, x):
        f = self.head(x)
        return self.tail(self.up(self.mid(self.blocks(f)) + f))


# ---------------------------------------------------------------- RRDBNet (ESRGAN G)

class _RDB(nn.Module):
    def __init__(self, c=64, g=32):
        super().__init__()
        self.convs = nn.ModuleList([nn.Conv2d(c + i * g, g, 3, padding=1) for i in range(4)])
        self.last = nn.Conv2d(c + 4 * g, c, 3, padding=1)

    def forward(self, x):
        feats = [x]
        for conv in self.convs:
            feats.append(F.leaky_relu(conv(torch.cat(feats, 1)), 0.2))
        return x + 0.2 * self.last(torch.cat(feats, 1))


class _RRDB(nn.Module):
    def __init__(self, c=64, g=32):
        super().__init__()
        self.b = nn.Sequential(_RDB(c, g), _RDB(c, g), _RDB(c, g))

    def forward(self, x):
        return x + 0.2 * self.b(x)


class RRDBNet(nn.Module):
    def __init__(self, in_ch=10, out_ch=1, scale=4, c=64, g=32, n_blocks=2):
        super().__init__()
        self.scale = scale
        self.head = nn.Conv2d(in_ch, c, 3, padding=1)
        self.body = nn.Sequential(*[_RRDB(c, g) for _ in range(n_blocks)])
        self.trunk = nn.Conv2d(c, c, 3, padding=1)
        self.up1 = nn.Conv2d(c, c, 3, padding=1)
        self.up2 = nn.Conv2d(c, c, 3, padding=1)
        self.hr = nn.Conv2d(c, c, 3, padding=1)
        self.tail = nn.Conv2d(c, out_ch, 3, padding=1)

    def forward(self, x):
        f = self.head(x)
        f = f + self.trunk(self.body(f))
        f = F.leaky_relu(self.up1(F.interpolate(f, scale_factor=2, mode="nearest")), 0.2)
        f = F.leaky_relu(self.up2(F.interpolate(f, scale_factor=2, mode="nearest")), 0.2)
        return self.tail(F.leaky_relu(self.hr(f), 0.2))


# ---------------------------------------------------------------- Discriminator

class Discriminator(nn.Module):
    """SRGAN-style discriminator (Sec. 3.3): 8 conv layers 64-64-128-128-256-256-512-512,
    stride 2 on every second layer, BN (except first), LeakyReLU(0.2), adaptive average
    pooling and two fully connected layers producing a single logit."""

    def __init__(self, in_ch=1, base=64):
        super().__init__()
        chs = [base, base, 2 * base, 2 * base, 4 * base, 4 * base, 8 * base, 8 * base]
        layers, prev = [], in_ch
        for i, c in enumerate(chs):
            stride = 2 if i % 2 == 1 else 1
            layers.append(nn.Conv2d(prev, c, 3, stride=stride, padding=1))
            if i > 0:
                layers.append(nn.BatchNorm2d(c))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            prev = c
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(nn.Linear(prev, 1024), nn.LeakyReLU(0.2, inplace=True), nn.Linear(1024, 1))

    def forward(self, x):
        return self.fc(self.pool(self.features(x)).flatten(1))
