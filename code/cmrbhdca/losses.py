"""Composite generator objective, Eq. (5) of the manuscript.

L_G = l1*L_L1 + l2*L_MS-SSIM + l3*L_wavelet + l4*L_perc + l5*L_TV + l6*L_adv

L_L1       mean |G(x) - y|
L_MS-SSIM  1 - MS-SSIM(G(x), y); 5 scales, weights (0.0448, 0.2856, 0.3001, 0.2363, 0.1333),
           Gaussian window 11x11 / sigma 1.5, 2x2 average pooling between scales
           (Wang, Simoncelli & Bovik 2003)
L_wavelet  mean |W_s(G(x)) - W_s(y)| over the LH, HL, HH sub-bands of a one-level Haar DWT
L_perc     MSE between VGG-19 relu3_4 feature maps (ImageNet weights, frozen); the
           single-channel image is replicated to 3 channels and ImageNet-normalised
L_TV       anisotropic total variation, mean |dx| + mean |dy|
L_adv      BCE-with-logits(D(G(x)), 1)
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .metrics import ssim_map

MS_W = (0.0448, 0.2856, 0.3001, 0.2363, 0.1333)


def ms_ssim(x, y, weights=MS_W):
    vals = []
    for i, _ in enumerate(weights):
        s, cs = ssim_map(x, y)
        if i < len(weights) - 1:
            vals.append(F.relu(cs.mean(dim=(1, 2, 3))))
            x, y = F.avg_pool2d(x, 2), F.avg_pool2d(y, 2)
        else:
            vals.append(F.relu(s.mean(dim=(1, 2, 3))))
    w = torch.tensor(weights, device=x.device, dtype=x.dtype)
    return torch.prod(torch.stack(vals, 0) ** w[:, None], dim=0)


def haar_highpass(x):
    a = x[..., 0::2, 0::2]
    b = x[..., 0::2, 1::2]
    c = x[..., 1::2, 0::2]
    d = x[..., 1::2, 1::2]
    lh = (a - b + c - d) / 2
    hl = (a + b - c - d) / 2
    hh = (a - b - c + d) / 2
    return lh, hl, hh


def tv_loss(x):
    return (x[..., 1:, :] - x[..., :-1, :]).abs().mean() + (x[..., :, 1:] - x[..., :, :-1]).abs().mean()


class VGGPerceptual(nn.Module):
    def __init__(self):
        super().__init__()
        from torchvision.models import VGG19_Weights, vgg19

        self.f = vgg19(weights=VGG19_Weights.IMAGENET1K_V1).features[:18].eval()  # up to relu3_4
        for p in self.f.parameters():
            p.requires_grad_(False)
        self.register_buffer("m", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("s", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x, y):
        x = (x.repeat(1, 3, 1, 1) - self.m) / self.s
        y = (y.repeat(1, 3, 1, 1) - self.m) / self.s
        return F.mse_loss(self.f(x), self.f(y))


class CompositeLoss(nn.Module):
    def __init__(self, weights=(1.0, 0.5, 0.2, 0.01, 1e-6, 1e-3), use_perceptual=True):
        super().__init__()
        self.w = weights
        self.perc = VGGPerceptual() if (use_perceptual and weights[3] > 0) else None

    def forward(self, sr, hr, d_fake_logits=None):
        l1 = F.l1_loss(sr, hr)
        lms = 1 - ms_ssim(sr.clamp(0, 1), hr).mean()
        lw = sum(F.l1_loss(a, b) for a, b in zip(haar_highpass(sr), haar_highpass(hr))) / 3
        lp = self.perc(sr, hr) if self.perc is not None else sr.new_zeros(())
        ltv = tv_loss(sr)
        ladv = (F.binary_cross_entropy_with_logits(d_fake_logits, torch.ones_like(d_fake_logits))
                if d_fake_logits is not None else sr.new_zeros(()))
        w = self.w
        total = w[0] * l1 + w[1] * lms + w[2] * lw + w[3] * lp + w[4] * ltv + w[5] * ladv
        parts = {k: float(v.detach()) for k, v in
                 dict(l1=l1, msssim=lms, wavelet=lw, perc=lp, tv=ltv, adv=ladv).items()}
        return total, parts
