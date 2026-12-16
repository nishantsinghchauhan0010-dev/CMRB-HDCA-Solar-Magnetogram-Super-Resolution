"""Model registry: every model is built from (name, kwargs) so that runs are fully described by configs."""
from .baselines import RLFN, SRCNN, Bicubic, Discriminator, RRDBNet, SRResNet
from .cmrb_hdca import CMRBHDCAGenerator
from .diffusion import SR3

REGISTRY = {
    "bicubic": Bicubic,
    "srcnn": SRCNN,
    "rlfn": RLFN,
    "srgan": SRResNet,
    "esrgan": RRDBNet,
    "sr3": SR3,
    "cmrb_hdca": CMRBHDCAGenerator,
}


def build_model(name: str, **kwargs):
    return REGISTRY[name](**kwargs)


def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


__all__ = ["build_model", "count_params", "Discriminator", "REGISTRY"]
