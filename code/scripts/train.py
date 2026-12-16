#!/usr/bin/env python
"""Train one model on one split.  Model selection uses the validation split only.

    python scripts/train.py --config configs/cmrb_hdca.yaml \
        --split data/splits/random.json --run-dir runs/random/cmrb_hdca
"""
import argparse

import _path  # noqa: F401
from cmrbhdca.models import build_model, count_params
from cmrbhdca.train import train
from cmrbhdca.utils import dump_json, environment_info, load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--set", nargs="*", default=[], help="overrides, e.g. train.epochs=2")
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    cfg["data"]["split_file"] = a.split
    if a.data_root:
        cfg["data"]["root"] = a.data_root
    cfg["config_name"] = a.config
    if cfg["train"]["regime"] == "none":  # bicubic: nothing to train
        from pathlib import Path

        Path(a.run_dir).mkdir(parents=True, exist_ok=True)
        dump_json(cfg, f"{a.run_dir}/config.json")
        dump_json(environment_info(), f"{a.run_dir}/env.json")
        m = build_model(cfg["model"]["name"], **cfg["model"].get("kwargs", {}))
        dump_json({"params": count_params(m)}, f"{a.run_dir}/model_info.json")
        return
    train(cfg, a.run_dir)


if __name__ == "__main__":
    main()
