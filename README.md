# CMRB-HDCA: code, dataset and trained weights (ASCOM-D-26-00429)

Contents, following the referee's request for the trained model weights, the co-registered
dataset construction, and the training code:

| Folder | Contents |
|---|---|
| `code/` | Dataset construction, ten-channel preprocessing, models, training |
| `Dataset/A_patch_dataset/` | Active-region patches, 8-bit PNG, MDI 128x128 (`lr`) and HMI 512x512 (`hr`): 5,736 / 382 / 256 train / val / test pairs |
| `Dataset/B_fulldisc_dataset/` | Co-registered full-disc pairs in gauss (`.npy`, NaN off disc): 590 / 118 / 78 pairs, plus four temporal splits |
| `model_weights/` | Checkpoint selected on validation PSNR for every trained model, with its configuration and input-channel statistics |

## Set-up

    cd code
    pip install -r requirements.txt
    python scripts/setup_packaged_data.py      # arranges ../Dataset under code/data

## Dataset construction

- Full disc: `scripts/fetch_jsoc_direct.py` (download and co-registration from JSOC; procedure in
  `cmrbhdca/coregister.py`). `scripts/fetch_and_build.py`, or `01_fetch_data.py` and
  `02_build_pairs.py`, do the same through a registered JSOC export.
- Splits: `scripts/03_make_splits.py` (random, and blocked temporal folds with a 14-day buffer).
- Patches: `scripts/prepare_patch_dataset.py` (duplicate removal and split by observation).
- Ten-channel input, signed logarithm and fixed normalisation: `cmrbhdca/preprocessing.py`.

## Training

    python scripts/train.py --config configs/cmrb_hdca.yaml \
        --data-root data/patches --split data/splits_patches/random.json --run-dir runs/random/cmrb_hdca

Other models: replace the configuration file (`configs/*.yaml`). For the full-disc data use
`data/fulldisc` and a split from `data/splits_fulldisc/`.
