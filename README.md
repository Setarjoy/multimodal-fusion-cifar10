# Multimodal Fusion: CIFAR-10 Image + Metadata

From Module 3 of the *Multimodal Learning, Signal Processing, and Audio*
practicum — a late-fusion model combining CIFAR-10 images with a synthetic,
class-correlated scalar metadata feature, compared against an image-only
baseline.

## Contents

| File | Description |
|---|---|
| `lab3_4_multimodal_fusion.py` | Image-only CNN baseline vs. image+metadata late-fusion model |

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install torch torchvision matplotlib numpy
```

## Running

```bash
python lab3_4_multimodal_fusion.py
```

Downloads CIFAR-10 (~170MB) into `./data/` on first run. Trains on a 6,000 /
1,500 train/val subset (not the full 50k/10k split) to keep runtime
reasonable on a laptop CPU/MPS — adjust `TRAIN_SUBSET` / `VAL_SUBSET` in the
script for a full run.

## Results

| Model | Validation Accuracy |
|---|---|
| Image-only | 36.9% |
| Image + Metadata (late fusion) | **65.5%** |

Per-class accuracy shows the improvement isn't uniform — most classes gain
substantially (e.g. `cat`: 0.7% → 51.7%), but `deer` actually drops
(35.0% → 27.7%), showing that fusion gains are not guaranteed to be
consistent across all classes even when the metadata is directly correlated
with the label.
