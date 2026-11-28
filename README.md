# VisionPolarityPicker

A vision-based deep learning package for **seismic P-wave and SH-wave first-motion polarity picking** with **Monte Carlo Dropout uncertainty quantification (PoViT-UQ)**, designed for training on large regional catalogs (e.g., Southern California / Ross et al., 2018) and transferring to borehole microseismic monitoring (e.g., Utah FORGE P & rotated transverse SH polarities for Bayesian focal mechanism inversion).

## Architecture Overview

```
Raw 1D Waveform (B, 1, 256)  [no zero-phase filtering -> zero acausal pre-ringing]
        │
        ▼
1. GPU Multi-Gain Variable-Area RGB Renderer (render.py)
   • Band 0: 1x full-window peak gain (overall SNR & pre-arrival context)
   • Band 1: 5x clipped gain (lifts weak vertical P & emergent SH first breaks)
   • Band 2: Causal first-difference dx/dt (strips low-freq P-coda drift, highlights break slope)
   • Distinct positive (red) vs. negative (blue) variable-area shading + charcoal stroke
   • Exact vertical mirror symmetry under sign flip (x -> -x)
        │
        ▼
2. Pretrained 2D Vision Backbone + Row-Preserving 1D FPN (model.py)
   • ConvNeXtV2-Pico (~10M params, timm) or built-in TinyConv2D offline backbone
   • Row-preserving avg+max vertical pooling keeps all 3 bands separate at every stage
   • Top-down 1D FPN fuses down to stride-4 (64 time tokens for L=256)
        │
        ├──▶ Auxiliary 1D Onset Head (B, 1, 256): supervises shifted pick_idx
        │
        ▼
3. CLS-Token Transformer Encoder + Dropout MLP (model.py, uq.py)
   • Predicts [Up, Down, Noise] with interpretable CLS -> time attention
   • PoViT-UQ Monte Carlo Dropout (s_median, s_iqr, class_iqr) + Temperature Calibration
```

## Key Scientific Upgrades

1. **SH-Aware Pre-Pick P-Coda Augmentation (`dataset.py`):**
   - Mixes realistic, non-stationary post-P coda from donor seismograms ahead of (and decaying across) the arrival while verifying first-motion sign preservation.
   - Adds **coda-only hard negatives** to the `Noise` class so the model distinguishes genuine SH breaks from scattered P-coda swings.
   - Adds **pulse-width / time-scale jitter** around the exact pick index for cross-domain transfer across sampling rates (100 Hz SCSN → 2000 Hz Utah FORGE downhole geophones) and P vs. SH pulse widths.
2. **Label-Noise-Robust Training (`losses.py`):**
   - Southern California polarity catalogs contain ~3–4% mislabeled picks (creating an ~96% apparent ceiling).
   - Uses **Symmetric Cross-Entropy (SCE)** (with noise-scaled soft labels) so mislabeled picks have bounded gradients and do not cause overconfident polarity flips.
   - Exports high-confidence `Up ↔ Down` disagreements (`suspected_label_errors.csv`) during evaluation for catalog auditing.
3. **Strictly Causal Preprocessing (`uq.py`):**
   - Never applies zero-phase `filtfilt` or symmetric STFT denoising to waveforms; optional inference filtering uses causal minimum-phase `sosfilt`.

## Quick Start

### Install
```bash
pip install -e .
```

### Preview the 3-Band Variable-Area Wiggle Images
```bash
python scripts/preview_wiggles.py --output outputs/wiggle_preview.png
```

### Train (Local GPU or Google Colab L4/A100)
```bash
python scripts/train.py \
    --train-h5 data/train.hdf5 \
    --val-h5 data/test.hdf5 \
    --output-dir runs/vpp_convnextv2_sh \
    --backbone convnextv2_pico.fcmae_ft_in1k \
    --loss-type sce --sh-coda-prob 0.30 \
    --epochs 30 --batch-size 256 --amp bf16
```
See [`scripts/colab_train.ipynb`](scripts/colab_train.ipynb) for a ready-to-run Colab workflow.

### Evaluate (Standard P + SH-Coda Stress Test + Label-Noise Audit)
```bash
python scripts/evaluate.py \
    --checkpoint runs/vpp_convnextv2_sh/best_model.pt \
    --test-h5 data/test.hdf5 \
    --output-dir outputs/eval_sh \
    --num-viz 20 --mc-iters 100
```

### Inference on Utah FORGE / High-Rate Borehole Traces
```python
import torch
from VisionPolarityPicker import create_model, PolarityPredictor

ckpt = torch.load("runs/vpp_convnextv2_sh/best_model.pt", map_location="cpu", weights_only=False)
cfg = {**ckpt["model_config"], "pretrained": False}
model = create_model(**cfg)
model.load_state_dict(ckpt["state_dict"])

predictor = PolarityPredictor(model, device="cuda", temperature=ckpt["temperature"])
# For 2000 Hz Utah FORGE trace (vertical Z for P, or rotated transverse T for SH):
res = predictor.predict(
    trace,
    pick_sample=pick_idx,
    sr=2000.0,
    window_pre_s=0.078,   # scale window duration to match microseismic pulse width
    window_post_s=0.050,
    causal_freqmin=5.0,   # strictly causal Butterworth highpass (zero pre-ringing)
    mc_iters=100,
)
print(res["pred_label"], res["pred_prob"], res["s_median"], res["s_iqr"])
```

## Repository Layout

- `VisionPolarityPicker/render.py` — GPU-batched multi-gain variable-area RGB wiggle rasterizer.
- `VisionPolarityPicker/dataset.py` — Ross et al. HDF5 & array datasets with SH-coda augmentation and onset targets.
- `VisionPolarityPicker/losses.py` — Symmetric Cross-Entropy (SCE), Generalized Cross-Entropy (GCE), onset loss, and label-error audit.
- `VisionPolarityPicker/model.py` — `VisionPolarityPicker` (`ConvNeXtV2` / `TinyConv2D` + row-preserving FPN + CLS Transformer + onset head).
- `VisionPolarityPicker/uq.py` — MC-Dropout UQ (`PoViT-UQ`), temperature calibration, ECE, causal filtering, and `PolarityPredictor`.
- `VisionPolarityPicker/viz.py` — Wiggle + onset + CLS attention plots, confusion matrices, and reliability diagrams.
- `scripts/` — `train.py`, `evaluate.py`, `preview_wiggles.py`, and `colab_train.ipynb`.
- `tests/` — Synthetic unit and integration test suite.
