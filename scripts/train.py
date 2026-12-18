"""Train VisionPolarityPicker on Ross et al. (2018) HDF5 polarity datasets.

Features:
- GPU-batched multi-gain variable-area wiggle rendering inside the model forward pass.
- SH-aware pre-pick P-coda augmentation and coda-only hard negatives.
- Label-noise-robust Symmetric Cross-Entropy (SCE) loss for ~3–4% mislabeled SCSN picks.
- Differential learning rates for pretrained 2D backbone vs. FPN/Transformer head.
- Separate validation tracking for standard P polarity, SH-coda polarity, noise, and onset MAE.
- Post-hoc temperature calibration saved inside the checkpoint for Bayesian inversion.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from VisionPolarityPicker.dataset import PolarityEvalDataset, PolarityTrainDataset
from VisionPolarityPicker.gpu_augment import GPUPolarityAugmentor, RawPolarityDataset
from VisionPolarityPicker.losses import PolarityMultiTaskLoss
from VisionPolarityPicker.model import create_model
from VisionPolarityPicker.uq import compute_ece, fit_temperature


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train VisionPolarityPicker")
    p.add_argument("--train-h5", type=str, required=True, help="Path to train.hdf5")
    p.add_argument("--val-h5", type=str, required=True, help="Path to validation/test.hdf5")
    p.add_argument("--output-dir", type=str, default="runs/vpp_convnextv2", help="Output directory")
    p.add_argument("--backbone", type=str, default="convnextv2_pico.fcmae_ft_in1k")
    p.add_argument("--no-pretrained", action="store_true", help="Train backbone from scratch")
    p.add_argument("--render-mode", type=str, default="multi_gain", choices=["multi_gain", "multi_scale"])
    p.add_argument("--band2-mode", type=str, default="causal_diff", choices=["causal_diff", "high_gain", "local_norm"])
    p.add_argument("--gain-mid", type=float, default=5.0)
    p.add_argument("--gain-micro", type=float, default=2.0, help="Gain for Micro zoom band in multi_scale mode")
    p.add_argument("--ms-band2", type=str, default="causal_area", choices=["micro", "causal_area", "signed_energy"], help="Band 2 view in multi_scale renderer")
    p.add_argument("--noise-floor-k", type=float, default=0.0, help="Causal pre-arrival MAD noise-floor multiplier in multi_scale renderer (0 = disable)")
    p.add_argument("--pre-ring-prob", type=float, default=0.0, help="Probability of zero-phase bandpass pre-ringing augmentation during training")
    p.add_argument("--preserve-iters", type=int, default=4, help="Sign-preservation decay iterations in GPU augmentor (lower lets pre-arrival ripples survive)")
    p.add_argument("--img-h", type=int, default=192)
    p.add_argument("--img-w", type=int, default=256)
    p.add_argument("--fpn-dim", type=int, default=128)
    p.add_argument("--transformer-layers", type=int, default=2)
    p.add_argument("--transformer-heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.25)
    p.add_argument("--drop-path-rate", type=float, default=0.15, help="Stochastic depth drop-path rate for 2D backbone")
    p.add_argument("--no-onset-head", action="store_true")

    # Loss & noisy-label robustness
    p.add_argument("--loss-type", type=str, default="sce", choices=["sce", "gce", "kl"])
    p.add_argument("--sce-alpha", type=float, default=1.0)
    p.add_argument("--sce-beta", type=float, default=0.5)
    p.add_argument("--lambda-onset", type=float, default=0.5)

    # Augmentation & SH-coda controls
    p.add_argument("--no-noise-aug", action="store_true", help="Disable all synthetic noise, SH-coda, time-stretch, and label smoothing")
    p.add_argument("--base-aug", action="store_true", help="Match baseline 1D ResNet+Transformer Ross augmentation exactly (no SH-coda/time-stretch/HF noise; val amp_sig=0)")
    p.add_argument("--include-raw-noise", action="store_true", help="Include native Y==2 Noise traces from HDF5 (if present)")
    p.add_argument("--sh-coda-prob", type=float, default=0.30, help="Fraction of signal samples with SH pre-pick P-coda")
    p.add_argument("--sh-coda-min-ratio", type=float, default=0.15)
    p.add_argument("--sh-coda-max-ratio", type=float, default=0.55)
    p.add_argument("--time-stretch-prob", type=float, default=0.25)
    p.add_argument("--noise-class-prob", type=float, default=0.20)
    p.add_argument("--random-shift", type=int, default=16)

    # Optimization
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4, help="Peak learning rate for FPN/Transformer heads")
    p.add_argument("--backbone-lr-scale", type=float, default=0.25, help="Backbone LR multiplier")
    p.add_argument("--weight-decay", type=float, default=3e-2)
    p.add_argument("--ema-decay", type=float, default=0.999, help="Exponential Moving Average decay (0 to disable)")
    p.add_argument("--warmup-epochs", type=float, default=1.0, help="Linear warmup duration in epochs (fractional allowed)")
    p.add_argument("--patience", type=int, default=7)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--val-max-samples", type=int, default=None, help="Max validation traces per epoch (default: 50000 or max_samples//5)")
    p.add_argument("--min-snr", type=float, default=None, help="Optional minimum SNR filter if HDF5 has 'snr' dataset")
    p.add_argument("--init-from", type=str, default=None, help="Optional checkpoint path to warm-start model weights")
    p.add_argument("--augment-device", type=str, default="auto", choices=["auto", "gpu", "cpu"])
    p.add_argument("--compile", action="store_true", help="Compile model with torch.compile for faster GPU training")
    p.add_argument("--amp", type=str, default="bf16", choices=["bf16", "fp16", "none"])
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ModelEMA:
    """Exponential Moving Average of model weights with fused foreach updates."""

    def __init__(self, model: torch.nn.Module, decay: float = 0.999):
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.decay = float(decay)
        self.updates = 0
        self._ema_floats: list[torch.Tensor] = []
        self._src_floats: list[torch.Tensor] = []
        self._ema_other: list[torch.Tensor] = []
        self._src_other: list[torch.Tensor] = []
        ema_sd = self.module.state_dict()
        src_sd = model.state_dict()
        for k, ema_v in ema_sd.items():
            src_v = src_sd[k].detach()
            if ema_v.is_floating_point() and ema_v.dtype == src_v.dtype:
                self._ema_floats.append(ema_v)
                self._src_floats.append(src_v)
            else:
                self._ema_other.append(ema_v)
                self._src_other.append(src_v)

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        if self._ema_floats:
            torch._foreach_lerp_(self._ema_floats, self._src_floats, 1.0 - d)
        for ema_v, src_v in zip(self._ema_other, self._src_other):
            ema_v.copy_(src_v)


class FastTensorBatchLoader:
    """Zero-worker vectorized batch slicer for in-RAM ``RawPolarityDataset``."""

    def __init__(self, ds: RawPolarityDataset, batch_size: int, shuffle: bool = False, drop_last: bool = False):
        self.ds = ds
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)

    def __len__(self) -> int:
        n = len(self.ds)
        return (n // self.batch_size) if self.drop_last else ((n + self.batch_size - 1) // self.batch_size)

    def __iter__(self):
        n = len(self.ds)
        perm = torch.randperm(n) if self.shuffle else None
        limit = (n // self.batch_size) * self.batch_size if self.drop_last else n
        for s in range(0, limit, self.batch_size):
            idx = perm[s : s + self.batch_size] if perm is not None else slice(s, min(s + self.batch_size, n))
            yield self.ds.X[idx], self.ds.Y[idx]


@torch.no_grad()
def evaluate_loader(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: PolarityMultiTaskLoss,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    val_aug: GPUPolarityAugmentor | None = None,
    val_seed: int = 42,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    model.eval()
    use_amp = amp_dtype is not None and device.type == "cuda"
    val_gen = torch.Generator(device=device).manual_seed(int(val_seed)) if val_aug is not None else None

    total_loss = 0.0
    total_cls = 0.0
    total_onset = 0.0
    n_batches = 0

    all_logits = []
    all_true = []
    all_is_sh = []
    onset_errs = []

    for batch in loader:
        if val_aug is not None:
            x_raw, y_raw = batch
            x, label_soft, onset_target, meta = val_aug(
                x_raw.to(device, non_blocking=True),
                y_raw.to(device, non_blocking=True),
                generator=val_gen,
            )
            meta_cpu = meta.cpu()
        else:
            x, label_soft, onset_target, meta_cpu = batch
            x = x.to(device, non_blocking=True)
            label_soft = label_soft.to(device, non_blocking=True)
            onset_target = onset_target.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            class_logits, onset_logits = model(x)
            losses = criterion(class_logits, onset_logits, label_soft, onset_target)

        total_loss += float(losses["loss"].item())
        total_cls += float(losses["cls_loss"].item())
        total_onset += float(losses["onset_loss"].item())
        n_batches += 1

        all_logits.append(class_logits.float().cpu().numpy())
        all_true.append(meta_cpu[:, 0].long().numpy())
        all_is_sh.append(meta_cpu[:, 2].numpy() > 0.5)

        if onset_logits is not None:
            pred_onset_idx = torch.argmax(onset_logits.float()[:, 0, :], dim=-1).cpu().numpy()
            true_pick = meta_cpu[:, 1].numpy()
            sig_mask = (meta_cpu[:, 0].numpy() < 2) & (true_pick >= 0)
            if np.any(sig_mask):
                onset_errs.extend(np.abs(pred_onset_idx[sig_mask] - true_pick[sig_mask]).tolist())

    logits_np = np.concatenate(all_logits, axis=0)
    y_true = np.concatenate(all_true, axis=0)
    is_sh = np.concatenate(all_is_sh, axis=0)

    probs = F.softmax(torch.from_numpy(logits_np), dim=-1).numpy()
    y_pred = np.argmax(probs, axis=1)

    sig_mask = y_true < 2
    p_mask = sig_mask & (~is_sh)
    sh_mask = sig_mask & is_sh
    noi_mask = y_true == 2

    def _acc(mask: np.ndarray) -> float:
        return float(np.mean(y_pred[mask] == y_true[mask])) if np.any(mask) else float("nan")

    metrics = {
        "loss": total_loss / max(1, n_batches),
        "cls_loss": total_cls / max(1, n_batches),
        "onset_loss": total_onset / max(1, n_batches),
        "overall_acc": float(np.mean(y_pred == y_true)),
        "polarity_acc": _acc(sig_mask),
        "p_polarity_acc": _acc(p_mask),
        "sh_polarity_acc": _acc(sh_mask),
        "noise_acc": _acc(noi_mask),
        "onset_mae_px": float(np.mean(onset_errs)) if onset_errs else float("nan"),
        "ece": compute_ece(y_true, probs),
    }
    return metrics, logits_np, y_true


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    torch.set_float32_matmul_precision("high")

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = None
    if device.type == "cuda" and args.amp != "none":
        amp_dtype = torch.bfloat16 if (args.amp == "bf16" and torch.cuda.is_bf16_supported()) else torch.float16
    use_scaler = amp_dtype == torch.float16

    use_gpu_aug = (args.augment_device == "gpu") or (args.augment_device == "auto" and device.type == "cuda")
    clean_mode = bool(args.no_noise_aug)
    base_aug = bool(args.base_aug) and not clean_mode
    aug_mode_str = "CLEAN" if clean_mode else ("BASE_1D" if base_aug else "FULL_SH")
    is_ms = args.render_mode == "multi_scale"
    win_pre = 400 if is_ms else 156
    win_post = 400 if is_ms else 100
    onset_len = args.img_w if is_ms else (win_pre + win_post)
    print(
        f"Device: {device} | AMP: {amp_dtype} | Backbone: {args.backbone} | Render: {args.render_mode} | "
        f"AugDevice: {'gpu' if use_gpu_aug else 'cpu'} | AugMode: {aug_mode_str} | "
        f"EMA: {args.ema_decay} | DropPath: {args.drop_path_rate} | RawNoise: {args.include_raw_noise}"
    )

    if args.val_max_samples is not None:
        val_max: int | None = args.val_max_samples
    elif args.max_samples is not None:
        val_max = min(50000, max(1000, args.max_samples // 5))
    else:
        val_max = 50000
    if use_gpu_aug:
        train_ds = RawPolarityDataset(
            h5_path=args.train_h5,
            max_samples=args.max_samples,
            min_snr=args.min_snr,
            include_noise_class=args.include_raw_noise,
        )
        val_ds = RawPolarityDataset(
            h5_path=args.val_h5,
            max_samples=val_max,
            min_snr=args.min_snr,
            include_noise_class=args.include_raw_noise,
        )
        win_kw = dict(window_pre=win_pre, window_post=win_post, onset_length=onset_len)
        if clean_mode:
            train_aug: GPUPolarityAugmentor | None = GPUPolarityAugmentor(
                training_mode=True,
                noise_class_prob=0.0,
                min_smoothing=0.0,
                max_smoothing=0.0,
                random_shift_min=-args.random_shift,
                random_shift_max=args.random_shift,
                amp_lf_max=0.0,
                amp_sig_max=0.0,
                amp_hf_max=0.0,
                sh_coda_prob=0.0,
                time_stretch_prob=0.0,
                **win_kw,
            ).to(device)
            val_aug: GPUPolarityAugmentor | None = GPUPolarityAugmentor(
                training_mode=False,
                noise_class_prob=0.0,
                min_smoothing=0.0,
                max_smoothing=0.0,
                random_shift_min=-args.random_shift,
                random_shift_max=args.random_shift,
                amp_lf_max=0.0,
                amp_sig_max=0.0,
                amp_hf_max=0.0,
                sh_coda_prob=0.0,
                time_stretch_prob=0.0,
                **win_kw,
            ).to(device)
        elif base_aug:
            train_aug = GPUPolarityAugmentor(
                training_mode=True,
                noise_class_prob=0.20,
                noise_class_pure_frac=0.50,
                noise_class_coda_frac=0.0,
                min_smoothing=0.0,
                max_smoothing=0.45,
                random_shift_min=-args.random_shift,
                random_shift_max=args.random_shift,
                amp_lf_max=0.30,
                amp_sig_max=0.10,
                amp_hf_max=0.0,
                amp_sig_destructive_min=0.50,
                amp_sig_destructive_max=1.50,
                sh_coda_prob=0.0,
                time_stretch_prob=0.0,
                pre_ring_prob=args.pre_ring_prob,
                preserve_iters=args.preserve_iters,
                taper_pct=20.0,
                **win_kw,
            ).to(device)
            val_aug = GPUPolarityAugmentor(
                training_mode=False,
                noise_class_prob=0.20,
                noise_class_pure_frac=0.50,
                noise_class_coda_frac=0.0,
                min_smoothing=0.0,
                max_smoothing=0.0,
                random_shift_min=-args.random_shift,
                random_shift_max=args.random_shift,
                amp_lf_max=0.30,
                amp_sig_max=0.0,
                amp_hf_max=0.0,
                amp_sig_destructive_min=0.40,
                amp_sig_destructive_max=1.20,
                sh_coda_prob=0.0,
                time_stretch_prob=0.0,
                pre_ring_prob=args.pre_ring_prob,
                preserve_iters=args.preserve_iters,
                taper_pct=20.0,
                **win_kw,
            ).to(device)
        else:
            train_aug = GPUPolarityAugmentor(
                training_mode=True,
                noise_class_prob=args.noise_class_prob,
                random_shift_min=-args.random_shift,
                random_shift_max=args.random_shift,
                sh_coda_prob=args.sh_coda_prob,
                sh_coda_min_ratio=args.sh_coda_min_ratio,
                sh_coda_max_ratio=args.sh_coda_max_ratio,
                time_stretch_prob=args.time_stretch_prob,
                pre_ring_prob=args.pre_ring_prob,
                preserve_iters=args.preserve_iters,
                **win_kw,
            ).to(device)
            val_aug = GPUPolarityAugmentor(
                training_mode=False,
                noise_class_prob=args.noise_class_prob,
                random_shift_min=-args.random_shift,
                random_shift_max=args.random_shift,
                amp_sig_max=0.05,
                amp_hf_max=0.0,
                amp_sig_destructive_min=0.40,
                amp_sig_destructive_max=1.20,
                sh_coda_prob=max(0.35, args.sh_coda_prob),
                sh_coda_max_ratio=0.50,
                **win_kw,
            ).to(device)
        dl_workers = min(args.num_workers, 2)
    else:
        win_kw = dict(window_pre=win_pre, window_post=win_post, onset_length=onset_len)
        train_ds = PolarityTrainDataset(
            h5_path=args.train_h5,
            max_samples=args.max_samples,
            min_snr=args.min_snr,
            include_noise_class=args.include_raw_noise,
            noise_class_prob=0.0 if clean_mode else (0.20 if base_aug else args.noise_class_prob),
            noise_class_pure_frac=0.50 if base_aug else 0.35,
            noise_class_coda_frac=0.0 if base_aug else 0.30,
            min_smoothing=0.0 if (clean_mode or base_aug) else 0.02,
            max_smoothing=0.0 if clean_mode else (0.45 if base_aug else 0.35),
            random_shift_min=-args.random_shift,
            random_shift_max=args.random_shift,
            amp_lf_max=0.0 if clean_mode else 0.30,
            amp_sig_max=0.0 if clean_mode else (0.10 if base_aug else 0.15),
            amp_hf_max=0.0 if (clean_mode or base_aug) else 0.05,
            sh_coda_prob=0.0 if (clean_mode or base_aug) else args.sh_coda_prob,
            sh_coda_min_ratio=args.sh_coda_min_ratio,
            sh_coda_max_ratio=args.sh_coda_max_ratio,
            time_stretch_prob=0.0 if (clean_mode or base_aug) else args.time_stretch_prob,
            taper_pct=20.0 if base_aug else 15.0,
            **win_kw,
        )
        val_ds = PolarityEvalDataset(
            h5_path=args.val_h5,
            max_samples=val_max,
            min_snr=args.min_snr,
            include_noise_class=args.include_raw_noise,
            noise_class_prob=0.0 if clean_mode else (0.20 if base_aug else args.noise_class_prob),
            noise_class_pure_frac=0.50 if base_aug else 0.35,
            noise_class_coda_frac=0.0 if base_aug else 0.30,
            random_shift_min=-args.random_shift,
            random_shift_max=args.random_shift,
            amp_lf_max=0.0 if clean_mode else 0.30,
            amp_sig_max=0.0 if (clean_mode or base_aug) else 0.05,
            amp_hf_max=0.0,
            sh_coda_prob=0.0 if (clean_mode or base_aug) else max(0.35, args.sh_coda_prob),
            taper_pct=20.0 if base_aug else 15.0,
            deterministic=True,
            deterministic_seed=args.seed,
            **win_kw,
        )
        train_aug = None
        val_aug = None
        dl_workers = args.num_workers
    print(f"Train samples: {len(train_ds)} | Val samples: {len(val_ds)}")

    val_bs = min(1024, args.batch_size * 2) if device.type == "cuda" else args.batch_size
    if use_gpu_aug and dl_workers == 0:
        train_loader: DataLoader | FastTensorBatchLoader = FastTensorBatchLoader(
            train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True
        )
        val_loader: DataLoader | FastTensorBatchLoader = FastTensorBatchLoader(
            val_ds, batch_size=val_bs, shuffle=False, drop_last=False
        )
    else:
        loader_kwargs = dict(
            num_workers=dl_workers,
            pin_memory=(device.type == "cuda"),
            persistent_workers=(dl_workers > 0),
        )
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, **loader_kwargs)
        val_loader = DataLoader(val_ds, batch_size=val_bs, shuffle=False, **loader_kwargs)

    model_cfg = dict(
        backbone_name=args.backbone,
        pretrained=not args.no_pretrained,
        num_classes=3,
        img_h=args.img_h,
        img_w=args.img_w,
        render_mode=args.render_mode,
        gain_mid=args.gain_mid,
        band2_mode=args.band2_mode,
        gain_micro=args.gain_micro,
        ms_band2=args.ms_band2,
        noise_floor_k=args.noise_floor_k,
        fpn_dim=args.fpn_dim,
        transformer_layers=args.transformer_layers,
        transformer_heads=args.transformer_heads,
        dropout_rate=args.dropout,
        drop_path_rate=args.drop_path_rate,
        use_onset_head=not args.no_onset_head,
    )
    raw_model = create_model(**model_cfg).to(device)
    if args.init_from:
        init_ckpt = torch.load(args.init_from, map_location="cpu", weights_only=False)
        init_sd = init_ckpt["state_dict"] if isinstance(init_ckpt, dict) and "state_dict" in init_ckpt else init_ckpt
        raw_model.load_state_dict(init_sd)
        print(f"Warm-started weights from: {args.init_from}")
    ema = ModelEMA(raw_model, decay=args.ema_decay) if args.ema_decay > 0.0 else None
    n_params = sum(p.numel() for p in raw_model.parameters())
    print(f"Model parameters: {n_params / 1e6:.2f}M")

    criterion = PolarityMultiTaskLoss(
        loss_type=args.loss_type,
        sce_alpha=args.sce_alpha,
        sce_beta=args.sce_beta,
        lambda_onset=0.0 if args.no_onset_head else args.lambda_onset,
    )

    optimizer = torch.optim.AdamW(
        [
            {"params": list(raw_model.backbone_parameters()), "lr": args.lr * args.backbone_lr_scale},
            {"params": list(raw_model.head_parameters()), "lr": args.lr},
        ],
        weight_decay=args.weight_decay,
    )
    train_model = torch.compile(raw_model) if (args.compile and device.type == "cuda") else raw_model

    steps_per_epoch = max(1, len(train_loader))
    total_steps = max(1, args.epochs * steps_per_epoch)
    warmup_steps = int(round(max(0.0, args.warmup_epochs) * steps_per_epoch))

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return 0.05 + 0.95 * float(step + 1) / float(warmup_steps)
        denom = max(1, total_steps - warmup_steps)
        prog = min(1.0, float(max(0, step - warmup_steps)) / float(denom))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    history_path = out_dir / "history.csv"
    with open(history_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "epoch", "train_loss", "val_loss", "val_polarity_acc", "val_p_acc",
            "val_sh_acc", "val_noise_acc", "val_onset_mae_px", "val_ece", "lr_head", "elapsed_s",
        ])

    best_score = -1.0
    best_epoch = -1
    no_improve = 0
    best_ckpt_path = out_dir / "best_model.pt"

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_model.train()
        running_loss = 0.0
        n_steps = 0

        for batch in train_loader:
            if train_aug is not None:
                x_raw, y_raw = batch
                x, label_soft, onset_target, _ = train_aug(
                    x_raw.to(device, non_blocking=True),
                    y_raw.to(device, non_blocking=True),
                )
            else:
                x, label_soft, onset_target, _ = batch
                x = x.to(device, non_blocking=True)
                label_soft = label_soft.to(device, non_blocking=True)
                onset_target = onset_target.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            use_amp = amp_dtype is not None and device.type == "cuda"
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                class_logits, onset_logits = train_model(x)
                losses = criterion(class_logits, onset_logits, label_soft, onset_target)
                loss = losses["loss"]

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
                optimizer.step()

            if ema is not None:
                ema.update(raw_model)
            scheduler.step()

            running_loss += float(loss.item())
            n_steps += 1
            if steps_per_epoch >= 400 and n_steps % max(1, steps_per_epoch // 4) == 0 and n_steps < steps_per_epoch:
                pct = int(round(100.0 * n_steps / steps_per_epoch))
                print(
                    f"  [Ep {epoch:02d} | {pct:2d}% | {n_steps}/{steps_per_epoch} | "
                    f"tr_loss={running_loss / n_steps:.4f} | {time.time() - t0:.1f}s]",
                    flush=True,
                )

        train_loss = running_loss / max(1, n_steps)
        eval_model = ema.module if ema is not None else raw_model
        val_m, val_logits, val_true = evaluate_loader(
            eval_model, val_loader, criterion, device, amp_dtype, val_aug=val_aug, val_seed=args.seed
        )
        elapsed = time.time() - t0
        lr_head = optimizer.param_groups[1]["lr"]

        print(
            f"Epoch {epoch:02d}/{args.epochs} ({elapsed:.1f}s) | "
            f"tr_loss={train_loss:.4f} val_loss={val_m['loss']:.4f} | "
            f"pol={val_m['polarity_acc']:.4f} (P={val_m['p_polarity_acc']:.4f}, SH={val_m['sh_polarity_acc']:.4f}) | "
            f"noi={val_m['noise_acc']:.4f} | onset_mae={val_m['onset_mae_px']:.2f}px | ece={val_m['ece']:.4f}"
        )

        with open(history_path, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                epoch, f"{train_loss:.5f}", f"{val_m['loss']:.5f}",
                f"{val_m['polarity_acc']:.5f}", f"{val_m['p_polarity_acc']:.5f}",
                f"{val_m['sh_polarity_acc']:.5f}", f"{val_m['noise_acc']:.5f}",
                f"{val_m['onset_mae_px']:.3f}", f"{val_m['ece']:.5f}",
                f"{lr_head:.6e}", f"{elapsed:.2f}",
            ])

        # Monitor combined polarity + SH accuracy (balanced across standard P and SH-coda)
        score = val_m["polarity_acc"]
        if score > best_score:
            best_score = score
            best_epoch = epoch
            no_improve = 0
            cal_temp = fit_temperature(val_logits, val_true)
            cal_probs = F.softmax(torch.from_numpy(val_logits) / cal_temp, dim=-1).numpy()
            val_m["calibrated_temperature"] = cal_temp
            val_m["calibrated_ece"] = compute_ece(val_true, cal_probs)

            torch.save(
                {
                    "model_config": model_cfg,
                    "state_dict": eval_model.state_dict(),
                    "temperature": cal_temp,
                    "epoch": epoch,
                    "val_metrics": val_m,
                    "train_args": vars(args),
                },
                best_ckpt_path,
            )
            print(f"  -> Saved best checkpoint (pol={best_score:.4f}, T={cal_temp:.3f}, cal_ECE={val_m['calibrated_ece']:.4f})")
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"Early stopping at epoch {epoch} (best epoch {best_epoch}, pol={best_score:.4f})")
                break

    with open(out_dir / "summary.json", "w") as f:
        json.dump({"best_epoch": best_epoch, "best_val_polarity_acc": best_score, "checkpoint": str(best_ckpt_path)}, f, indent=2)
    print(f"Training complete. Best checkpoint: {best_ckpt_path}")


if __name__ == "__main__":
    main()
