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
    p.add_argument("--band2-mode", type=str, default="causal_diff", choices=["causal_diff", "high_gain", "local_norm"])
    p.add_argument("--gain-mid", type=float, default=5.0)
    p.add_argument("--img-h", type=int, default=192)
    p.add_argument("--img-w", type=int, default=256)
    p.add_argument("--fpn-dim", type=int, default=128)
    p.add_argument("--transformer-layers", type=int, default=2)
    p.add_argument("--transformer-heads", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.25)
    p.add_argument("--no-onset-head", action="store_true")

    # Loss & noisy-label robustness
    p.add_argument("--loss-type", type=str, default="sce", choices=["sce", "gce", "kl"])
    p.add_argument("--sce-alpha", type=float, default=1.0)
    p.add_argument("--sce-beta", type=float, default=0.5)
    p.add_argument("--lambda-onset", type=float, default=0.5)

    # Augmentation & SH-coda controls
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
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--warmup-epochs", type=int, default=2)
    p.add_argument("--patience", type=int, default=7)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--amp", type=str, default="bf16", choices=["bf16", "fp16", "none"])
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate_loader(
    model: torch.nn.Module,
    loader: DataLoader,
    criterion: PolarityMultiTaskLoss,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    model.eval()
    use_amp = amp_dtype is not None and device.type == "cuda"

    total_loss = 0.0
    total_cls = 0.0
    total_onset = 0.0
    n_batches = 0

    all_logits = []
    all_true = []
    all_is_sh = []
    onset_errs = []

    for x, label_soft, onset_target, meta in loader:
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
        all_true.append(meta[:, 0].long().numpy())
        all_is_sh.append(meta[:, 2].numpy() > 0.5)

        if onset_logits is not None:
            pred_onset_idx = torch.argmax(onset_logits.float()[:, 0, :], dim=-1).cpu().numpy()
            true_pick = meta[:, 1].numpy()
            sig_mask = (meta[:, 0].numpy() < 2) & (true_pick >= 0)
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

    print(f"Device: {device} | AMP: {amp_dtype} | Backbone: {args.backbone}")

    train_ds = PolarityTrainDataset(
        h5_path=args.train_h5,
        max_samples=args.max_samples,
        noise_class_prob=args.noise_class_prob,
        random_shift_min=-args.random_shift,
        random_shift_max=args.random_shift,
        sh_coda_prob=args.sh_coda_prob,
        sh_coda_min_ratio=args.sh_coda_min_ratio,
        sh_coda_max_ratio=args.sh_coda_max_ratio,
        time_stretch_prob=args.time_stretch_prob,
    )
    val_ds = PolarityEvalDataset(
        h5_path=args.val_h5,
        max_samples=(args.max_samples // 5) if args.max_samples else None,
        noise_class_prob=args.noise_class_prob,
        random_shift_min=-args.random_shift,
        random_shift_max=args.random_shift,
        sh_coda_prob=max(0.35, args.sh_coda_prob),
        deterministic=True,
        deterministic_seed=args.seed,
    )
    print(f"Train samples: {len(train_ds)} | Val samples: {len(val_ds)}")

    loader_kwargs = dict(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(args.num_workers > 0),
    )
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)

    model_cfg = dict(
        backbone_name=args.backbone,
        pretrained=not args.no_pretrained,
        num_classes=3,
        img_h=args.img_h,
        img_w=args.img_w,
        gain_mid=args.gain_mid,
        band2_mode=args.band2_mode,
        fpn_dim=args.fpn_dim,
        transformer_layers=args.transformer_layers,
        transformer_heads=args.transformer_heads,
        dropout_rate=args.dropout,
        use_onset_head=not args.no_onset_head,
    )
    model = create_model(**model_cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params / 1e6:.2f}M")

    criterion = PolarityMultiTaskLoss(
        loss_type=args.loss_type,
        sce_alpha=args.sce_alpha,
        sce_beta=args.sce_beta,
        lambda_onset=0.0 if args.no_onset_head else args.lambda_onset,
    )

    optimizer = torch.optim.AdamW(
        [
            {"params": list(model.backbone_parameters()), "lr": args.lr * args.backbone_lr_scale},
            {"params": list(model.head_parameters()), "lr": args.lr},
        ],
        weight_decay=args.weight_decay,
    )

    def lr_lambda(epoch: int) -> float:
        if epoch < args.warmup_epochs:
            return float(epoch + 1) / float(max(1, args.warmup_epochs))
        prog = (epoch - args.warmup_epochs) / float(max(1, args.epochs - args.warmup_epochs))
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
        model.train()
        running_loss = 0.0
        n_steps = 0

        for x, label_soft, onset_target, _ in train_loader:
            x = x.to(device, non_blocking=True)
            label_soft = label_soft.to(device, non_blocking=True)
            onset_target = onset_target.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            use_amp = amp_dtype is not None and device.type == "cuda"
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                class_logits, onset_logits = model(x)
                losses = criterion(class_logits, onset_logits, label_soft, onset_target)
                loss = losses["loss"]

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            running_loss += float(loss.item())
            n_steps += 1

        scheduler.step()
        train_loss = running_loss / max(1, n_steps)
        val_m, val_logits, val_true = evaluate_loader(model, val_loader, criterion, device, amp_dtype)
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
                    "state_dict": model.state_dict(),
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
