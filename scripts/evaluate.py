"""Evaluate VisionPolarityPicker on standard P-wave and SH-coda benchmarks.

Outputs:
- Standard P-wave test metrics + confusion matrix + reliability diagram.
- Dedicated SH-coda stress test metrics + confusion matrix (pre-pick P-wave coda).
- Suspected catalog label errors CSV (high-confidence Up<->Down disagreements).
- Sample 3-panel diagnostic plots (3-band RGB wiggle image, onset curve, CLS attention, MC-UQ).
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader

from VisionPolarityPicker.dataset import CLASS_NAMES, PolarityEvalDataset
from VisionPolarityPicker.losses import find_suspected_label_errors
from VisionPolarityPicker.model import create_model
from VisionPolarityPicker.uq import compute_ece, fit_temperature, mc_dropout_predict
from VisionPolarityPicker.viz import (
    plot_confusion_matrix,
    plot_reliability_diagram,
    plot_wiggle_and_prediction,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate VisionPolarityPicker")
    p.add_argument("--checkpoint", type=str, required=True, help="Path to best_model.pt")
    p.add_argument("--test-h5", type=str, required=True, help="Path to test.hdf5")
    p.add_argument("--output-dir", type=str, default="outputs/eval")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--max-samples", type=int, default=None)
    p.add_argument("--random-shift", type=int, default=0, help="Pick jitter range during test (+/- samples)")
    p.add_argument("--amp-sig-max", type=float, default=0.05, help="Signal-band noise level during test")
    p.add_argument("--no-noise-aug", action="store_true", help="Evaluate on clean waveforms (zero synthetic noise)")
    p.add_argument("--base-aug", action="store_true", help="Match baseline 1D ResNet+Transformer Ross eval augmentation exactly (amp_sig=0, pure/destructive 50/50, taper=20%)")
    p.add_argument("--include-raw-noise", action="store_true", help="Include native Y==2 Noise traces from HDF5")
    p.add_argument("--calibrate", action="store_true", help="Re-fit temperature on test logits for diagnostics")
    p.add_argument("--num-viz", type=int, default=20, help="Number of samples to visualize with MC-Dropout UQ")
    p.add_argument("--mc-iters", type=int, default=60, help="MC-Dropout passes per visualized sample")
    p.add_argument("--label-error-conf", type=float, default=0.90, help="Confidence threshold to flag catalog label noise")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


@torch.no_grad()
def run_split_eval(
    model: torch.nn.Module,
    dataset: PolarityEvalDataset,
    device: torch.device,
    temperature: float,
    batch_size: int,
    num_workers: int,
) -> dict:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    model.eval()

    logits_all, true_all, pick_all, onset_pred_all = [], [], [], []
    for x, _, _, meta in loader:
        x = x.to(device)
        class_logits, onset_logits = model(x)
        logits_all.append(class_logits.float().cpu().numpy())
        true_all.append(meta[:, 0].long().numpy())
        pick_all.append(meta[:, 1].numpy())
        if onset_logits is not None:
            onset_pred_all.append(torch.argmax(onset_logits.float()[:, 0, :], dim=-1).cpu().numpy())

    logits = np.concatenate(logits_all, axis=0)
    y_true = np.concatenate(true_all, axis=0)
    picks = np.concatenate(pick_all, axis=0)
    probs = F.softmax(torch.from_numpy(logits) / float(temperature), dim=-1).numpy()
    y_pred = np.argmax(probs, axis=1)

    sig_mask = y_true < 2
    noi_mask = y_true == 2
    onset_mae = float("nan")
    if onset_pred_all:
        onset_pred = np.concatenate(onset_pred_all, axis=0)
        valid = sig_mask & (picks >= 0)
        if np.any(valid):
            onset_mae = float(np.mean(np.abs(onset_pred[valid] - picks[valid])))

    return {
        "logits": logits,
        "probs": probs,
        "y_true": y_true,
        "y_pred": y_pred,
        "overall_acc": float(np.mean(y_pred == y_true)),
        "polarity_acc": float(np.mean(y_pred[sig_mask] == y_true[sig_mask])) if np.any(sig_mask) else float("nan"),
        "noise_acc": float(np.mean(y_pred[noi_mask] == y_true[noi_mask])) if np.any(noi_mask) else float("nan"),
        "onset_mae_px": onset_mae,
        "ece": compute_ece(y_true, probs),
    }


def main() -> None:
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model_cfg = dict(ckpt["model_config"])
    model_cfg["pretrained"] = False  # weights come from checkpoint
    model = create_model(**model_cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()

    temperature = float(ckpt.get("temperature", 1.0))
    print(f"Loaded {args.checkpoint} (backbone={model_cfg['backbone_name']}, T={temperature:.3f})")

    # 1. Standard P-wave test benchmark (sh_coda_prob=0.0)
    clean_eval = bool(args.no_noise_aug)
    base_eval = bool(args.base_aug) and not clean_eval
    is_ms = model_cfg.get("render_mode", "multi_gain") == "multi_scale"
    win_kw = dict(window_pre=400, window_post=400, onset_length=int(model_cfg.get("img_w", 256))) if is_ms else {}
    ds_p = PolarityEvalDataset(
        h5_path=args.test_h5,
        max_samples=args.max_samples,
        include_noise_class=args.include_raw_noise,
        noise_class_prob=0.0 if clean_eval else 0.20,
        noise_class_pure_frac=0.50 if base_eval else 0.35,
        noise_class_coda_frac=0.0 if base_eval else 0.30,
        random_shift_min=-args.random_shift,
        random_shift_max=args.random_shift,
        amp_lf_max=0.0 if clean_eval else 0.30,
        amp_sig_max=0.0 if (clean_eval or base_eval) else args.amp_sig_max,
        amp_hf_max=0.0,
        sh_coda_prob=0.0,
        taper_pct=20.0 if base_eval else 15.0,
        deterministic=True,
        deterministic_seed=args.seed,
        **win_kw,
    )
    res_p = run_split_eval(model, ds_p, device, temperature, args.batch_size, args.num_workers)

    if args.calibrate:
        temperature = fit_temperature(res_p["logits"], res_p["y_true"])
        res_p["probs"] = F.softmax(torch.from_numpy(res_p["logits"]) / temperature, dim=-1).numpy()
        res_p["ece"] = compute_ece(res_p["y_true"], res_p["probs"])
        print(f"Refitted calibration temperature: T={temperature:.3f} (ECE={res_p['ece']:.4f})")

    print("\n=== Standard P-Wave Benchmark (no pre-pick coda) ===")
    print(f"Overall={res_p['overall_acc']:.4f} | Polarity={res_p['polarity_acc']:.4f} | Noise={res_p['noise_acc']:.4f} | OnsetMAE={res_p['onset_mae_px']:.2f}px | ECE={res_p['ece']:.4f}")
    print(classification_report(res_p["y_true"], res_p["y_pred"], target_names=list(CLASS_NAMES), digits=4, zero_division=0))
    plot_confusion_matrix(res_p["y_true"], res_p["y_pred"], out_dir / "confusion_matrix_standard_p.png", title="Standard P-Wave Confusion Matrix")
    plot_reliability_diagram(res_p["y_true"], res_p["probs"], out_dir / "reliability_standard_p.png", title=f"Calibration (T={temperature:.2f}, ECE={res_p['ece']:.4f})")

    # 2. Dedicated SH-coda stress test benchmark (sh_coda_prob=1.0)
    ds_sh = PolarityEvalDataset(
        h5_path=args.test_h5,
        max_samples=args.max_samples,
        noise_class_prob=0.20,
        random_shift_min=-args.random_shift,
        random_shift_max=args.random_shift,
        amp_sig_max=args.amp_sig_max,
        sh_coda_prob=1.0,
        deterministic=True,
        deterministic_seed=args.seed + 1000,
        **win_kw,
    )
    res_sh = run_split_eval(model, ds_sh, device, temperature, args.batch_size, args.num_workers)
    print("\n=== SH-Coda Stress Benchmark (pre-pick P-wave coda on 100% of signals) ===")
    print(f"Overall={res_sh['overall_acc']:.4f} | SH-Polarity={res_sh['polarity_acc']:.4f} | Noise={res_sh['noise_acc']:.4f} | OnsetMAE={res_sh['onset_mae_px']:.2f}px | ECE={res_sh['ece']:.4f}")
    print(classification_report(res_sh["y_true"], res_sh["y_pred"], target_names=list(CLASS_NAMES), digits=4, zero_division=0))
    plot_confusion_matrix(res_sh["y_true"], res_sh["y_pred"], out_dir / "confusion_matrix_sh_coda.png", title="SH-Coda Stress Test Confusion Matrix")

    # 3. Audit suspected catalog label errors (high-confidence Up<->Down flips)
    suspected = find_suspected_label_errors(
        res_p["y_true"], res_p["probs"], conf_threshold=args.label_error_conf, only_polarity_flips=True
    )
    csv_path = out_dir / "suspected_label_errors.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["index", "catalog_label", "pred_label", "pred_conf", "catalog_prob"])
        for row in suspected:
            w.writerow([
                row["index"],
                CLASS_NAMES[row["catalog_label"]],
                CLASS_NAMES[row["pred_label"]],
                f"{row['pred_conf']:.4f}",
                f"{row['catalog_prob']:.4f}",
            ])
    print(f"\nFlagged {len(suspected)} high-confidence (>={args.label_error_conf:.0%}) Up<->Down disagreements -> {csv_path}")

    # 4. Visualize sample predictions (half standard P, half SH-coda) with MC-Dropout UQ
    viz_dir = out_dir / "samples"
    n_each = max(0, args.num_viz // 2)
    for tag, ds in [("stdP", ds_p), ("SHcoda", ds_sh)]:
        for i in range(min(n_each, len(ds))):
            x, _, _, meta = ds[i]
            uq = mc_dropout_predict(model, x.unsqueeze(0), temperature=temperature, mc_iters=args.mc_iters)
            true_cls = int(meta[0].item())
            pick_idx = float(meta[1].item())
            plot_wiggle_and_prediction(
                x[0].numpy(),
                renderer=model.renderer,
                true_label=true_cls,
                pred_label=uq["pred_class"],
                probs=uq["median_probs"],
                pick_idx=pick_idx if pick_idx >= 0 else None,
                onset_prob=uq["onset_prob"],
                cls_attention=uq["cls_attention"],
                uq_info=uq,
                title_prefix=f"{tag} #{i}",
                save_path=viz_dir / f"{tag}_{i:04d}_{CLASS_NAMES[true_cls]}_{uq['pred_label']}.png",
            )

    summary = {
        "temperature": temperature,
        "standard_p": {k: res_p[k] for k in ("overall_acc", "polarity_acc", "noise_acc", "onset_mae_px", "ece")},
        "sh_coda": {k: res_sh[k] for k in ("overall_acc", "polarity_acc", "noise_acc", "onset_mae_px", "ece")},
        "suspected_catalog_label_errors": len(suspected),
    }
    with open(out_dir / "eval_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Evaluation artifacts saved to {out_dir}")


if __name__ == "__main__":
    main()
