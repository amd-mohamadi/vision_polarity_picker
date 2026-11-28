"""Render a visual preview of the 3-band variable-area RGB wiggle images.

Generates a 2x2 grid showing what ConvNeXtV2 sees for:
1. Impulsive Up P-wave
2. Weak emergent Down P-wave (large later coda)
3. SH-wave (Up) arriving on top of pre-pick P-wave coda
4. Coda-only hard-negative Noise
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from VisionPolarityPicker.render import MultiGainWiggleRenderer, render_polarity_wiggle_uint8


def _make_synthetic_examples(L: int = 256, pick: int = 156, seed: int = 7) -> list[tuple[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    t = np.arange(L, dtype=np.float32)

    def _ricker_causal(onset: int, sign: float, f_cyc: float, decay: float, amp: float = 1.0) -> np.ndarray:
        wf = np.zeros(L, dtype=np.float32)
        m = t >= onset
        dt = t[m] - onset
        wf[m] = sign * amp * np.exp(-dt / decay) * np.sin(2.0 * np.pi * dt / f_cyc)
        return wf

    # 1. Impulsive Up P-wave
    wf_up = _ricker_causal(pick, +1.0, 14.0, 22.0, 1.0) + 0.03 * rng.standard_normal(L).astype(np.float32)

    # 2. Weak emergent Down first break followed by 8x larger coda
    wf_weak_dn = (
        _ricker_causal(pick, -1.0, 16.0, 18.0, 0.14)
        + _ricker_causal(pick + 28, +1.0, 18.0, 35.0, 1.0)
        + 0.015 * rng.standard_normal(L).astype(np.float32)
    )

    # 3. SH-wave (Up) riding on pre-pick P-wave coda starting 80 samples earlier
    p_coda = np.zeros(L, dtype=np.float32)
    t_p = pick - 80
    m = t >= t_p
    dt = t[m] - t_p
    raw_coda = rng.standard_normal(int(m.sum())).astype(np.float32)
    # Smooth random oscillations via simple moving average for realistic seismic coda look
    kernel = np.hanning(7).astype(np.float32)
    kernel /= kernel.sum()
    raw_coda = np.convolve(raw_coda, kernel, mode="same")
    env = np.clip(dt / 12.0, 0.0, 1.0) * np.exp(-dt / 85.0)
    p_coda[m] = 0.35 * raw_coda * env / (np.std(raw_coda) + 1e-6)
    wf_sh_up = p_coda + _ricker_causal(pick, +1.0, 18.0, 30.0, 1.0)

    # 4. Coda-only hard-negative Noise
    noise = np.convolve(rng.standard_normal(L).astype(np.float32), kernel, mode="same")
    wf_coda_noise = noise * np.exp(-t / 180.0)

    return [
        ("Impulsive Up (P)", wf_up),
        ("Weak Emergent Down + Large Coda (P)", wf_weak_dn),
        ("SH-Wave (Up) Riding on Pre-Pick P-Coda", wf_sh_up),
        ("Coda-Only Hard Negative (Noise)", wf_coda_noise),
    ]


def main() -> None:
    p = argparse.ArgumentParser(description="Preview 3-band variable-area RGB wiggle images")
    p.add_argument("--output", type=str, default="outputs/wiggle_preview.png")
    p.add_argument("--band2-mode", type=str, default="causal_diff", choices=["causal_diff", "high_gain", "local_norm"])
    args = p.parse_args()

    renderer = MultiGainWiggleRenderer(img_h=192, img_w=256, gain_mid=5.0, band2_mode=args.band2_mode)
    examples = _make_synthetic_examples()

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    for ax, (title, wf) in zip(axes.flat, examples):
        img = render_polarity_wiggle_uint8(wf, renderer=renderer)
        ax.imshow(img, aspect="auto")
        ax.axvline(156, color="#111111", linestyle="--", linewidth=1.0, alpha=0.75)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_yticks([32, 96, 160])
        ax.set_yticklabels(["1x", "5x", args.band2_mode], fontsize=9)
        ax.set_xlabel("Sample (pick at 156)")

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Saved wiggle preview to {out}")


if __name__ == "__main__":
    main()
