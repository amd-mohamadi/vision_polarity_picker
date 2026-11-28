"""Visualization utilities for VisionPolarityPicker.

Includes 3-panel diagnostic plots (rendered 3-band variable-area RGB wiggle image,
waveform + predicted onset curve, and CLS->time attention + UQ summary), normalized
confusion matrices, and probability calibration (reliability) diagrams.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix

from VisionPolarityPicker.dataset import CLASS_NAMES
from VisionPolarityPicker.render import MultiGainWiggleRenderer, render_polarity_wiggle_uint8


def plot_wiggle_and_prediction(
    wf: np.ndarray,
    *,
    renderer: MultiGainWiggleRenderer | None = None,
    true_label: int | None = None,
    pred_label: int | None = None,
    probs: np.ndarray | None = None,
    pick_idx: float | None = None,
    onset_prob: np.ndarray | None = None,
    cls_attention: np.ndarray | None = None,
    uq_info: dict | None = None,
    title_prefix: str = "",
    save_path: str | Path | None = None,
):
    """Plot the 3-band RGB wiggle image, 1D trace + onset curve, and CLS attention."""
    wf_1d = np.asarray(wf, dtype=np.float32).reshape(-1)
    L = len(wf_1d)
    wiggle_u8 = render_polarity_wiggle_uint8(wf_1d, renderer=renderer)

    fig = plt.figure(figsize=(10, 6.2), constrained_layout=True)
    gs = gridspec.GridSpec(3, 1, height_ratios=[2.2, 1.3, 0.9], hspace=0.12, figure=fig)
    ax_img = fig.add_subplot(gs[0, 0])
    ax_wf = fig.add_subplot(gs[1, 0], sharex=ax_img)
    ax_att = fig.add_subplot(gs[2, 0], sharex=ax_img)

    # Panel 1: 3-band variable-area RGB wiggle image (exactly what ConvNeXtV2 sees)
    ax_img.imshow(wiggle_u8, aspect="auto", extent=[0, L - 1, wiggle_u8.shape[0], 0])
    band_h = wiggle_u8.shape[0] / 3.0
    band_labels = ["Band 0: 1x", "Band 1: High-Gain", "Band 2: Causal d/dt"]
    for b, lbl in enumerate(band_labels):
        ax_img.text(
            4,
            b * band_h + 11,
            lbl,
            fontsize=8,
            color="#222222",
            bbox=dict(facecolor="white", alpha=0.75, edgecolor="none", pad=1.5),
        )
    if pick_idx is not None and pick_idx >= 0:
        ax_img.axvline(pick_idx, color="#1a1a1a", linestyle="--", linewidth=1.0, alpha=0.75)
    ax_img.set_yticks([])
    plt.setp(ax_img.get_xticklabels(), visible=False)

    # Build title
    parts = [title_prefix] if title_prefix else []
    if true_label is not None and 0 <= true_label < len(CLASS_NAMES):
        parts.append(f"True={CLASS_NAMES[true_label]}")
    if pred_label is not None and 0 <= pred_label < len(CLASS_NAMES):
        p_txt = f"Pred={CLASS_NAMES[pred_label]}"
        if probs is not None:
            p_txt += f" ({probs[pred_label]:.1%})"
        parts.append(p_txt)
    if uq_info is not None and uq_info.get("s_median") is not None:
        parts.append(f"s={uq_info['s_median']:+.2f}±{uq_info['s_iqr']:.2f}")
    title_color = "#1f6f3f" if (true_label is not None and pred_label == true_label) else (
        "#b22222" if (true_label is not None and pred_label is not None) else "#111111"
    )
    ax_img.set_title(" | ".join(parts), fontsize=11, fontweight="bold", color=title_color)

    # Panel 2: Raw 1D waveform + auxiliary predicted onset Gaussian
    x_axis = np.arange(L)
    ax_wf.axhline(0.0, color="#cccccc", linewidth=0.8)
    ax_wf.plot(x_axis, wf_1d, color="#111111", linewidth=1.2, label="Waveform")
    if pick_idx is not None and pick_idx >= 0:
        ax_wf.axvline(pick_idx, color="#1b4f9c", linestyle="--", linewidth=1.1, label="True Pick")
    if onset_prob is not None:
        ax_wf_r = ax_wf.twinx()
        ax_wf_r.plot(x_axis, onset_prob, color="#d95f02", linewidth=1.2, alpha=0.85, label="Onset Prob")
        ax_wf_r.set_ylim(0.0, 1.05)
        ax_wf_r.set_ylabel("Onset", fontsize=9, color="#d95f02")
        ax_wf_r.tick_params(axis="y", labelcolor="#d95f02", labelsize=8)
    ax_wf.set_ylabel("Amp", fontsize=9)
    ax_wf.legend(loc="upper left", fontsize=8)
    plt.setp(ax_wf.get_xticklabels(), visible=False)

    # Panel 3: CLS -> time attention
    if cls_attention is not None:
        ax_att.plot(x_axis, cls_attention, color="#4a4a4a", linewidth=1.2)
        ax_att.fill_between(x_axis, cls_attention, color="#a8a8a8", alpha=0.7)
    ax_att.set_xlim(0, L - 1)
    ax_att.set_ylim(0.0, 1.05)
    ax_att.set_ylabel("CLS Attn", fontsize=9)
    ax_att.set_xlabel("Sample (200 Hz upsampled)", fontsize=10)
    ax_att.set_yticks([])

    if save_path is not None:
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
        plt.close(fig)
    return fig


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    save_path: str | Path,
    title: str = "Confusion Matrix (Normalized)",
    classes: tuple[str, ...] = CLASS_NAMES,
) -> np.ndarray:
    """Save a row-normalized confusion matrix heatmap with counts and percentages."""
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    cm_norm = cm.astype(np.float64) / row_sums

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes)
    ax.set_yticklabels(classes)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)

    for i in range(len(classes)):
        for j in range(len(classes)):
            val = cm_norm[i, j]
            color = "white" if val > 0.55 else "black"
            ax.text(j, i, f"{val:.2%}\n({cm[i, j]})", ha="center", va="center", color=color, fontsize=9)

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    return cm


def plot_reliability_diagram(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    save_path: str | Path,
    n_bins: int = 12,
    title: str = "Reliability Diagram",
) -> None:
    """Save a calibration reliability diagram comparing predicted confidence vs. empirical accuracy."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_probs = np.asarray(y_probs, dtype=np.float64)
    conf = np.max(y_probs, axis=1)
    pred = np.argmax(y_probs, axis=1)
    correct = (pred == y_true).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    centers, accs, counts = [], [], []
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (conf >= lo) & (conf <= hi if i == n_bins - 1 else conf < hi)
        cnt = int(np.sum(mask))
        centers.append(0.5 * (lo + hi))
        accs.append(float(np.mean(correct[mask])) if cnt > 0 else np.nan)
        counts.append(cnt)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6, 6), gridspec_kw={"height_ratios": [3, 1]}, sharex=True)
    ax1.plot([0, 1], [0, 1], "k--", linewidth=1.0, label="Perfect calibration")
    valid = [i for i, a in enumerate(accs) if not np.isnan(a)]
    ax1.bar(
        [centers[i] for i in valid],
        [accs[i] for i in valid],
        width=0.85 / n_bins,
        alpha=0.75,
        color="#3b7dd8",
        edgecolor="#1b4f9c",
        label="Empirical accuracy",
    )
    ax1.set_ylabel("Accuracy")
    ax1.set_ylim(0, 1.02)
    ax1.set_title(title)
    ax1.legend(loc="upper left")

    ax2.bar(centers, counts, width=0.85 / n_bins, color="#888888", alpha=0.8)
    ax2.set_ylabel("Count")
    ax2.set_xlabel("Predicted Confidence")
    ax2.set_xlim(0, 1)

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
