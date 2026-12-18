"""Uncertainty quantification (PoViT-UQ MC-Dropout), temperature calibration, and inference.

Provides:
- ``mc_dropout_predict``: Monte Carlo Dropout inference returning class medians, IQRs,
  signed polarity score ``s = P(Up) - P(Down)`` with ``s_median`` / ``s_iqr``, onset peak
  prediction, and ``CLS -> time`` attention map.
- ``fit_temperature`` & ``compute_ece``: Post-hoc temperature scaling for well-calibrated
  probabilities feeding into Bayesian focal mechanism inversions (e.g., Utah FORGE).
- ``PolarityPredictor``: High-level inference wrapper supporting arbitrary sampling rates
  (e.g., 100 Hz regional or 2000 Hz borehole microseismic) with strictly causal optional
  filtering (never zero-phase ``filtfilt``) so first-motion polarity is never pre-rung.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import butter, sosfilt, windows

from VisionPolarityPicker.dataset import CLASS_NAMES


def enable_mc_dropout(model: nn.Module) -> None:
    """Put model in eval mode while enabling ``nn.Dropout`` layers for MC sampling."""
    model.eval()
    for m in model.modules():
        if isinstance(m, (nn.Dropout, nn.Dropout1d, nn.Dropout2d)):
            m.train()


def extract_cls_attention(
    model: nn.Module,
    target_len: int | None = None,
    scale_idx: int = 1,
) -> np.ndarray | None:
    """Extract normalized ``CLS -> time`` attention curve from the last Transformer layer.

    When ``model.render_mode == 'multi_scale'``, slices out the requested perspective band
    (``0=Macro, 1=Medium, 2=Micro``) so the attention aligns cleanly with that scale's time axis.
    """
    attns = getattr(model, "last_attention_weights", None)
    if not attns:
        return None
    last = attns[-1].detach().float().cpu()  # (B, H, T+1, T+1)
    if last.ndim != 4 or last.shape[0] < 1:
        return None
    avg_attn = last[0].mean(dim=0)  # (T+1, T+1)
    if avg_attn.shape[0] <= 1:
        return None
    scores = avg_attn[0, 1:]  # CLS -> time tokens
    if getattr(model, "render_mode", "multi_gain") == "multi_scale":
        n_bands = int(getattr(model, "n_bands", 3))
        if n_bands > 0 and scores.numel() % n_bands == 0:
            t_band = scores.numel() // n_bands
            b = max(0, min(int(scale_idx), n_bands - 1))
            scores = scores[b * t_band : (b + 1) * t_band]
    mn, mx = float(scores.min().item()), float(scores.max().item())
    if mx > mn:
        scores = (scores - mn) / (mx - mn)
    else:
        scores = torch.zeros_like(scores)
    arr = scores.numpy().astype(np.float32)
    if target_len is not None and len(arr) != target_len:
        x_old = np.linspace(0.0, 1.0, len(arr))
        x_new = np.linspace(0.0, 1.0, int(target_len))
        arr = np.interp(x_new, x_old, arr).astype(np.float32)
    return arr


@torch.no_grad()
def mc_dropout_predict(
    model: nn.Module,
    sig: torch.Tensor,
    *,
    temperature: float = 1.0,
    mc_iters: int = 100,
    chunk_size: int = 25,
    amp_dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    """Run Monte Carlo Dropout UQ on a single waveform ``(1, 1, L)`` (or ``(1, L)``)."""
    if sig.ndim == 2:
        sig = sig.unsqueeze(1)
    if sig.shape[0] != 1:
        raise ValueError(f"mc_dropout_predict expects batch size 1, got {tuple(sig.shape)}")

    device = next(model.parameters()).device
    sig = sig.to(device)
    L = int(sig.shape[-1])

    # 1. Deterministic pass for clean attention & onset prediction
    model.eval()
    use_amp = amp_dtype is not None and device.type == "cuda"
    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        det_logits, det_onset = model(sig)
    det_probs = F.softmax(det_logits.float() / float(temperature), dim=-1)[0]
    cls_attn = extract_cls_attention(model, target_len=L)

    onset_prob_np: np.ndarray | None = None
    onset_idx: int | None = None
    if det_onset is not None:
        onset_prob = torch.sigmoid(det_onset.float())[0, 0].cpu().numpy()
        onset_prob_np = onset_prob.astype(np.float32)
        onset_idx = int(np.argmax(onset_prob_np))

    # 2. MC Dropout passes (fast when backbone is cached? Note: here we run full model
    #    in chunks so any dropout in head/Transformer is sampled cleanly).
    enable_mc_dropout(model)
    probs_parts = []
    for start in range(0, int(mc_iters), int(chunk_size)):
        n = min(int(chunk_size), int(mc_iters) - start)
        rep = sig.expand(n, -1, -1)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            logits, _ = model(rep)
        probs_parts.append(F.softmax(logits.float() / float(temperature), dim=-1))

    model.eval()
    probs_mc = torch.cat(probs_parts, dim=0)  # (T, C)
    p_med = probs_mc.median(dim=0).values
    p25 = torch.quantile(probs_mc, 0.25, dim=0)
    p75 = torch.quantile(probs_mc, 0.75, dim=0)
    p_iqr = p75 - p25

    pred_class = int(torch.argmax(p_med).item())
    pred_prob = float(p_med[pred_class].item())
    pred_iqr = float(p_iqr[pred_class].item())

    s_mc = probs_mc[:, 0] - probs_mc[:, 1]
    s_median = float(torch.median(s_mc).item())
    s_iqr = float((torch.quantile(s_mc, 0.75) - torch.quantile(s_mc, 0.25)).item())

    return {
        "pred_class": pred_class,
        "pred_label": CLASS_NAMES[pred_class] if pred_class < len(CLASS_NAMES) else str(pred_class),
        "pred_prob": pred_prob,
        "pred_iqr": pred_iqr,
        "median_probs": p_med.cpu().numpy(),
        "det_probs": det_probs.cpu().numpy(),
        "class_iqr": p_iqr.cpu().numpy(),
        "s_median": s_median,
        "s_iqr": s_iqr,
        "onset_idx": onset_idx,
        "onset_prob": onset_prob_np,
        "cls_attention": cls_attn,
        "probs_mc": probs_mc.cpu().numpy(),
    }


def fit_temperature(
    logits: np.ndarray | torch.Tensor,
    labels: np.ndarray | torch.Tensor,
    init_temp: float = 1.0,
    max_iter: int = 100,
    min_temp: float = 1.0,
) -> float:
    """Fit post-hoc softmax temperature minimizing NLL on a calibration split.

    Defaults to ``min_temp=1.0`` so temperature scaling cools overconfident logits
    without sharpening a label-smoothed model into overconfident errors.
    """
    logits_t = torch.as_tensor(logits, dtype=torch.float32)
    labels_t = torch.as_tensor(labels, dtype=torch.long)

    lo_t = float(max(min_temp, 0.05))
    log_temp = nn.Parameter(torch.tensor(float(np.log(max(init_temp, 1e-3))), dtype=torch.float32))
    opt = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        temp = torch.exp(log_temp).clamp(min=0.05, max=20.0)
        loss = F.cross_entropy(logits_t / temp, labels_t)
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(log_temp).clamp(min=lo_t, max=20.0).item())


def compute_ece(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    n_bins: int = 15,
) -> float:
    """Compute Expected Calibration Error (ECE) over ``n_bins`` confidence bins."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_probs = np.asarray(y_probs, dtype=np.float64)
    conf = np.max(y_probs, axis=1)
    pred = np.argmax(y_probs, axis=1)
    correct = (pred == y_true).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (conf >= lo) & (conf <= hi if i == n_bins - 1 else conf < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            acc_bin = float(np.mean(correct[mask]))
            conf_bin = float(np.mean(conf[mask]))
            ece += (cnt / n) * abs(acc_bin - conf_bin)
    return float(ece)


def causal_bandpass(
    wf: np.ndarray,
    sr: float,
    freqmin: float | None = None,
    freqmax: float | None = None,
    order: int = 3,
) -> np.ndarray:
    """Apply a strictly causal minimum-phase Butterworth filter (``sosfilt``).

    Never uses zero-phase ``filtfilt``, avoiding acausal pre-ringing before sharp P/SH onsets.
    """
    x = np.asarray(wf, dtype=np.float64)
    x = x - np.mean(x)
    nyq = 0.5 * float(sr)
    if freqmin is not None and freqmax is not None:
        sos = butter(order, [freqmin / nyq, min(freqmax, nyq * 0.98) / nyq], btype="bandpass", output="sos")
    elif freqmin is not None:
        sos = butter(order, freqmin / nyq, btype="highpass", output="sos")
    elif freqmax is not None:
        sos = butter(order, min(freqmax, nyq * 0.98) / nyq, btype="lowpass", output="sos")
    else:
        return x.astype(np.float32)
    return sosfilt(sos, x).astype(np.float32)


class PolarityPredictor:
    """High-level inference interface for regional (100 Hz) and borehole microseismic (e.g. 2000 Hz) traces.

    Parameters
    ----------
    model : nn.Module
        Trained ``VisionPolarityPicker``.
    device : str | torch.device
        Inference device.
    temperature : float
        Calibrated softmax temperature.
    window_pre, window_post : int
        Model input window samples before and after the pick (default ``156, 100`` -> ``256``).
    taper_pct : float
        Edge Hann taper percentage (default ``15.0``).
    """

    def __init__(
        self,
        model: nn.Module,
        device: str | torch.device = "cpu",
        temperature: float = 1.0,
        window_pre: int = 156,
        window_post: int = 100,
        taper_pct: float = 15.0,
    ):
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.model.eval()
        self.temperature = float(temperature)
        self.window_pre = int(window_pre)
        self.window_post = int(window_post)
        self.signal_length = self.window_pre + self.window_post
        self.taper_pct = float(taper_pct)

    def prepare_window(
        self,
        trace: np.ndarray,
        pick_sample: float,
        *,
        sr: float = 100.0,
        window_pre_s: float | None = None,
        window_post_s: float | None = None,
        causal_freqmin: float | None = None,
        causal_freqmax: float | None = None,
    ) -> np.ndarray:
        """Extract, optionally causally filter, resample to ``signal_length``, taper, and normalize.

        For 100 Hz regional traces, default ``window_pre_s=0.78 s, window_post_s=0.50 s``
        matches the training window (156 pre / 100 post @ 200 Hz).
        For high-frequency borehole microseismic (e.g., Utah FORGE @ 2000 Hz), pass shorter
        physical durations (e.g. ``window_pre_s=0.078, window_post_s=0.050`` or scaled to
        the dominant pulse width) so the onset fills the same visual geometry!
        """
        x = np.asarray(trace, dtype=np.float32).reshape(-1)
        x = x - float(np.mean(x))
        if causal_freqmin is not None or causal_freqmax is not None:
            x = causal_bandpass(x, sr=sr, freqmin=causal_freqmin, freqmax=causal_freqmax)

        pre_s = 0.78 if window_pre_s is None else float(window_pre_s)
        post_s = 0.50 if window_post_s is None else float(window_post_s)
        pre_n = pre_s * float(sr)
        post_n = post_s * float(sr)

        # Piecewise linear grid so pick_sample maps strictly to index self.window_pre
        g_pre = np.linspace(pick_sample - pre_n, pick_sample, self.window_pre, endpoint=False)
        g_post = np.linspace(pick_sample, pick_sample + post_n, self.window_post, endpoint=False)
        coords = np.concatenate([g_pre, g_post])
        win = np.interp(coords, np.arange(len(x), dtype=np.float64), x, left=0.0, right=0.0).astype(np.float32)

        # Edge Hann taper + peak normalization
        n_tap = int(len(win) * (self.taper_pct / 100.0) / 2)
        if n_tap >= 1:
            tw = windows.hann(2 * n_tap).astype(np.float32)
            win[:n_tap] *= tw[:n_tap]
            win[-n_tap:] *= tw[n_tap:]

        peak = float(np.max(np.abs(win)))
        if peak > 1e-8:
            win = win / peak
        return win

    @torch.no_grad()
    def predict(
        self,
        trace: np.ndarray,
        pick_sample: float,
        *,
        sr: float = 100.0,
        window_pre_s: float | None = None,
        window_post_s: float | None = None,
        causal_freqmin: float | None = None,
        causal_freqmax: float | None = None,
        mc_iters: int = 0,
        chunk_size: int = 25,
    ) -> dict[str, Any]:
        """Predict polarity (with optional PoViT-UQ MC-Dropout) for a single trace + pick."""
        win = self.prepare_window(
            trace,
            pick_sample,
            sr=sr,
            window_pre_s=window_pre_s,
            window_post_s=window_post_s,
            causal_freqmin=causal_freqmin,
            causal_freqmax=causal_freqmax,
        )
        t_in = torch.from_numpy(win).view(1, 1, -1).to(self.device)

        if mc_iters > 0:
            res = mc_dropout_predict(
                self.model,
                t_in,
                temperature=self.temperature,
                mc_iters=mc_iters,
                chunk_size=chunk_size,
            )
            res["window"] = win
            return res

        self.model.eval()
        logits, onset_logits = self.model(t_in)
        probs = F.softmax(logits.float() / self.temperature, dim=-1)[0].cpu().numpy()
        pred_cls = int(np.argmax(probs))
        onset_prob = torch.sigmoid(onset_logits.float())[0, 0].cpu().numpy() if onset_logits is not None else None
        return {
            "pred_class": pred_cls,
            "pred_label": CLASS_NAMES[pred_cls],
            "pred_prob": float(probs[pred_cls]),
            "probs": probs,
            "s_score": float(probs[0] - probs[1]),
            "onset_idx": int(np.argmax(onset_prob)) if onset_prob is not None else None,
            "onset_prob": onset_prob,
            "cls_attention": extract_cls_attention(self.model, target_len=len(win)),
            "window": win,
        }
