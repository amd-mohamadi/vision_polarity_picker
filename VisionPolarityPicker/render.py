"""GPU-batched multi-gain variable-area RGB wiggle renderer for seismic polarity picking.

Renders 1D seismic waveforms ``(B, 1, L)`` (or ``(B, L)``) directly into time-aligned
3-band variable-area RGB images ``(B, 3, H, W)`` on GPU with zero CPU DataLoader bottleneck:

- **Band 0 (1x global gain):** Full-window peak-normalized trace preserving overall SNR
  and pre-arrival baseline (including P-wave coda preceding SH arrivals).
- **Band 1 (mid clipped gain, default 5x):** Amplifies weak/emergent P and SH first
  motions off the zero-line while clipping large later swings.
- **Band 2 (causal first-difference ``dx/dt``, high gain, or local-onset gain):**
  Default ``"causal_diff"`` applies strictly causal backward difference ``x[t] - x[t-1]``
  with zero acausal pre-ringing, stripping low-frequency P-coda drift and sharpening
  the exact break-away slope right at the onset.

Positive excursions (``> 0``) and negative excursions (``< 0``) are shaded in distinct
variable-area colors around the zero-line beneath an anti-aliased charcoal wiggle stroke,
with exact pixel-level vertical mirror symmetry under sign inversion (``x -> -x``).
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

Band2Mode = Literal["causal_diff", "high_gain", "local_norm"]


class MultiGainWiggleRenderer(nn.Module):
    """Vectorized PyTorch multi-gain variable-area RGB wiggle rasterizer.

    Parameters
    ----------
    img_h, img_w : int
        Output image height (must be divisible by 3) and width in pixels.
        For ``L = 256``, ``img_w = 256`` gives exact 1-sample-per-pixel resolution.
    gain_mid : float
        Clipped gain multiplier for Band 1 (default ``5.0``).
    band2_mode : {"causal_diff", "high_gain", "local_norm"}
        Representation used for Band 2 (all modes stay strictly column-aligned in time).
    gain_band2 : float
        Clipped gain multiplier for Band 2 (default ``3.0`` for ``"causal_diff"``,
        or e.g. ``12.0`` for ``"high_gain"``).
    local_norm_center : float
        Fractional center position (0..1) used when ``band2_mode="local_norm"``.
    local_norm_half_width : float
        Fractional half-width around ``local_norm_center`` for local-window normalization.
    stroke : float
        Anti-aliased wiggle stroke half-width in pixels.
    fill_alpha : float
        Opacity of positive/negative variable-area color fills (``0.0`` disables fill).
    pos_color, neg_color : tuple[float, float, float]
        RGB colors in ``[0, 1]`` for positive (Up) and negative (Down) excursions.
    bg_color, ink_color : tuple[float, float, float]
        RGB colors in ``[0, 1]`` for paper background and wiggle trace ink.
    normalize : bool
        If ``True``, apply ImageNet channel-wise standardization on output.
    """

    def __init__(
        self,
        img_h: int = 192,
        img_w: int = 256,
        gain_mid: float = 5.0,
        band2_mode: Band2Mode = "causal_diff",
        gain_band2: float | None = None,
        local_norm_center: float = 156.0 / 256.0,
        local_norm_half_width: float = 0.20,
        stroke: float = 0.85,
        fill_alpha: float = 0.55,
        pos_color: tuple[float, float, float] = (0.88, 0.34, 0.28),
        neg_color: tuple[float, float, float] = (0.22, 0.49, 0.85),
        bg_color: tuple[float, float, float] = (0.988, 0.988, 0.984),
        ink_color: tuple[float, float, float] = (0.08, 0.08, 0.08),
        normalize: bool = True,
    ):
        super().__init__()
        if img_h % 3 != 0:
            raise ValueError(f"img_h={img_h} must be divisible by 3")
        if band2_mode not in ("causal_diff", "high_gain", "local_norm"):
            raise ValueError(f"Unsupported band2_mode={band2_mode!r}")

        self.img_h = int(img_h)
        self.img_w = int(img_w)
        self.band_h = self.img_h // 3
        self.gain_mid = float(gain_mid)
        self.band2_mode = band2_mode
        if gain_band2 is None:
            self.gain_band2 = 3.0 if band2_mode == "causal_diff" else (12.0 if band2_mode == "high_gain" else 1.5)
        else:
            self.gain_band2 = float(gain_band2)
        self.local_norm_center = float(local_norm_center)
        self.local_norm_half_width = float(local_norm_half_width)
        self.stroke = max(float(stroke), 0.25)
        self.fill_alpha = float(fill_alpha)
        self.normalize = bool(normalize)

        margin = max(2.0, self.band_h * 0.07)
        self.center = 0.5 * (self.band_h - 1.0)
        self.half_amp = 0.5 * (self.band_h - 1.0) - margin

        # Precompute row grid and constant color/normalization buffers
        rows = torch.arange(self.band_h, dtype=torch.float32).view(1, 1, self.band_h, 1)
        self.register_buffer("rows", rows, persistent=False)

        # Symmetric zero-line mask (both floor and ceil rows when band_h is even)
        zero_mask = torch.zeros(self.band_h, dtype=torch.float32)
        c_lo = int(np.floor(self.center))
        c_hi = int(np.ceil(self.center))
        zero_mask[c_lo] = 1.0
        zero_mask[c_hi] = 1.0
        self.register_buffer("zero_mask", zero_mask.view(1, 1, self.band_h, 1), persistent=False)

        # Panel divider at top pixel of bands 1 and 2
        div_mask = torch.zeros(3, self.band_h, dtype=torch.float32)
        div_mask[1, 0] = 1.0
        div_mask[2, 0] = 1.0
        self.register_buffer("div_mask", div_mask.view(1, 3, self.band_h, 1), persistent=False)

        self.register_buffer("bg_rgb", torch.tensor(bg_color, dtype=torch.float32).view(1, 3, 1, 1, 1), persistent=False)
        self.register_buffer("pos_rgb", torch.tensor(pos_color, dtype=torch.float32).view(1, 3, 1, 1, 1), persistent=False)
        self.register_buffer("neg_rgb", torch.tensor(neg_color, dtype=torch.float32).view(1, 3, 1, 1, 1), persistent=False)
        self.register_buffer("ink_rgb", torch.tensor(ink_color, dtype=torch.float32).view(1, 3, 1, 1, 1), persistent=False)
        self.register_buffer("zero_rgb", torch.tensor((0.88, 0.88, 0.88), dtype=torch.float32).view(1, 3, 1, 1, 1), persistent=False)
        self.register_buffer("corr_rgb", torch.tensor((0.84, 0.84, 0.82), dtype=torch.float32).view(1, 3, 1, 1, 1), persistent=False)
        self.register_buffer("div_rgb", torch.tensor((0.76, 0.76, 0.76), dtype=torch.float32).view(1, 3, 1, 1, 1), persistent=False)

        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1), persistent=False)

    def _prepare_bands(self, wf: torch.Tensor) -> torch.Tensor:
        """Build 3 time-aligned normalized bands ``(B, 3, W)`` from ``(B, L)``."""
        eps = 1e-8
        if wf.shape[-1] != self.img_w:
            wf = F.interpolate(
                wf.unsqueeze(1),
                size=self.img_w,
                mode="linear",
                align_corners=False,
            ).squeeze(1)

        peak = wf.abs().amax(dim=-1, keepdim=True)
        b0 = torch.where(peak > eps, wf / (peak + eps), torch.zeros_like(wf)).clamp(-1.0, 1.0)
        b1 = (b0 * self.gain_mid).clamp(-1.0, 1.0)

        if self.band2_mode == "causal_diff":
            # Strictly causal backward difference: zero acausal pre-ringing, exact odd symmetry.
            diff = torch.zeros_like(b0)
            diff[:, 1:] = b0[:, 1:] - b0[:, :-1]
            d_peak = diff.abs().amax(dim=-1, keepdim=True)
            b2 = torch.where(d_peak > eps, diff / (d_peak + eps), torch.zeros_like(diff))
            b2 = (b2 * self.gain_band2).clamp(-1.0, 1.0)
        elif self.band2_mode == "high_gain":
            b2 = (b0 * self.gain_band2).clamp(-1.0, 1.0)
        else:  # "local_norm"
            c_idx = int(round(self.local_norm_center * self.img_w))
            hw = max(4, int(round(self.local_norm_half_width * self.img_w)))
            i0 = max(0, c_idx - hw)
            i1 = min(self.img_w, c_idx + hw)
            loc_peak = b0[:, i0:i1].abs().amax(dim=-1, keepdim=True)
            b2 = torch.where(loc_peak > eps, b0 / (loc_peak + eps), torch.zeros_like(b0))
            b2 = (b2 * self.gain_band2).clamp(-1.0, 1.0)

        return torch.stack([b0, b1, b2], dim=1)  # (B, 3, W)

    def _compute_band_thresholds(self, wf: torch.Tensor, tr: torch.Tensor) -> torch.Tensor | None:
        """Optional per-band causal noise-floor thresholds ``(B, 3, 1)`` in ``[0, 1]``."""
        return None

    def forward(self, wf: torch.Tensor, normalize: bool | None = None) -> torch.Tensor:
        """Render waveforms into RGB images.

        Parameters
        ----------
        wf : Tensor, shape ``(B, 1, L)`` or ``(B, L)``
            Input 1D seismic waveforms.
        normalize : bool | None
            Override ``self.normalize`` (set ``False`` to get raw ``[0, 1]`` RGB).

        Returns
        -------
        img : Tensor, shape ``(B, 3, img_h, img_w)``
            Rendered RGB wiggle image batch.
        """
        if wf.ndim == 3:
            if wf.shape[1] != 1:
                raise ValueError(f"Expected single-channel waveform (B, 1, L), got {tuple(wf.shape)}")
            wf_2d = wf[:, 0, :]
        elif wf.ndim == 2:
            wf_2d = wf
        else:
            raise ValueError(f"Expected 2D or 3D waveform tensor, got shape {tuple(wf.shape)}")

        orig_dtype = wf_2d.dtype
        wf_f = wf_2d.float()
        # Perform raster math in float32 for crisp anti-aliasing even under bfloat16/fp16 autocast
        tr = self._prepare_bands(wf_f)  # (B, 3, W)
        thresh = self._compute_band_thresholds(wf_f, tr)  # None or (B, 3, 1)
        B, _, W = tr.shape

        prev = torch.cat([tr[..., :1], tr[..., :-1]], dim=-1)
        lo = torch.minimum(tr, prev)
        hi = torch.maximum(tr, prev)

        y_val = self.center - tr * self.half_amp  # (B, 3, W)
        y_top = self.center - hi * self.half_amp
        y_bot = self.center - lo * self.half_amp

        rows = self.rows  # (1, 1, band_h, 1)

        # Anti-aliased connected vertical stroke covering [y_top, y_bot]
        dist = F.relu(torch.maximum(y_top.unsqueeze(2) - rows, rows - y_bot.unsqueeze(2)))
        alpha_stroke = (1.0 - dist / self.stroke).clamp(0.0, 1.0)  # (B, 3, band_h, W)

        # Variable-area fill with exact vertical mirror symmetry around self.center
        # When causal noise-floor thresholds are provided, red/blue fill activates only
        # outside the +/-noise_floor corridor so pre-arrival micro-jitters stay visually quiet.
        alpha_corr: torch.Tensor | None = None
        if thresh is not None:
            t_4d = thresh.unsqueeze(2)  # (B, 3, 1, 1)
            corr_px = t_4d * self.half_amp
            alpha_corr = (corr_px - (rows - self.center).abs() + 0.5).clamp(0.0, 1.0) * 0.45
            y_corr_top = self.center - corr_px
            y_corr_bot = self.center + corr_px
        else:
            t_4d = None
            y_corr_top = self.center
            y_corr_bot = self.center

        if self.fill_alpha > 0.0:
            y_val_4d = y_val.unsqueeze(2)
            pos_top = (rows - y_val_4d + 0.5).clamp(0.0, 1.0)
            pos_bot = (y_corr_top - rows + 0.5).clamp(0.0, 1.0)
            pos_gate = (tr.unsqueeze(2) > t_4d) if t_4d is not None else (tr.unsqueeze(2) > 0.0)
            alpha_pos = pos_top * pos_bot * pos_gate.float() * self.fill_alpha

            neg_top = (rows - y_corr_bot + 0.5).clamp(0.0, 1.0)
            neg_bot = (y_val_4d - rows + 0.5).clamp(0.0, 1.0)
            neg_gate = (tr.unsqueeze(2) < -t_4d) if t_4d is not None else (tr.unsqueeze(2) < 0.0)
            alpha_neg = neg_top * neg_bot * neg_gate.float() * self.fill_alpha
        else:
            alpha_pos = torch.zeros_like(alpha_stroke)
            alpha_neg = torch.zeros_like(alpha_stroke)

        # Composite layers in (B, 3_rgb, 3_bands, band_h, W)
        canvas = self.bg_rgb.expand(B, 3, 3, self.band_h, W).clone()

        if alpha_corr is not None:
            ac = alpha_corr.unsqueeze(1)  # (B, 1, 3, band_h, 1)
            canvas = canvas * (1.0 - ac) + self.corr_rgb * ac

        zm = self.zero_mask.unsqueeze(1)  # (1, 1, 1, band_h, 1)
        canvas = canvas * (1.0 - zm) + self.zero_rgb * zm

        if self.fill_alpha > 0.0:
            ap = alpha_pos.unsqueeze(1)
            an = alpha_neg.unsqueeze(1)
            canvas = canvas * (1.0 - ap) + self.pos_rgb * ap
            canvas = canvas * (1.0 - an) + self.neg_rgb * an

        ast = alpha_stroke.unsqueeze(1)
        canvas = canvas * (1.0 - ast) + self.ink_rgb * ast

        dm = self.div_mask.unsqueeze(1)  # (1, 1, 3, band_h, 1)
        canvas = canvas * (1.0 - dm) + self.div_rgb * dm

        img = canvas.reshape(B, 3, self.img_h, W)

        do_norm = self.normalize if normalize is None else bool(normalize)
        if do_norm:
            img = (img - self.mean) / self.std

        return img.to(dtype=orig_dtype) if orig_dtype in (torch.float16, torch.bfloat16) else img


class MultiScaleWiggleRenderer(MultiGainWiggleRenderer):
    """Multi-perspective (Macro / Medium / Micro) variable-area RGB wiggle rasterizer
    with optional strictly causal pre-arrival noise-floor gating.

    Renders three distinct temporal zoom levels centered on the nominal arrival so the
    vision backbone and cross-scale Transformer simultaneously see:

    - **Band 0 — Macro Context (default 4.00 s = 800 samples @ 200 Hz, 1x unclipped):**
      Reveals true pre-arrival noise floor, main P-wave energy packet, and low-frequency
      (2–5 Hz) first-motion swings.
    - **Band 1 — Medium Arrival (default 1.28 s = 256 samples @ 200 Hz, 1x unclipped):**
      Preserves exact relative amplitude between pre-arrival fluctuations and the main
      first half-cycle without clipping distortion.
    - **Band 2 — Micro Zoom (default 0.64 s = 128 samples @ 200 Hz, default 2.0x gain):**
      Zooms in on the arrival to magnify small emergent first breaks while Macro and
      Medium preserve unclipped full-amplitude context.

    When ``noise_floor_k > 0`` (opt-in, default ``0.0``), estimates the robust pre-arrival noise
    level ``sigma_pre = 1.4826 * median(|wf_pre|)`` strictly causally from the pre-arrival
    Macro window ``[0.10*L, 0.41*L]`` (``[-1.60 s, -0.36 s]`` for ``L=800``), shades the
    ``±k * sigma_pre`` corridor in neutral gray, and activates red/blue polarity fill only
    where the waveform breaks cleanly above the pre-arrival noise floor.

    Maintains exact pixel-level vertical mirror symmetry under sign inversion ``x -> -x``.
    """

    def __init__(
        self,
        img_h: int = 192,
        img_w: int = 256,
        macro_len: int = 800,
        med_len: int = 256,
        micro_len: int = 128,
        gain_micro: float = 2.0,
        micro_floor_frac: float = 0.35,
        band2_type: str = "micro",
        area_alpha: float = 0.90,
        noise_floor_k: float = 0.0,
        noise_floor_max: float = 0.70,
        stroke: float = 0.85,
        fill_alpha: float = 0.55,
        pos_color: tuple[float, float, float] = (0.88, 0.34, 0.28),
        neg_color: tuple[float, float, float] = (0.22, 0.49, 0.85),
        bg_color: tuple[float, float, float] = (0.988, 0.988, 0.984),
        ink_color: tuple[float, float, float] = (0.08, 0.08, 0.08),
        normalize: bool = True,
    ):
        super().__init__(
            img_h=img_h,
            img_w=img_w,
            gain_mid=1.0,
            band2_mode="high_gain",
            gain_band2=gain_micro,
            stroke=stroke,
            fill_alpha=fill_alpha,
            pos_color=pos_color,
            neg_color=neg_color,
            bg_color=bg_color,
            ink_color=ink_color,
            normalize=normalize,
        )
        if band2_type not in ("micro", "causal_area", "signed_energy"):
            raise ValueError(f"Unsupported multi_scale band2_type={band2_type!r}")
        self.macro_len = int(macro_len)
        self.med_len = int(med_len)
        self.micro_len = int(micro_len)
        self.gain_micro = float(gain_micro)
        self.micro_floor_frac = float(micro_floor_frac)
        self.band2_type = str(band2_type)
        self.area_alpha = float(area_alpha)
        self.noise_floor_k = float(noise_floor_k)
        self.noise_floor_max = float(noise_floor_max)
        self._last_denoms: torch.Tensor | None = None
        k_area = (self.area_alpha ** torch.arange(64, dtype=torch.float32)).flip(0).view(1, 1, 64)
        self.register_buffer("causal_area_kernel", k_area, persistent=False)

    @staticmethod
    def _center_crop(wf: torch.Tensor, target_len: int) -> torch.Tensor:
        L = wf.shape[-1]
        if L <= target_len:
            return wf
        s = (L - target_len) // 2
        return wf[:, s : s + target_len]

    def _resample_to_w(self, seg: torch.Tensor) -> torch.Tensor:
        if seg.shape[-1] == self.img_w:
            return seg
        return F.interpolate(
            seg.unsqueeze(1),
            size=self.img_w,
            mode="linear",
            align_corners=False,
        ).squeeze(1)

    def _prepare_bands(self, wf: torch.Tensor) -> torch.Tensor:
        """Build 3 centered multi-scale normalized bands ``(B, 3, W)`` from ``(B, L)``."""
        eps = 1e-8
        seg_macro = self._center_crop(wf, self.macro_len)
        seg_med = self._center_crop(wf, self.med_len)
        seg_micro = self._center_crop(wf, self.micro_len)

        macro_rs = self._resample_to_w(seg_macro)
        med_rs = self._resample_to_w(seg_med)
        micro_rs = self._resample_to_w(seg_micro)

        macro_pk = macro_rs.abs().amax(dim=-1, keepdim=True)
        b0 = torch.where(macro_pk > eps, macro_rs / (macro_pk + eps), torch.zeros_like(macro_rs)).clamp(-1.0, 1.0)

        med_pk = med_rs.abs().amax(dim=-1, keepdim=True)
        b1 = torch.where(med_pk > eps, med_rs / (med_pk + eps), torch.zeros_like(med_rs)).clamp(-1.0, 1.0)

        if self.band2_type == "causal_area":
            pre_len = max(8, self.img_w // 4)
            med_c = med_rs - med_rs[:, :pre_len].mean(dim=-1, keepdim=True)
            k_len = self.causal_area_kernel.shape[-1]
            u = F.conv1d(F.pad(med_c.unsqueeze(1), (k_len - 1, 0)), self.causal_area_kernel).squeeze(1)
            u_pk = u.abs().amax(dim=-1, keepdim=True)
            b2 = torch.where(u_pk > eps, u / (u_pk + eps), torch.zeros_like(u)).clamp(-1.0, 1.0)
            denom_b2 = med_pk.clamp(min=eps)
        elif self.band2_type == "signed_energy":
            se = b1 * b1.abs()
            se_pk = se.abs().amax(dim=-1, keepdim=True)
            b2 = torch.where(se_pk > eps, se / (se_pk + eps), torch.zeros_like(se)).clamp(-1.0, 1.0)
            denom_b2 = med_pk.clamp(min=eps)
        else:
            micro_pk = micro_rs.abs().amax(dim=-1, keepdim=True)
            denom_micro = torch.maximum(micro_pk, self.micro_floor_frac * med_pk)
            b2 = torch.where(denom_micro > eps, micro_rs / (denom_micro + eps), torch.zeros_like(micro_rs))
            b2 = (b2 * self.gain_micro).clamp(-1.0, 1.0)
            denom_b2 = (denom_micro / max(self.gain_micro, eps)).clamp(min=eps)

        # Save per-band amplitude scale (unit in raw wf -> band coord) for noise-floor corridor
        self._last_denoms = torch.stack(
            [
                macro_pk.clamp(min=eps),
                med_pk.clamp(min=eps),
                denom_b2,
            ],
            dim=1,
        )  # (B, 3, 1)
        return torch.stack([b0, b1, b2], dim=1)

    def _compute_band_thresholds(self, wf: torch.Tensor, tr: torch.Tensor) -> torch.Tensor | None:
        """Compute strictly causal pre-arrival noise-floor thresholds ``(B, 3, 1)``."""
        if self.noise_floor_k <= 0.0 or self._last_denoms is None:
            return None
        L = wf.shape[-1]
        # Strictly pre-arrival slice skipping outer 10% taper and stopping well before pick jitter
        i0 = int(round(0.10 * L))
        i1 = max(i0 + 8, int(round(0.41 * L)))
        pre = wf[:, i0:i1]
        # Robust sigma via MAD around zero (exact even function of wf -> preserves x -> -x symmetry)
        mad = torch.median(pre.abs(), dim=-1, keepdim=True).values  # (B, 1)
        noise_amp = (self.noise_floor_k * 1.4826 * mad).unsqueeze(1)  # (B, 1, 1)
        thresh = (noise_amp / self._last_denoms).clamp(0.0, self.noise_floor_max)
        return thresh


def render_polarity_wiggle_uint8(
    wf: np.ndarray | torch.Tensor,
    renderer: MultiGainWiggleRenderer | None = None,
    **renderer_kwargs,
) -> np.ndarray:
    """Convenience helper returning an ``(H, W, 3)`` uint8 RGB image for plotting/inspection."""
    if renderer is None:
        renderer = MultiGainWiggleRenderer(**renderer_kwargs)
    t = torch.as_tensor(wf, dtype=torch.float32)
    if t.ndim == 1:
        t = t.unsqueeze(0)
    elif t.ndim == 2 and t.shape[0] == 1:
        pass
    elif t.ndim == 3:
        t = t[:1, 0, :]
    else:
        raise ValueError(f"Expected 1D waveform (L,) or (1, L), got shape {tuple(t.shape)}")

    with torch.no_grad():
        rgb = renderer(t.to(renderer.rows.device), normalize=False)[0].cpu().numpy()
    rgb_hwc = np.transpose(rgb, (1, 2, 0))
    return np.clip(np.round(rgb_hwc * 255.0), 0, 255).astype(np.uint8)
