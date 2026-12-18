"""GPU-batched waveform augmentation for VisionPolarityPicker.

Replaces per-sample CPU ``scipy.signal.butter`` / ``filtfilt`` / ``np.interp`` loops
with vectorized PyTorch FFT filtering and 1D linear resampling directly on CUDA (or CPU),
eliminating the DataLoader bottleneck while preserving the exact physical augmentations
of ``PolarityTrainDataset`` and ``PolarityEvalDataset``:

- 50/50 exact polarity-flip symmetry (in ``training_mode=True``)
- Pick-position jitter + pulse-width time-scale stretching
- 3-band Butterworth-shaped FFT noise (low-freq drift, signal-band, high-freq)
- SH-aware pre-pick P-coda mixing from batch donor waveforms with sign preservation
- 3-part ``Noise`` class (pure synthetic, coda-only hard negatives, destructive noise)
- Edge Hann taper, peak normalization, noise-scaled soft labels, and onset Gaussians
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

from VisionPolarityPicker.dataset import _load_polarity_arrays


class RawPolarityDataset(Dataset):
    """Lightweight dataset returning raw ``(waveform, label)`` pairs with zero CPU augmentation.

    Intended to pair with :class:`GPUPolarityAugmentor` inside the training/validation loop.
    """

    def __init__(
        self,
        h5_path: str | None = None,
        *,
        X: np.ndarray | None = None,
        Y: np.ndarray | None = None,
        indices: Sequence[int] | None = None,
        max_samples: int | None = None,
        min_snr: float | None = None,
        include_noise_class: bool = False,
    ):
        x_t, y_t = _load_polarity_arrays(
            h5_path=h5_path,
            X=X,
            Y=Y,
            max_samples=max_samples,
            indices=indices,
            min_snr=min_snr,
            include_noise_class=include_noise_class,
        )
        self.X = x_t.squeeze(1).contiguous()  # (N, L_raw)
        self.Y = y_t.contiguous()             # (N,)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.X[index], self.Y[index]

    def __len__(self) -> int:
        return int(self.Y.shape[0])


def _linear_interp_1d(src: torch.Tensor, coords: torch.Tensor) -> torch.Tensor:
    """Batched 1D linear interpolation with zero padding outside ``[0, L_src - 1]``.

    Parameters
    ----------
    src : Tensor, shape ``(B, L_src)``
    coords : Tensor, shape ``(B, L_out)``
    """
    L_src = src.shape[1]
    if L_src == 0:
        return torch.zeros_like(coords, dtype=src.dtype)
    if L_src == 1:
        in_b = (coords >= 0.0) & (coords <= 0.0)
        return torch.where(in_b, src[:, :1].expand_as(coords), torch.zeros_like(coords, dtype=src.dtype))

    in_bounds = (coords >= 0.0) & (coords <= float(L_src - 1))
    c = coords.clamp(0.0, float(L_src - 1))
    i0 = torch.floor(c).long().clamp(0, L_src - 2)
    i1 = i0 + 1
    w = (c - i0.to(c.dtype)).to(src.dtype)

    v0 = torch.gather(src, 1, i0)
    v1 = torch.gather(src, 1, i1)
    out = (1.0 - w) * v0 + w * v1
    return torch.where(in_bounds, out, torch.zeros_like(out))


class GPUPolarityAugmentor(nn.Module):
    """Vectorized PyTorch (CUDA/CPU) batch augmentor matching ``PolarityTrainDataset``."""

    def __init__(
        self,
        *,
        training_mode: bool = True,
        num_classes: int = 3,
        noise_class_prob: float = 0.20,
        noise_class_pure_frac: float = 0.35,
        noise_class_coda_frac: float = 0.30,
        min_smoothing: float = 0.02,
        max_smoothing: float = 0.35,
        random_shift_min: int = -16,
        random_shift_max: int = 16,
        upsample_factor: int = 2,
        window_pre: int = 156,
        window_post: int = 100,
        raw_pick_index: int = 300,
        raw_fs_hz: float = 100.0,
        onset_sigma_px: float = 4.0,
        onset_length: int | None = None,
        amp_lf_max: float = 0.30,
        amp_sig_max: float = 0.15,
        amp_hf_max: float = 0.05,
        amp_sig_destructive_min: float = 0.50,
        amp_sig_destructive_max: float = 1.50,
        sh_coda_prob: float = 0.30,
        sh_coda_min_ratio: float = 0.15,
        sh_coda_max_ratio: float = 0.55,
        sh_coda_min_lead: int = 20,
        sh_coda_max_lead: int = 136,
        time_stretch_prob: float = 0.25,
        time_stretch_range: tuple[float, float] = (0.75, 1.35),
        pre_ring_prob: float = 0.0,
        preserve_iters: int = 4,
        taper_pct: float = 15.0,
    ):
        super().__init__()
        self.training_mode = bool(training_mode)
        self.num_classes = int(num_classes)
        self.noise_class_prob = float(noise_class_prob)
        self.noise_class_pure_frac = float(noise_class_pure_frac)
        self.noise_class_coda_frac = float(noise_class_coda_frac)
        self.min_smoothing = float(min_smoothing)
        self.max_smoothing = float(max_smoothing)

        self.random_shift_min = int(random_shift_min)
        self.random_shift_max = int(random_shift_max)
        self.upsample_factor = int(upsample_factor)
        self.window_pre = int(window_pre)
        self.window_post = int(window_post)
        self.signal_length = self.window_pre + self.window_post
        self.pick_index = self.window_pre
        self.raw_pick_index = int(raw_pick_index)
        self.raw_fs_hz = float(raw_fs_hz)
        self.onset_sigma_px = float(onset_sigma_px)
        self.onset_length = int(onset_length) if onset_length is not None else self.signal_length
        self.onset_offset = (self.signal_length - self.onset_length) // 2
        self.taper_pct = float(taper_pct)

        self.fm_freq_pre = 30
        self.fm_freq_post = 50
        self.fm_freq_min_hz = 2.0
        self.fm_freq_max_hz = 35.0
        self.fm_default_hz = 8.0
        self.fm_peak_post_samples = 30
        self.fm_sign_pre_samples = 16
        self.fm_sign_post_samples = 8
        self.fm_sign_eps = 1e-3

        self.amp_lf_max = float(amp_lf_max)
        self.amp_sig_max = float(amp_sig_max)
        self.amp_hf_max = float(amp_hf_max)
        self.amp_sig_destructive_min = float(amp_sig_destructive_min)
        self.amp_sig_destructive_max = float(amp_sig_destructive_max)
        self.destructive_boost = 1.35 if self.training_mode else 1.25
        self.fm_scale_decay = 0.70
        self.preserve_iters = int(preserve_iters)
        self.destructive_iters = 4 if self.training_mode else 3
        self.pre_ring_prob = float(pre_ring_prob) if self.training_mode else 0.0

        self.sh_coda_prob = float(sh_coda_prob)
        self.sh_coda_min_ratio = float(sh_coda_min_ratio)
        self.sh_coda_max_ratio = float(sh_coda_max_ratio)
        self.sh_coda_min_lead = int(sh_coda_min_lead)
        self.sh_coda_max_lead = int(sh_coda_max_lead)

        self.time_stretch_prob = float(time_stretch_prob) if self.training_mode else 0.0
        self.time_stretch_range = (float(time_stretch_range[0]), float(time_stretch_range[1]))

        # Precompute buffers
        self.register_buffer(
            "grid_out", torch.arange(self.signal_length, dtype=torch.float32), persistent=False
        )
        self.register_buffer(
            "grid_onset", torch.arange(self.onset_length, dtype=torch.float32), persistent=False
        )
        hann_fm = torch.hann_window(self.fm_freq_post, periodic=False, dtype=torch.float32)
        self.register_buffer("hann_fm", hann_fm.unsqueeze(0), persistent=False)

        fm_freqs = torch.fft.rfftfreq(self.fm_freq_post, d=1.0 / self.raw_fs_hz).to(torch.float32)
        self.register_buffer("fm_freqs", fm_freqs, persistent=False)
        fm_band = (fm_freqs >= self.fm_freq_min_hz) & (fm_freqs <= self.fm_freq_max_hz)
        self.register_buffer("fm_band_mask", fm_band, persistent=False)

        fs_eff = self.raw_fs_hz * self.upsample_factor
        noise_freqs = torch.fft.rfftfreq(self.signal_length, d=1.0 / fs_eff).to(torch.float32)
        self.register_buffer("noise_freqs", noise_freqs, persistent=False)

        # Edge Hann taper window (matches apply_hann_taper)
        taper = torch.ones(self.signal_length, dtype=torch.float32)
        n_tap = int(self.signal_length * (self.taper_pct / 100.0) / 2)
        if n_tap >= 1:
            tw = torch.hann_window(2 * n_tap, periodic=False, dtype=torch.float32)
            taper[:n_tap] = tw[:n_tap]
            taper[-n_tap:] = tw[n_tap:]
        self.register_buffer("taper_win", taper.unsqueeze(0), persistent=False)

    @staticmethod
    def _rand(shape: tuple[int, ...], device: torch.device, gen: torch.Generator | None) -> torch.Tensor:
        return torch.rand(shape, device=device, dtype=torch.float32, generator=gen)

    @staticmethod
    def _randn(shape: tuple[int, ...], device: torch.device, gen: torch.Generator | None) -> torch.Tensor:
        return torch.randn(shape, device=device, dtype=torch.float32, generator=gen)

    def _uniform(
        self,
        shape: tuple[int, ...],
        low: float | torch.Tensor,
        high: float | torch.Tensor,
        device: torch.device,
        gen: torch.Generator | None,
    ) -> torch.Tensor:
        return low + (high - low) * self._rand(shape, device, gen)

    def _estimate_first_motion_freq(self, x_raw: torch.Tensor) -> torch.Tensor:
        B, L_raw = x_raw.shape
        pre_s = max(0, self.raw_pick_index - self.fm_freq_pre)
        pre = x_raw[:, pre_s : self.raw_pick_index]
        baseline = pre.mean(dim=-1, keepdim=True) if pre.shape[1] > 0 else torch.zeros((B, 1), device=x_raw.device)
        post = x_raw[:, self.raw_pick_index : self.raw_pick_index + self.fm_freq_post]
        if post.shape[1] < 8 or not torch.any(self.fm_band_mask):
            return torch.full((B,), self.fm_default_hz, device=x_raw.device, dtype=torch.float32)

        win = self.hann_fm if post.shape[1] == self.fm_freq_post else torch.hann_window(
            post.shape[1], periodic=False, device=x_raw.device, dtype=torch.float32
        ).unsqueeze(0)
        spec = torch.abs(torch.fft.rfft((post - baseline) * win, dim=-1))

        if post.shape[1] == self.fm_freq_post:
            freqs = self.fm_freqs
            band = self.fm_band_mask
        else:
            freqs = torch.fft.rfftfreq(post.shape[1], d=1.0 / self.raw_fs_hz).to(x_raw.device)
            band = (freqs >= self.fm_freq_min_hz) & (freqs <= self.fm_freq_max_hz)
            if not torch.any(band):
                return torch.full((B,), self.fm_default_hz, device=x_raw.device, dtype=torch.float32)

        spec_masked = spec.masked_fill(~band.unsqueeze(0), -1.0)
        max_vals, max_idx = spec_masked.max(dim=-1)
        f_est = freqs[max_idx].clamp(self.fm_freq_min_hz, self.fm_freq_max_hz)
        return torch.where(max_vals > 0.0, f_est, torch.full_like(f_est, self.fm_default_hz))

    def _make_noise_components(
        self,
        f_fm_hz: torch.Tensor,
        device: torch.device,
        gen: torch.Generator | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Generate batched 3-band Butterworth-shaped FFT noise ``(lf, sig, hf)`` of shape ``(B, L)``."""
        B = f_fm_hz.shape[0]
        L = self.signal_length
        fs_eff = self.raw_fs_hz * self.upsample_factor
        nyq_eff = 0.5 * fs_eff
        nyq_real = 0.5 * self.raw_fs_hz

        f_low_edge = torch.clamp(0.2 * f_fm_hz, min=0.05).unsqueeze(1)  # (B, 1)
        f_sig_hi = (0.5 * f_fm_hz).unsqueeze(1)
        f_high_edge = torch.clamp(2.0 * f_fm_hz, max=max(0.6, nyq_real - 0.5)).unsqueeze(1)

        freqs = self.noise_freqs.view(1, -1)  # (1, F)
        freqs_pos = freqs.clamp(min=1e-6)

        # Low-pass: 6th-order magnitude squared = zero-phase 3rd-order Butterworth filtfilt
        fc_lf = f_low_edge.clamp(min=0.5, max=nyq_eff * 0.99)
        h_lf = 1.0 / (1.0 + (freqs / fc_lf).pow(6))
        h_lf = h_lf * (f_low_edge > 0.5).float()

        # Signal-band bandpass
        lo_sig = f_low_edge.clamp(min=0.5)
        hi_sig = f_sig_hi.clamp(max=nyq_eff * 0.99)
        valid_sig = (hi_sig > lo_sig + 0.5).float()
        hp_sig = 1.0 / (1.0 + (lo_sig / freqs_pos).pow(6))
        hp_sig[:, 0] = 0.0
        lp_sig = 1.0 / (1.0 + (freqs / hi_sig.clamp(min=1e-3)).pow(6))
        h_sig = hp_sig * lp_sig * valid_sig

        # High-freq bandpass
        lo_hf = f_high_edge.clamp(min=0.5)
        hi_hf = min(max(0.6, nyq_real - 0.1), nyq_eff * 0.99)
        valid_hf = (hi_hf > lo_hf + 0.5).float()
        hp_hf = 1.0 / (1.0 + (lo_hf / freqs_pos).pow(6))
        hp_hf[:, 0] = 0.0
        lp_hf = 1.0 / (1.0 + (freqs / max(hi_hf, 1e-3)).pow(6))
        h_hf = hp_hf * lp_hf * valid_hf

        h_all = torch.stack([h_lf, h_sig, h_hf], dim=0)  # (3, B, F)
        white = self._randn((3, B, L), device, gen)
        spec = torch.fft.rfft(white, dim=-1)
        comp = torch.fft.irfft(spec * h_all, n=L, dim=-1)

        comp = comp - comp.mean(dim=-1, keepdim=True)
        std = comp.std(dim=-1, unbiased=False, keepdim=True)
        comp = torch.where(std > 1e-8, comp / std.clamp(min=1e-8), torch.zeros_like(comp))
        return comp[0], comp[1], comp[2]

    def _first_motion_peak(self, signal: torch.Tensor, pick_idx: torch.Tensor) -> torch.Tensor:
        """Vectorized peak amplitude in ``[pick, pick + fm_peak_post_samples)``."""
        grid = self.grid_out.unsqueeze(0)  # (1, L)
        p = torch.round(pick_idx).clamp(0, self.signal_length).unsqueeze(1)
        mask = (grid >= p) & (grid < p + self.fm_peak_post_samples)
        abs_sig = torch.where(mask, signal.abs(), torch.zeros_like(signal))
        peak = abs_sig.amax(dim=-1)
        has_any = mask.any(dim=-1)
        return torch.where(has_any, peak.clamp(min=1e-3), torch.ones_like(peak))

    def _first_motion_sign(self, signal: torch.Tensor, pick_idx: torch.Tensor) -> torch.Tensor:
        """Vectorized sign of ``mean(post) - mean(pre)`` around ``pick_idx`` (returns -1, 0, +1)."""
        grid = self.grid_out.unsqueeze(0)  # (1, L)
        p = torch.round(pick_idx).clamp(0, self.signal_length - 1).unsqueeze(1)

        pre_s = torch.clamp(p - self.fm_sign_pre_samples, min=0.0)
        post_e = torch.clamp(p + self.fm_sign_post_samples, max=float(self.signal_length))
        pre_mask = (grid >= pre_s) & (grid < p)
        post_mask = (grid >= p) & (grid < post_e)

        pre_cnt = pre_mask.sum(dim=-1).float()
        post_cnt = post_mask.sum(dim=-1).float()

        pre_mean = (signal * pre_mask.float()).sum(dim=-1) / pre_cnt.clamp(min=1.0)
        pre_mean = torch.where(pre_cnt > 0, pre_mean, torch.zeros_like(pre_mean))
        post_mean = (signal * post_mask.float()).sum(dim=-1) / post_cnt.clamp(min=1.0)
        delta = post_mean - pre_mean

        sign = torch.where(
            delta.abs() < self.fm_sign_eps,
            torch.zeros_like(delta),
            torch.where(delta > 0, torch.ones_like(delta), -torch.ones_like(delta)),
        )
        return torch.where(post_cnt > 0, sign, torch.zeros_like(sign))

    def _make_sh_coda_component(
        self,
        x_raw: torch.Tensor,
        pick_idx: torch.Tensor,
        coda_only_mask: torch.Tensor,
        gen: torch.Generator | None,
    ) -> torch.Tensor:
        """Vectorized donor P-wave coda synthesis on device."""
        B, L_raw = x_raw.shape
        L = self.signal_length
        device = x_raw.device

        if B > 1:
            donor = torch.roll(x_raw, shifts=1, dims=0)
            offset = torch.randint(5, 45, (B,), device=device, generator=gen)
            coda_start = torch.clamp(self.raw_pick_index + offset, min=0, max=max(0, L_raw - 32))

            idx_raw = torch.arange(L_raw, device=device).unsqueeze(0)  # (1, L_raw)
            valid = idx_raw >= coda_start.unsqueeze(1)
            cnt = valid.sum(dim=1, keepdim=True).float().clamp(min=1.0)
            mean_seg = (donor * valid.float()).sum(dim=1, keepdim=True) / cnt
            donor_c = donor - mean_seg

            coda_scale = self._uniform((B,), 0.8, 1.3, device, gen) * float(self.upsample_factor)
            donor_len = (L_raw - coda_start).float()  # (B,)
            req_raw = float(L) / coda_scale
            long_enough = donor_len > (req_raw + 2.0)

            start_f = coda_start.float() + self._uniform(
                (B,), 0.0, torch.clamp(donor_len - req_raw - 1.0, min=0.0), device, gen
            )
            q_long = start_f.unsqueeze(1) + self.grid_out.unsqueeze(0) / coda_scale.unsqueeze(1)
            wrap_span = torch.clamp(donor_len - 1.0, min=1.0).unsqueeze(1)
            q_wrap = coda_start.float().unsqueeze(1) + torch.remainder(
                self.grid_out.unsqueeze(0) / coda_scale.unsqueeze(1), wrap_span
            )
            q = torch.where(long_enough.unsqueeze(1), q_long, q_wrap)
            coda = _linear_interp_1d(donor_c, q)

            flip_sign = torch.where(
                self._rand((B, 1), device, gen) < 0.5,
                -torch.ones((B, 1), device=device),
                torch.ones((B, 1), device=device),
            )
            coda = coda * flip_sign
        else:
            f_coda = self._uniform((B,), 3.0, 18.0, device, gen)
            _, coda, _ = self._make_noise_components(f_coda * 2.5, device, gen)

        # Build non-stationary P-coda envelope for SH signal samples
        t = self.grid_out.unsqueeze(0)  # (1, L)
        p_pick = torch.round(pick_idx)
        max_lead = torch.clamp(
            torch.minimum(p_pick - 8.0, torch.full_like(p_pick, float(self.sh_coda_max_lead))),
            min=float(self.sh_coda_min_lead + 4),
        )
        can_lead = max_lead > float(self.sh_coda_min_lead)
        use_onset_env = (self._rand((B,), device, gen) < 0.70) & can_lead

        dt_ps = self._uniform((B,), float(self.sh_coda_min_lead), max_lead, device, gen)
        t_p = torch.clamp(p_pick - dt_ps, min=0.0).unsqueeze(1)
        ramp = self._uniform((B, 1), 6.0, 18.0, device, gen)
        tau_short = self._uniform((B, 1), 45.0, 180.0, device, gen)

        dt = t - t_p
        active = (dt >= 0.0).float()
        rise = torch.clamp(dt / ramp, 0.0, 1.0)
        rise = 0.5 * (1.0 - torch.cos(math.pi * rise))
        env_short = active * rise * torch.exp(-torch.clamp(dt, min=0.0) / tau_short)

        tau_long = self._uniform((B, 1), 80.0, 260.0, device, gen)
        # Anchor decay window to at most 256 samples before the pick so long 800-sample
        # multi-scale windows never blow up at t=0 after pre-pick RMS normalization.
        t_long_start = torch.clamp(p_pick.unsqueeze(1) - 256.0, min=0.0)
        t_long_rel = torch.clamp(t - t_long_start, min=0.0)
        env_long = torch.exp(-t_long_rel / tau_long)
        env_sig = torch.where(use_onset_env.unsqueeze(1), env_short, env_long)

        coda_sig = coda * env_sig

        # Pre-pick RMS normalization for SH signal examples
        pre_s = torch.clamp(p_pick - 64.0, min=0.0).unsqueeze(1)
        pre_e = torch.maximum(pre_s + 8.0, p_pick.unsqueeze(1))
        pre_mask = (t >= pre_s) & (t < pre_e)
        pre_cnt = pre_mask.sum(dim=-1, keepdim=True).float().clamp(min=1.0)
        pre_rms = torch.sqrt((coda_sig.pow(2) * pre_mask.float()).sum(dim=-1, keepdim=True) / pre_cnt)
        glob_rms = torch.sqrt(coda_sig.pow(2).mean(dim=-1, keepdim=True))
        rms_sig = torch.where(pre_rms >= 1e-6, pre_rms, glob_rms)
        coda_sig = torch.where(rms_sig > 1e-6, coda_sig / rms_sig.clamp(min=1e-6), torch.zeros_like(coda_sig))

        # Coda-only hard negatives: global RMS normalization
        rms_only = torch.sqrt(coda.pow(2).mean(dim=-1, keepdim=True))
        coda_only_out = torch.where(rms_only > 1e-6, coda / rms_only.clamp(min=1e-6), torch.zeros_like(coda))
        return torch.where(coda_only_mask.unsqueeze(1), coda_only_out, coda_sig)

    def _finalize(self, wf: torch.Tensor) -> torch.Tensor:
        tapered = wf * self.taper_win
        peak = tapered.abs().amax(dim=-1, keepdim=True)
        return torch.where(peak > 1e-8, tapered / peak.clamp(min=1e-8), tapered)

    @torch.no_grad()
    def forward(
        self,
        x_raw: torch.Tensor,
        y_raw: torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Augment a raw batch ``(x_raw: (B, L_raw), y_raw: (B,))`` on its current device."""
        x_raw = x_raw.float()
        y = y_raw.long()
        B, _ = x_raw.shape
        L = self.signal_length
        device = x_raw.device
        is_raw_noise = y == 2

        # Clean fast-path when all synthetic noise / SH-coda / synthetic noise-class ops are disabled
        clean_mode = (
            self.noise_class_prob <= 0.0
            and self.amp_lf_max <= 0.0
            and self.amp_sig_max <= 0.0
            and self.amp_hf_max <= 0.0
            and self.sh_coda_prob <= 0.0
        )
        if clean_mode:
            if self.training_mode:
                target_cls = torch.randint(0, 2, (B,), device=device, generator=generator)
                flip_mask = (y != target_cls) & (~is_raw_noise)
                x_raw = torch.where(flip_mask.unsqueeze(1), -x_raw, x_raw)
                y = torch.where(flip_mask, target_cls, y)

            if self.random_shift_max > self.random_shift_min:
                random_shift = torch.randint(
                    self.random_shift_min, self.random_shift_max + 1, (B,), device=device, generator=generator
                )
            else:
                random_shift = torch.full((B,), self.random_shift_min, device=device, dtype=torch.long)

            pick_idx = float(self.pick_index) - random_shift.float() * float(self.upsample_factor)
            time_scale = torch.ones((B,), device=device, dtype=torch.float32)
            if self.time_stretch_prob > 0.0:
                do_stretch = (~is_raw_noise) & (self._rand((B,), device, generator) < self.time_stretch_prob)
                sampled_scale = self._uniform(
                    (B,), self.time_stretch_range[0], self.time_stretch_range[1], device, generator
                )
                time_scale = torch.where(do_stretch, sampled_scale, time_scale)

            eff_factor = float(self.upsample_factor) * time_scale
            raw_coords = float(self.raw_pick_index) + (
                self.grid_out.unsqueeze(0) - pick_idx.unsqueeze(1)
            ) / eff_factor.unsqueeze(1)
            clean_x = _linear_interp_1d(x_raw, raw_coords)
            x_out = self._finalize(clean_x).unsqueeze(1)

            is_signal = ~is_raw_noise
            one_hot = F.one_hot(y, num_classes=self.num_classes).float()
            if self.training_mode and self.min_smoothing > 0.0:
                s = float(self.min_smoothing)
                soft_sig = one_hot * (1.0 - s) + s / float(self.num_classes)
                label_soft = torch.where(is_signal.unsqueeze(1), soft_sig, one_hot)
            else:
                label_soft = one_hot

            sigma = max(self.onset_sigma_px, 0.5)
            onset_pick = pick_idx - float(self.onset_offset)
            onset_valid = is_signal & (onset_pick >= 0.0) & (onset_pick < float(self.onset_length))
            gauss = torch.exp(-0.5 * ((self.grid_onset.unsqueeze(0) - onset_pick.unsqueeze(1)) / sigma).pow(2))
            onset_target = torch.where(onset_valid.unsqueeze(1), gauss, torch.zeros_like(gauss)).unsqueeze(1)

            meta_pick = torch.where(is_signal, onset_pick, torch.full_like(onset_pick, -1.0))
            meta_sh = torch.zeros_like(pick_idx)
            noise_ratio = torch.where(is_signal, torch.zeros_like(pick_idx), torch.ones_like(pick_idx))
            meta = torch.stack([y.float(), meta_pick, meta_sh, noise_ratio], dim=1)
            return x_out, label_soft, onset_target, meta

        # 1. Assign sample role: Pure Noise, Coda-Only Noise, Destructive Signal, or Normal Signal
        roll = self._rand((B,), device, generator)
        p_pure = self.noise_class_prob * self.noise_class_pure_frac
        p_coda = p_pure + self.noise_class_prob * self.noise_class_coda_frac

        is_synth_noise = (roll < self.noise_class_prob) & (~is_raw_noise)
        is_pure = (roll < p_pure) & (~is_raw_noise)
        is_coda_only = (roll >= p_pure) & (roll < p_coda) & (~is_raw_noise)
        is_destructive = (roll >= p_coda) & is_synth_noise
        is_noise_cls = is_synth_noise | is_raw_noise
        is_signal = ~is_noise_cls

        # 2. Exact physical polarity-flip symmetry during training
        if self.training_mode:
            target_cls = torch.randint(0, 2, (B,), device=device, generator=generator)
            flip_mask = (y != target_cls) & (~is_raw_noise) & (~is_pure) & (~is_coda_only)
            x_raw = torch.where(flip_mask.unsqueeze(1), -x_raw, x_raw)
            y = torch.where(flip_mask, target_cls, y)

        # 3. Dominant first-motion frequency (replaced with random ref for pure/coda-only noise)
        f_fm_hz = self._estimate_first_motion_freq(x_raw)
        f_pure = self._uniform((B,), 4.0, 25.0, device, generator)
        f_coda_ref = self._uniform((B,), 4.0, 22.0, device, generator)
        f_fm_hz = torch.where(is_pure, f_pure, torch.where(is_coda_only, f_coda_ref, f_fm_hz))

        # 4. Random pick shift + optional time-scale stretch -> extract 256-sample window
        if self.random_shift_max > self.random_shift_min:
            random_shift = torch.randint(
                self.random_shift_min, self.random_shift_max + 1, (B,), device=device, generator=generator
            )
        else:
            random_shift = torch.full((B,), self.random_shift_min, device=device, dtype=torch.long)

        pick_idx = float(self.pick_index) - random_shift.float() * float(self.upsample_factor)

        time_scale = torch.ones((B,), device=device, dtype=torch.float32)
        if self.time_stretch_prob > 0.0:
            do_stretch = (~is_destructive) & (self._rand((B,), device, generator) < self.time_stretch_prob)
            sampled_scale = self._uniform(
                (B,), self.time_stretch_range[0], self.time_stretch_range[1], device, generator
            )
            time_scale = torch.where(do_stretch, sampled_scale, time_scale)

        eff_factor = float(self.upsample_factor) * time_scale
        raw_coords = float(self.raw_pick_index) + (
            self.grid_out.unsqueeze(0) - pick_idx.unsqueeze(1)
        ) / eff_factor.unsqueeze(1)
        clean_x = _linear_interp_1d(x_raw, raw_coords)
        if self.pre_ring_prob > 0.0:
            do_ring = is_signal & (self._rand((B,), device, generator) < self.pre_ring_prob)
            fc_lo = self._uniform((B, 1), 1.5, 4.5, device, generator)
            fc_hi = self._uniform((B, 1), 12.0, 25.0, device, generator)
            freqs = self.noise_freqs.view(1, -1)
            freqs_pos = freqs.clamp(min=1e-6)
            hp = 1.0 / (1.0 + (fc_lo / freqs_pos).pow(6))
            hp[:, 0] = 0.0
            lp = 1.0 / (1.0 + (freqs / fc_hi).pow(6))
            ringed = torch.fft.irfft(torch.fft.rfft(clean_x, dim=-1) * (hp * lp), n=L, dim=-1)
            clean_x = torch.where(do_ring.unsqueeze(1), ringed, clean_x)
        clean_peak = clean_x.abs().amax(dim=-1, keepdim=True)
        clean_x = torch.where(clean_peak > 1e-8, clean_x / clean_peak.clamp(min=1e-8), clean_x)

        fm_peak = self._first_motion_peak(clean_x, pick_idx)
        clean_sign = self._first_motion_sign(clean_x, pick_idx)

        # 5. Batched 3-band FFT noise + optional SH donor coda
        lf_comp, sig_comp, hf_comp = self._make_noise_components(f_fm_hz, device, generator)
        need_coda = (self.sh_coda_prob > 0.0) or (self.noise_class_prob > 0.0 and self.noise_class_coda_frac > 0.0)
        if need_coda:
            coda_comp = self._make_sh_coda_component(x_raw, pick_idx, is_coda_only, generator)
        else:
            coda_comp = torch.zeros_like(clean_x)

        use_sh_coda = is_signal & (self.sh_coda_prob > 0.0) & (self._rand((B,), device, generator) < self.sh_coda_prob)

        amp_lf = self._uniform((B,), 0.0, self.amp_lf_max * fm_peak, device, generator)
        amp_hf = self._uniform((B,), 0.0, self.amp_hf_max * fm_peak, device, generator)

        amp_sig_norm = self._uniform((B,), 0.0, self.amp_sig_max * fm_peak, device, generator)
        amp_sig_dest = self._uniform(
            (B,),
            self.amp_sig_destructive_min * fm_peak,
            self.amp_sig_destructive_max * fm_peak,
            device,
            generator,
        )
        amp_sig = torch.where(is_destructive, amp_sig_dest, amp_sig_norm)

        amp_coda = torch.where(
            use_sh_coda,
            self._uniform((B,), self.sh_coda_min_ratio, self.sh_coda_max_ratio, device, generator) * fm_peak,
            torch.zeros((B,), device=device, dtype=torch.float32),
        )

        # 6. Compose signal + noise with sign preservation (normal signals) & boost (destructive)
        def _compose(a_sig: torch.Tensor, a_coda: torch.Tensor) -> torch.Tensor:
            return (
                clean_x
                + amp_lf.unsqueeze(1) * lf_comp
                + a_sig.unsqueeze(1) * sig_comp
                + amp_hf.unsqueeze(1) * hf_comp
                + a_coda.unsqueeze(1) * coda_comp
            )

        noisy_sig = _compose(amp_sig, amp_coda)
        for _ in range(self.preserve_iters):
            mixed_sign = self._first_motion_sign(noisy_sig, pick_idx)
            bad = is_signal & ((mixed_sign == 0) | ((clean_sign != 0) & (mixed_sign != clean_sign)))
            amp_sig = torch.where(bad, amp_sig * self.fm_scale_decay, amp_sig)
            amp_coda = torch.where(bad, amp_coda * self.fm_scale_decay, amp_coda)
            noisy_sig = torch.where(bad.unsqueeze(1), _compose(amp_sig, amp_coda), noisy_sig)

        for _ in range(self.destructive_iters):
            mixed_sign = self._first_motion_sign(noisy_sig, pick_idx)
            still_clean = is_destructive & (mixed_sign == clean_sign) & (mixed_sign != 0)
            amp_sig = torch.where(still_clean, amp_sig * self.destructive_boost, amp_sig)
            noisy_sig = torch.where(still_clean.unsqueeze(1), _compose(amp_sig, torch.zeros_like(amp_coda)), noisy_sig)

        # 7. Pure synthetic noise and coda-only hard negatives
        pure_wf = (
            self._uniform((B, 1), 0.2, 2.0, device, generator) * lf_comp
            + self._uniform((B, 1), 0.2, 1.2, device, generator) * sig_comp
            + 0.03 * self._randn((B, L), device, generator)
        )
        tau_coda = self._uniform((B, 1), 80.0, 300.0, device, generator)
        coda_only_wf = (
            coda_comp * torch.exp(-self.grid_out.unsqueeze(0) / tau_coda)
            + self._uniform((B, 1), 0.1, 0.6, device, generator) * lf_comp
            + self._uniform((B, 1), 0.05, 0.4, device, generator) * sig_comp
        )

        raw_out = torch.where(
            is_raw_noise.unsqueeze(1),
            clean_x,
            torch.where(
                is_pure.unsqueeze(1),
                pure_wf,
                torch.where(is_coda_only.unsqueeze(1), coda_only_wf, noisy_sig),
            ),
        )
        x_out = self._finalize(raw_out).unsqueeze(1)  # (B, 1, L)

        # 8. Soft labels, onset Gaussians, and metadata
        hard_y = torch.where(is_noise_cls, torch.full_like(y, 2), y)
        one_hot = F.one_hot(hard_y, num_classes=self.num_classes).float()

        if self.training_mode:
            sig_ratio = torch.where(
                (fm_peak > 1e-8) & (self.amp_sig_max > 1e-8),
                torch.clamp(amp_sig / (self.amp_sig_max * fm_peak + 1e-8), 0.0, 1.0),
                torch.zeros_like(fm_peak),
            )
            coda_ratio = torch.where(
                use_sh_coda & (fm_peak > 1e-8) & (self.sh_coda_max_ratio > 1e-8),
                torch.clamp(amp_coda / (self.sh_coda_max_ratio * fm_peak + 1e-8), 0.0, 1.0),
                torch.zeros_like(fm_peak),
            )
            noise_ratio_sig = torch.clamp(torch.maximum(sig_ratio, 0.5 * coda_ratio), 0.0, 1.0)
            smoothing = self.min_smoothing + noise_ratio_sig * (self.max_smoothing - self.min_smoothing)
            soft_sig = one_hot * (1.0 - smoothing.unsqueeze(1)) + smoothing.unsqueeze(1) / float(self.num_classes)
            label_soft = torch.where(is_signal.unsqueeze(1), soft_sig, one_hot)
        else:
            noise_ratio_sig = torch.where(
                fm_peak > 1e-8,
                torch.clamp((amp_sig + amp_coda) / (fm_peak + 1e-8), 0.0, 1.0),
                torch.zeros_like(fm_peak),
            )
            label_soft = one_hot

        noise_ratio = torch.where(is_signal, noise_ratio_sig, torch.ones_like(noise_ratio_sig))

        sigma = max(self.onset_sigma_px, 0.5)
        onset_pick = pick_idx - float(self.onset_offset)
        onset_valid = is_signal & (onset_pick >= 0.0) & (onset_pick < float(self.onset_length))
        gauss = torch.exp(-0.5 * ((self.grid_onset.unsqueeze(0) - onset_pick.unsqueeze(1)) / sigma).pow(2))
        onset_target = torch.where(onset_valid.unsqueeze(1), gauss, torch.zeros_like(gauss)).unsqueeze(1)

        meta_pick = torch.where(is_signal, onset_pick, torch.full_like(onset_pick, -1.0))
        meta_sh = torch.where(use_sh_coda | is_coda_only, torch.ones_like(pick_idx), torch.zeros_like(pick_idx))
        meta = torch.stack([hard_y.float(), meta_pick, meta_sh, noise_ratio], dim=1)

        return x_out, label_soft, onset_target, meta
