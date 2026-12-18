"""Seismic polarity datasets with SH-aware pre-pick P-coda augmentation.

Compatible with the Ross et al. (2018) Southern California HDF5 format
(``X: [N, 600]`` @ 100 Hz with P-pick at index 300; ``Y: [N]`` with ``0=Up, 1=Down, 2=Noise``)
as well as in-memory NumPy arrays for custom regional/microseismic datasets (e.g., Utah FORGE).

Key upgrades over the 1D baseline dataset:
1. **SH-aware pre-pick P-coda augmentation**: mixes realistic, non-stationary post-P seismic
   coda from donor waveforms ahead of (and continuing across) the arrival while verifying
   first-motion polarity preservation. Directly addresses the main domain gap for rotated
   transverse SH arrivals riding on P-wave coda.
2. **Coda-only hard negatives**: includes real seismic coda without a coherent arrival in
   the ``Noise`` class so the model learns to distinguish genuine SH onsets from P-coda swings.
3. **Pulse-width / scale jitter**: optional time-axis scaling around the exact pick index
   for transfer across sampling rates and P vs. SH dominant frequencies.
4. **Auxiliary onset Gaussian targets**: exposes the exact shifted ``pick_idx`` as a 1D
   Gaussian curve so the vision backbone locks onto the onset break even under pick jitter.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from scipy.signal import butter, filtfilt, windows
from torch.utils.data import Dataset

CLASS_NAMES = ("Up", "Down", "Noise")


def make_onset_gaussian(length: int, pick_idx: float | None, sigma_px: float = 4.0) -> torch.Tensor:
    """Create a ``(1, L)`` 1D Gaussian target centered at ``pick_idx`` (zeros if ``None``)."""
    if pick_idx is None or not (0.0 <= float(pick_idx) < float(length)):
        return torch.zeros((1, length), dtype=torch.float32)
    grid = torch.arange(length, dtype=torch.float32)
    g = torch.exp(-0.5 * ((grid - float(pick_idx)) / max(float(sigma_px), 0.5)) ** 2)
    return g.unsqueeze(0)


class _PolarityAugmentationMixin:
    """Shared upsampling, 3-band synthetic noise, and SH P-coda augmentation utilities."""

    def _pick_index_from_shift(self, random_shift: int) -> float:
        return float(self.pick_index - int(random_shift) * self.upsample_factor)

    def _extract_window_upsampled(
        self,
        x_1d: torch.Tensor | np.ndarray,
        random_shift: int,
        time_scale: float = 1.0,
    ) -> torch.Tensor:
        """Extract an upsampled window around ``raw_pick_index`` with optional time scaling.

        ``time_scale > 1.0`` stretches the waveform (wider pulse, lower apparent frequency);
        ``time_scale < 1.0`` compresses it (narrower pulse, higher apparent frequency).
        The pick remains anchored at ``pick_idx = window_pre - random_shift * upsample_factor``.
        """
        eff_factor = float(self.upsample_factor) * float(time_scale)
        if eff_factor <= 0.0:
            raise ValueError("Effective upsample factor must be positive")

        x_raw = np.asarray(x_1d, dtype=np.float32).reshape(-1)
        L_raw = x_raw.shape[0]
        win_len = self.window_pre + self.window_post

        pick_out = self._pick_index_from_shift(random_shift)
        # Map every output sample index i to its continuous coordinate in raw sample space:
        # i == pick_out maps exactly to self.raw_pick_index regardless of time_scale.
        out_grid = np.arange(win_len, dtype=np.float64)
        raw_coords = float(self.raw_pick_index) + (out_grid - pick_out) / eff_factor

        # Linear interpolation with zero padding outside [0, L_raw - 1]
        win = np.interp(raw_coords, np.arange(L_raw, dtype=np.float64), x_raw, left=0.0, right=0.0)
        return torch.from_numpy(win.astype(np.float32)).unsqueeze(0)

    def _rng_from_index(self, index: int) -> np.random.Generator:
        if getattr(self, "deterministic", False):
            return np.random.default_rng(self.deterministic_seed + int(index))
        return np.random.default_rng()

    def apply_hann_taper(self, signal: np.ndarray, taper_percentage: float = 15.0) -> np.ndarray:
        N = len(signal)
        taper_samples = int(N * (taper_percentage / 100.0) / 2)
        if taper_samples < 1:
            return signal.copy()
        taper_window = windows.hann(2 * taper_samples).astype(np.float32)
        out = signal.copy()
        out[:taper_samples] *= taper_window[:taper_samples]
        out[-taper_samples:] *= taper_window[taper_samples:]
        return out

    def estimate_first_motion_freq(self, raw_signal_1d: np.ndarray) -> float:
        sig = np.asarray(raw_signal_1d, dtype=np.float32)
        pre_s = max(0, self.raw_pick_index - self.fm_freq_pre)
        pre = sig[pre_s : self.raw_pick_index]
        baseline = float(pre.mean()) if pre.size > 0 else 0.0
        post = sig[self.raw_pick_index : self.raw_pick_index + self.fm_freq_post]
        if post.size < 8:
            return self.fm_default_hz

        post = (post - baseline) * np.hanning(post.size)
        spec = np.abs(np.fft.rfft(post))
        freq_bins = np.fft.rfftfreq(post.size, d=1.0 / self.raw_fs_hz)
        band = (freq_bins >= self.fm_freq_min_hz) & (freq_bins <= self.fm_freq_max_hz)
        if not np.any(band):
            return self.fm_default_hz
        spec_band = spec[band]
        if np.all(spec_band <= 0):
            return self.fm_default_hz
        f_est = float(freq_bins[band][int(np.argmax(spec_band))])
        return float(np.clip(f_est, self.fm_freq_min_hz, self.fm_freq_max_hz))

    def _first_motion_peak(self, signal: torch.Tensor, pick_idx: float) -> float:
        sig = signal.squeeze(0)
        L = int(sig.shape[0])
        s = max(0, int(round(pick_idx)))
        e = min(L, s + self.fm_peak_post_samples)
        if e <= s:
            return 1.0
        peak = float(torch.max(torch.abs(sig[s:e])).item())
        return max(peak, 1e-3)

    def _first_motion_sign(self, signal: torch.Tensor, pick_idx: float) -> int:
        sig = signal.squeeze(0)
        L = int(sig.shape[0])
        pick = max(0, min(int(round(pick_idx)), L - 1))
        pre_s = max(0, pick - self.fm_sign_pre_samples)
        post_e = min(L, pick + self.fm_sign_post_samples)
        if post_e <= pick:
            return 0
        pre = sig[pre_s:pick]
        post = sig[pick:post_e]
        pre_mean = float(pre.mean().item()) if pre.numel() > 0 else 0.0
        post_mean = float(post.mean().item()) if post.numel() > 0 else 0.0
        delta = post_mean - pre_mean
        if abs(delta) < self.fm_sign_eps:
            return 0
        return 1 if delta > 0 else -1

    def _filter_noise(
        self,
        length: int,
        fs_hz: float,
        low_hz: float | None = None,
        high_hz: float | None = None,
        rng: np.random.Generator | None = None,
    ) -> np.ndarray:
        r = rng if rng is not None else np.random.default_rng()
        white = r.standard_normal(length).astype(np.float32)
        nyq = 0.5 * fs_hz
        try:
            if low_hz is None and high_hz is None:
                out = white
            elif low_hz is None:
                high = min(float(high_hz), nyq * 0.99)
                if high <= 0.5:
                    return np.zeros(length, dtype=np.float32)
                b, a = butter(3, high / nyq, btype="low")
                out = filtfilt(b, a, white)
            elif high_hz is None:
                low = max(float(low_hz), 0.5)
                if low >= nyq * 0.98:
                    return np.zeros(length, dtype=np.float32)
                b, a = butter(3, low / nyq, btype="high")
                out = filtfilt(b, a, white)
            else:
                low = max(float(low_hz), 0.5)
                high = min(float(high_hz), nyq * 0.99)
                if high <= low + 0.5:
                    return np.zeros(length, dtype=np.float32)
                b, a = butter(3, [low / nyq, high / nyq], btype="band")
                out = filtfilt(b, a, white)
        except ValueError:
            return np.zeros(length, dtype=np.float32)

        out = np.asarray(out, dtype=np.float32)
        std = float(np.std(out))
        if std < 1e-8:
            return np.zeros(length, dtype=np.float32)
        return out / std

    def _make_noise_components(
        self,
        length: int,
        f_fm_hz: float,
        rng: np.random.Generator,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        fs_eff = self.raw_fs_hz * self.upsample_factor
        nyq_real = 0.5 * self.raw_fs_hz
        f_low_edge = max(0.05, 0.2 * f_fm_hz)
        f_high_edge = min(2.0 * f_fm_hz, nyq_real - 0.5)

        lf = self._filter_noise(length, fs_eff, low_hz=None, high_hz=f_low_edge, rng=rng)
        sig = self._filter_noise(length, fs_eff, low_hz=f_low_edge, high_hz=0.5 * f_fm_hz, rng=rng)
        hf = self._filter_noise(length, fs_eff, low_hz=f_high_edge, high_hz=nyq_real - 0.1, rng=rng)
        return lf, sig, hf

    def _make_sh_coda_component(
        self,
        length: int,
        pick_idx: float,
        exclude_index: int,
        rng: np.random.Generator,
        coda_only: bool = False,
    ) -> np.ndarray:
        """Synthesize realistic non-stationary P-wave coda from a donor seismogram.

        Models scattered P-coda arriving before (and decaying through) an SH onset on a
        rotated transverse component.
        """
        n_pool = len(self.X)
        if n_pool > 1:
            donor_idx = int(rng.integers(0, n_pool - 1))
            if donor_idx >= exclude_index:
                donor_idx += 1
            donor_raw = self.X[donor_idx, 0].numpy()
            # Take post-P segment where real seismic coda oscillations live
            coda_start_raw = min(
                donor_raw.shape[0] - 32,
                max(0, self.raw_pick_index + int(rng.integers(5, 45))),
            )
            coda_seg = donor_raw[coda_start_raw:].astype(np.float32)
            if coda_seg.size < 32:
                coda_seg = donor_raw.astype(np.float32)
            coda_seg = coda_seg - float(np.mean(coda_seg))

            # Upsample with slight scale randomization to diversify coda frequency content
            coda_scale = float(rng.uniform(0.8, 1.3)) * float(self.upsample_factor)
            src_x = np.arange(coda_seg.size, dtype=np.float64)
            # Sample a random contiguous slice (tiling via reflection if shorter than length)
            req_raw = length / coda_scale
            if coda_seg.size > req_raw + 2:
                start_f = float(rng.uniform(0.0, coda_seg.size - req_raw - 1.0))
                q = start_f + np.arange(length, dtype=np.float64) / coda_scale
                coda = np.interp(q, src_x, coda_seg).astype(np.float32)
            else:
                q = (np.arange(length, dtype=np.float64) / coda_scale) % max(1, coda_seg.size - 1)
                coda = np.interp(q, src_x, coda_seg).astype(np.float32)

            if rng.random() < 0.5:
                coda = -coda
        else:
            # Fallback if dataset only has 1 sample
            f_coda = float(rng.uniform(3.0, 18.0))
            coda = self._filter_noise(
                length,
                self.raw_fs_hz * self.upsample_factor,
                low_hz=max(1.0, 0.4 * f_coda),
                high_hz=min(0.45 * self.raw_fs_hz, 2.0 * f_coda),
                rng=rng,
            )

        if not coda_only:
            # Build non-stationary P-coda envelope starting dt_ps before pick_idx
            t = np.arange(length, dtype=np.float32)
            p_pick = int(round(pick_idx))
            max_lead = max(self.sh_coda_min_lead + 4, min(p_pick - 8, self.sh_coda_max_lead))

            if rng.random() < 0.70 and max_lead > self.sh_coda_min_lead:
                # P-coda begins inside the pre-pick window (like Utah FORGE short S-P)
                dt_ps = float(rng.uniform(self.sh_coda_min_lead, max_lead))
                t_p = max(0.0, float(p_pick) - dt_ps)
                ramp = float(rng.uniform(6.0, 18.0))
                tau = float(rng.uniform(45.0, 180.0))

                env = np.zeros(length, dtype=np.float32)
                active = t >= t_p
                dt = t[active] - t_p
                rise = np.clip(dt / ramp, 0.0, 1.0)
                rise = 0.5 * (1.0 - np.cos(np.pi * rise))
                decay = np.exp(-dt / tau)
                env[active] = rise * decay
            else:
                # Long S-P: P-coda is already active from start of window and slowly decaying
                tau = float(rng.uniform(80.0, 260.0))
                env = np.exp(-t / tau).astype(np.float32)

            coda = coda * env

            # Normalize by RMS in the pre-pick window so coda_amp directly controls pre-SH clutter
            pre_s = max(0, p_pick - 64)
            pre_e = max(pre_s + 8, p_pick)
            rms = float(np.sqrt(np.mean(coda[pre_s:pre_e] ** 2)))
            if rms < 1e-6:
                rms = float(np.sqrt(np.mean(coda ** 2)))
            if rms > 1e-6:
                coda = coda / rms
            else:
                coda = np.zeros(length, dtype=np.float32)
        else:
            # Coda-only negative sample: normalize globally
            rms = float(np.sqrt(np.mean(coda ** 2)))
            if rms > 1e-6:
                coda = coda / rms
            else:
                coda = np.zeros(length, dtype=np.float32)

        return coda.astype(np.float32)

    def _compose_noisy_signal(
        self,
        clean_signal: torch.Tensor,
        lf_comp: np.ndarray,
        sig_comp: np.ndarray,
        hf_comp: np.ndarray,
        amp_lf: float,
        amp_sig: float,
        amp_hf: float,
        coda_comp: np.ndarray | None = None,
        amp_coda: float = 0.0,
    ) -> torch.Tensor:
        noise = amp_lf * lf_comp + amp_sig * sig_comp + amp_hf * hf_comp
        if coda_comp is not None and amp_coda > 0.0:
            noise = noise + amp_coda * coda_comp
        noise_t = torch.from_numpy(noise.astype(np.float32)).unsqueeze(0)
        return clean_signal + noise_t

    def _finalize_waveform(self, x: torch.Tensor) -> torch.Tensor:
        x_np = self.apply_hann_taper(x[0].numpy(), taper_percentage=self.taper_pct)
        x_t = torch.from_numpy(x_np.astype(np.float32)).unsqueeze(0)
        peak = float(torch.max(torch.abs(x_t[0])).item())
        if peak > 1e-8:
            x_t = x_t / peak
        return x_t

    def _make_pure_synthetic_noise(self, length: int, rng: np.random.Generator) -> torch.Tensor:
        f_ref = float(rng.uniform(4.0, 25.0))
        lf, sig, hf = self._make_noise_components(length, f_ref, rng=rng)
        amp_lf = float(rng.uniform(0.2, 2.0))
        amp_sig = float(rng.uniform(0.2, 1.2))
        noise = amp_lf * lf + amp_sig * sig + 0.03 * rng.standard_normal(length).astype(np.float32)
        out = torch.from_numpy(noise.astype(np.float32)).unsqueeze(0)
        return self._finalize_waveform(out)

    def _make_coda_only_noise(
        self,
        length: int,
        exclude_index: int,
        rng: np.random.Generator,
    ) -> torch.Tensor:
        """Hard negative: real seismic coda + background noise without a coherent SH arrival."""
        coda = self._make_sh_coda_component(
            length,
            pick_idx=float(self.pick_index),
            exclude_index=exclude_index,
            rng=rng,
            coda_only=True,
        )
        # Apply random slow modulation envelope so it resembles scattered P-coda
        t = np.arange(length, dtype=np.float32)
        tau = float(rng.uniform(80.0, 300.0))
        coda = coda * np.exp(-t / tau)

        f_ref = float(rng.uniform(4.0, 22.0))
        lf, sig, _ = self._make_noise_components(length, f_ref, rng=rng)
        mix = coda + float(rng.uniform(0.1, 0.6)) * lf + float(rng.uniform(0.05, 0.4)) * sig
        out = torch.from_numpy(mix.astype(np.float32)).unsqueeze(0)
        return self._finalize_waveform(out)


def _load_polarity_arrays(
    h5_path: str | None = None,
    X: np.ndarray | None = None,
    Y: np.ndarray | None = None,
    max_samples: int | None = None,
    indices: Sequence[int] | None = None,
    min_snr: float | None = None,
    include_noise_class: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load ``(X, Y)`` samples from HDF5 or in-memory arrays.

    By default loads only signal samples (classes ``0=Up`` and ``1=Down``). When
    ``include_noise_class=True``, also retains native ``2=Noise`` rows from the dataset
    (and uses balanced per-class slicing when ``max_samples`` is set).
    """
    if h5_path is not None:
        import h5py

        with h5py.File(h5_path, "r") as f:
            x_arr = f["X"][()]
            y_arr = f["Y"][()]
            snr_arr = f["snr"][()] if (min_snr is not None and "snr" in f) else None
    elif X is not None and Y is not None:
        x_arr = np.asarray(X)
        y_arr = np.asarray(Y)
        snr_arr = None
    else:
        raise ValueError("Provide either h5_path or both X and Y arrays")

    sig_mask = (y_arr == 0) | (y_arr == 1)
    if snr_arr is not None:
        sig_mask &= snr_arr >= float(min_snr)
    mask = (sig_mask | (y_arr == 2)) if include_noise_class else sig_mask
    valid_idx = np.where(mask)[0]
    if indices is not None:
        sel = np.asarray(indices, dtype=np.int64)
        valid_idx = valid_idx[sel]
    if max_samples is not None and len(valid_idx) > int(max_samples):
        n_lim = int(max_samples)
        if include_noise_class:
            y_valid = y_arr[valid_idx]
            present = [c for c in (0, 1, 2) if np.any(y_valid == c)]
            per_cls = max(1, n_lim // max(1, len(present)))
            parts = []
            for c in present:
                c_idx = valid_idx[y_valid == c]
                parts.append(c_idx[: min(per_cls, len(c_idx))])
            valid_idx = np.sort(np.concatenate(parts))[:n_lim]
        else:
            valid_idx = valid_idx[:n_lim]

    x_t = torch.tensor(x_arr[valid_idx], dtype=torch.float32).unsqueeze(1)
    y_t = torch.tensor(y_arr[valid_idx], dtype=torch.long)
    return x_t, y_t


class PolarityTrainDataset(_PolarityAugmentationMixin, Dataset):
    """Training dataset with 3-band noise, SH P-coda augmentation, and onset targets.

    Returns ``(x_noisy, label_soft, onset_target, meta)`` where:
    - ``x_noisy``: ``(1, signal_length)`` float32 waveform normalized to ``[-1, 1]``
    - ``label_soft``: ``(3,)`` float32 soft label for ``[Up, Down, Noise]``
    - ``onset_target``: ``(1, signal_length)`` float32 Gaussian target centered at ``pick_idx``
    - ``meta``: ``(4,)`` float32 tensor ``[hard_label, pick_idx, is_sh_coda, noise_ratio]``
    """

    def __init__(
        self,
        h5_path: str | None = None,
        *,
        X: np.ndarray | None = None,
        Y: np.ndarray | None = None,
        indices: Sequence[int] | None = None,
        num_classes: int = 3,
        max_samples: int | None = None,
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
        # Synthetic stationary noise controls
        amp_lf_max: float = 0.30,
        amp_sig_max: float = 0.15,
        amp_hf_max: float = 0.05,
        amp_sig_destructive_min: float = 0.50,
        amp_sig_destructive_max: float = 1.50,
        # SH-aware pre-pick P-coda augmentation controls
        sh_coda_prob: float = 0.30,
        sh_coda_min_ratio: float = 0.15,
        sh_coda_max_ratio: float = 0.55,
        sh_coda_min_lead: int = 20,
        sh_coda_max_lead: int = 136,
        # Pulse-width / sampling-rate scale diversity
        time_stretch_prob: float = 0.25,
        time_stretch_range: tuple[float, float] = (0.75, 1.35),
        taper_pct: float = 15.0,
        deterministic: bool = False,
        deterministic_seed: int = 42,
        min_snr: float | None = None,
        include_noise_class: bool = False,
    ):
        self.X, self.Y = _load_polarity_arrays(
            h5_path=h5_path,
            X=X,
            Y=Y,
            max_samples=max_samples,
            indices=indices,
            min_snr=min_snr,
            include_noise_class=include_noise_class,
        )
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
        self.destructive_boost = 1.35
        self.fm_scale_decay = 0.70
        self.preserve_iters = 4
        self.destructive_iters = 4

        self.sh_coda_prob = float(sh_coda_prob)
        self.sh_coda_min_ratio = float(sh_coda_min_ratio)
        self.sh_coda_max_ratio = float(sh_coda_max_ratio)
        self.sh_coda_min_lead = int(sh_coda_min_lead)
        self.sh_coda_max_lead = int(sh_coda_max_lead)

        self.time_stretch_prob = float(time_stretch_prob)
        self.time_stretch_range = (float(time_stretch_range[0]), float(time_stretch_range[1]))

        self.deterministic = bool(deterministic)
        self.deterministic_seed = int(deterministic_seed)

    def _build_signal_example(
        self,
        index: int,
        x_raw: torch.Tensor,
        y: int,
        rng: np.random.Generator,
        force_destructive: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # Exact physical polarity-flip symmetry (doubles effective data, removes Up/Down bias)
        target_cls = int(rng.integers(0, 2))
        if int(y) != target_cls:
            x_raw = -x_raw
            y = target_cls

        f_fm_hz = self.estimate_first_motion_freq(x_raw[0].numpy())

        random_shift = int(rng.integers(self.random_shift_min, self.random_shift_max + 1))
        pick_idx = self._pick_index_from_shift(random_shift)

        time_scale = 1.0
        if not force_destructive and rng.random() < self.time_stretch_prob:
            time_scale = float(rng.uniform(self.time_stretch_range[0], self.time_stretch_range[1]))

        clean_x = self._extract_window_upsampled(x_raw[0], random_shift, time_scale=time_scale)
        clean_peak = float(torch.max(torch.abs(clean_x[0])).item())
        if clean_peak > 1e-8:
            clean_x = clean_x / clean_peak

        fm_peak = self._first_motion_peak(clean_x, pick_idx)
        clean_sign = self._first_motion_sign(clean_x, pick_idx)

        lf_comp, sig_comp, hf_comp = self._make_noise_components(self.signal_length, f_fm_hz, rng=rng)
        amp_lf = float(rng.uniform(0.0, self.amp_lf_max * fm_peak))
        amp_hf = float(rng.uniform(0.0, self.amp_hf_max * fm_peak))

        if force_destructive:
            amp_sig = float(rng.uniform(self.amp_sig_destructive_min * fm_peak, self.amp_sig_destructive_max * fm_peak))
            noisy = self._compose_noisy_signal(clean_x, lf_comp, sig_comp, hf_comp, amp_lf, amp_sig, amp_hf)
            mixed_sign = self._first_motion_sign(noisy, pick_idx)
            it = 0
            while mixed_sign == clean_sign and mixed_sign != 0 and it < self.destructive_iters:
                amp_sig *= self.destructive_boost
                noisy = self._compose_noisy_signal(clean_x, lf_comp, sig_comp, hf_comp, amp_lf, amp_sig, amp_hf)
                mixed_sign = self._first_motion_sign(noisy, pick_idx)
                it += 1

            x_noisy = self._finalize_waveform(noisy)
            label = F.one_hot(torch.tensor(2, dtype=torch.long), num_classes=self.num_classes).float()
            onset_target = make_onset_gaussian(self.onset_length, None)
            meta = torch.tensor([2.0, -1.0, 0.0, 1.0], dtype=torch.float32)
            return x_noisy, label, onset_target, meta

        # Optional SH-aware pre-pick P-coda mixing
        use_sh_coda = bool(self.sh_coda_prob > 0.0 and rng.random() < self.sh_coda_prob)
        coda_comp = None
        amp_coda = 0.0
        if use_sh_coda:
            coda_comp = self._make_sh_coda_component(
                self.signal_length,
                pick_idx=pick_idx,
                exclude_index=index,
                rng=rng,
                coda_only=False,
            )
            amp_coda = float(rng.uniform(self.sh_coda_min_ratio, self.sh_coda_max_ratio) * fm_peak)

        amp_sig = float(rng.uniform(0.0, self.amp_sig_max * fm_peak))
        noisy = self._compose_noisy_signal(
            clean_x, lf_comp, sig_comp, hf_comp, amp_lf, amp_sig, amp_hf,
            coda_comp=coda_comp, amp_coda=amp_coda,
        )
        mixed_sign = self._first_motion_sign(noisy, pick_idx)

        it = 0
        while (mixed_sign == 0 or (clean_sign != 0 and mixed_sign != clean_sign)) and it < self.preserve_iters:
            amp_sig *= self.fm_scale_decay
            amp_coda *= self.fm_scale_decay
            noisy = self._compose_noisy_signal(
                clean_x, lf_comp, sig_comp, hf_comp, amp_lf, amp_sig, amp_hf,
                coda_comp=coda_comp, amp_coda=amp_coda,
            )
            mixed_sign = self._first_motion_sign(noisy, pick_idx)
            it += 1

        x_noisy = self._finalize_waveform(noisy)

        # Noise-scaled label smoothing (combining stationary signal-band noise + coda clutter)
        sig_ratio = 0.0 if (fm_peak <= 1e-8 or self.amp_sig_max <= 1e-8) else float(
            np.clip(amp_sig / (self.amp_sig_max * fm_peak + 1e-8), 0.0, 1.0)
        )
        coda_ratio = 0.0 if (not use_sh_coda or fm_peak <= 1e-8 or self.sh_coda_max_ratio <= 1e-8) else float(
            np.clip(amp_coda / (self.sh_coda_max_ratio * fm_peak + 1e-8), 0.0, 1.0)
        )
        noise_ratio = float(np.clip(max(sig_ratio, 0.5 * coda_ratio), 0.0, 1.0))
        smoothing = self.min_smoothing + noise_ratio * (self.max_smoothing - self.min_smoothing)

        label = F.one_hot(torch.tensor(int(y), dtype=torch.long), num_classes=self.num_classes).float()
        label = label * (1.0 - smoothing) + smoothing / self.num_classes

        onset_pick = float(pick_idx) - float(self.onset_offset)
        onset_target = make_onset_gaussian(self.onset_length, onset_pick, sigma_px=self.onset_sigma_px)
        meta = torch.tensor(
            [float(y), onset_pick, 1.0 if use_sh_coda else 0.0, noise_ratio],
            dtype=torch.float32,
        )
        return x_noisy, label, onset_target, meta

    def __getitem__(self, index: int):
        rng = self._rng_from_index(index)
        y_native = int(self.Y[index].item())
        if y_native == 2:
            x_raw = self.X[index].clone()
            random_shift = (
                int(rng.integers(self.random_shift_min, self.random_shift_max + 1))
                if self.random_shift_max > self.random_shift_min
                else self.random_shift_min
            )
            clean_x = self._extract_window_upsampled(x_raw[0], random_shift, time_scale=1.0)
            x_out = self._finalize_waveform(clean_x)
            label = F.one_hot(torch.tensor(2, dtype=torch.long), num_classes=self.num_classes).float()
            onset = make_onset_gaussian(self.onset_length, None)
            meta = torch.tensor([2.0, -1.0, 0.0, 1.0], dtype=torch.float32)
            return x_out, label, onset, meta

        roll = float(rng.random())

        if roll < self.noise_class_prob:
            p_pure = self.noise_class_prob * self.noise_class_pure_frac
            p_coda = p_pure + self.noise_class_prob * self.noise_class_coda_frac
            if roll < p_pure:
                x = self._make_pure_synthetic_noise(self.signal_length, rng=rng)
                label = F.one_hot(torch.tensor(2, dtype=torch.long), num_classes=self.num_classes).float()
                onset = make_onset_gaussian(self.onset_length, None)
                meta = torch.tensor([2.0, -1.0, 0.0, 1.0], dtype=torch.float32)
                return x, label, onset, meta
            if roll < p_coda:
                x = self._make_coda_only_noise(self.signal_length, exclude_index=index, rng=rng)
                label = F.one_hot(torch.tensor(2, dtype=torch.long), num_classes=self.num_classes).float()
                onset = make_onset_gaussian(self.onset_length, None)
                meta = torch.tensor([2.0, -1.0, 1.0, 1.0], dtype=torch.float32)
                return x, label, onset, meta

            x_raw = self.X[index].clone()
            y = int(self.Y[index].item())
            return self._build_signal_example(index, x_raw, y, rng, force_destructive=True)

        x_raw = self.X[index].clone()
        y = int(self.Y[index].item())
        return self._build_signal_example(index, x_raw, y, rng, force_destructive=False)

    def __len__(self) -> int:
        return len(self.Y)


class PolarityEvalDataset(_PolarityAugmentationMixin, Dataset):
    """Deterministic validation/test dataset supporting both standard P and SH-coda benchmarks.

    Set ``sh_coda_prob=0.0`` for standard SCSN P-wave evaluation, ``sh_coda_prob=1.0``
    for a dedicated SH-coda stress benchmark, or ``sh_coda_prob=0.3`` for mixed validation.
    """

    def __init__(
        self,
        h5_path: str | None = None,
        *,
        X: np.ndarray | None = None,
        Y: np.ndarray | None = None,
        indices: Sequence[int] | None = None,
        num_classes: int = 3,
        max_samples: int | None = None,
        noise_class_prob: float = 0.20,
        noise_class_pure_frac: float = 0.35,
        noise_class_coda_frac: float = 0.30,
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
        amp_sig_max: float = 0.05,
        amp_hf_max: float = 0.0,
        amp_sig_destructive_min: float = 0.40,
        amp_sig_destructive_max: float = 1.20,
        sh_coda_prob: float = 0.30,
        sh_coda_min_ratio: float = 0.15,
        sh_coda_max_ratio: float = 0.50,
        sh_coda_min_lead: int = 20,
        sh_coda_max_lead: int = 136,
        taper_pct: float = 15.0,
        deterministic: bool = True,
        deterministic_seed: int = 42,
        min_snr: float | None = None,
        include_noise_class: bool = False,
    ):
        self.X, self.Y = _load_polarity_arrays(
            h5_path=h5_path,
            X=X,
            Y=Y,
            max_samples=max_samples,
            indices=indices,
            min_snr=min_snr,
            include_noise_class=include_noise_class,
        )
        self.num_classes = int(num_classes)
        self.noise_class_prob = float(noise_class_prob)
        self.noise_class_pure_frac = float(noise_class_pure_frac)
        self.noise_class_coda_frac = float(noise_class_coda_frac)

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
        self.destructive_boost = 1.25
        self.fm_scale_decay = 0.70
        self.preserve_iters = 4
        self.destructive_iters = 3

        self.sh_coda_prob = float(sh_coda_prob)
        self.sh_coda_min_ratio = float(sh_coda_min_ratio)
        self.sh_coda_max_ratio = float(sh_coda_max_ratio)
        self.sh_coda_min_lead = int(sh_coda_min_lead)
        self.sh_coda_max_lead = int(sh_coda_max_lead)

        self.deterministic = bool(deterministic)
        self.deterministic_seed = int(deterministic_seed)

    def _build_signal_example(
        self,
        index: int,
        x_raw: torch.Tensor,
        y: int,
        rng: np.random.Generator,
        force_destructive: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        f_fm_hz = self.estimate_first_motion_freq(x_raw[0].numpy())

        if self.random_shift_max > self.random_shift_min:
            random_shift = int(rng.integers(self.random_shift_min, self.random_shift_max + 1))
        else:
            random_shift = self.random_shift_min
        pick_idx = self._pick_index_from_shift(random_shift)

        clean_x = self._extract_window_upsampled(x_raw[0], random_shift, time_scale=1.0)
        clean_peak = float(torch.max(torch.abs(clean_x[0])).item())
        if clean_peak > 1e-8:
            clean_x = clean_x / clean_peak

        fm_peak = self._first_motion_peak(clean_x, pick_idx)
        clean_sign = self._first_motion_sign(clean_x, pick_idx)
        lf_comp, sig_comp, hf_comp = self._make_noise_components(self.signal_length, f_fm_hz, rng=rng)

        amp_lf = float(rng.uniform(0.0, self.amp_lf_max * fm_peak))
        amp_hf = float(rng.uniform(0.0, self.amp_hf_max * fm_peak))

        if force_destructive:
            amp_sig = float(rng.uniform(self.amp_sig_destructive_min * fm_peak, self.amp_sig_destructive_max * fm_peak))
            noisy = self._compose_noisy_signal(clean_x, lf_comp, sig_comp, hf_comp, amp_lf, amp_sig, amp_hf)
            mixed_sign = self._first_motion_sign(noisy, pick_idx)
            it = 0
            while mixed_sign == clean_sign and mixed_sign != 0 and it < self.destructive_iters:
                amp_sig *= self.destructive_boost
                noisy = self._compose_noisy_signal(clean_x, lf_comp, sig_comp, hf_comp, amp_lf, amp_sig, amp_hf)
                mixed_sign = self._first_motion_sign(noisy, pick_idx)
                it += 1

            x_noisy = self._finalize_waveform(noisy)
            label = F.one_hot(torch.tensor(2, dtype=torch.long), num_classes=self.num_classes).float()
            onset = make_onset_gaussian(self.onset_length, None)
            meta = torch.tensor([2.0, -1.0, 0.0, 1.0], dtype=torch.float32)
            return x_noisy, label, onset, meta

        use_sh_coda = bool(self.sh_coda_prob > 0.0 and rng.random() < self.sh_coda_prob)
        coda_comp = None
        amp_coda = 0.0
        if use_sh_coda:
            coda_comp = self._make_sh_coda_component(
                self.signal_length,
                pick_idx=pick_idx,
                exclude_index=index,
                rng=rng,
                coda_only=False,
            )
            amp_coda = float(rng.uniform(self.sh_coda_min_ratio, self.sh_coda_max_ratio) * fm_peak)

        amp_sig = float(rng.uniform(0.0, self.amp_sig_max * fm_peak))
        noisy = self._compose_noisy_signal(
            clean_x, lf_comp, sig_comp, hf_comp, amp_lf, amp_sig, amp_hf,
            coda_comp=coda_comp, amp_coda=amp_coda,
        )
        mixed_sign = self._first_motion_sign(noisy, pick_idx)
        it = 0
        while (mixed_sign == 0 or (clean_sign != 0 and mixed_sign != clean_sign)) and it < self.preserve_iters:
            amp_sig *= self.fm_scale_decay
            amp_coda *= self.fm_scale_decay
            noisy = self._compose_noisy_signal(
                clean_x, lf_comp, sig_comp, hf_comp, amp_lf, amp_sig, amp_hf,
                coda_comp=coda_comp, amp_coda=amp_coda,
            )
            mixed_sign = self._first_motion_sign(noisy, pick_idx)
            it += 1

        x_noisy = self._finalize_waveform(noisy)
        label = F.one_hot(torch.tensor(int(y), dtype=torch.long), num_classes=self.num_classes).float()
        onset_pick = float(pick_idx) - float(self.onset_offset)
        onset = make_onset_gaussian(self.onset_length, onset_pick, sigma_px=self.onset_sigma_px)
        noise_ratio = 0.0 if fm_peak <= 1e-8 else float(np.clip((amp_sig + amp_coda) / (fm_peak + 1e-8), 0.0, 1.0))
        meta = torch.tensor(
            [float(y), onset_pick, 1.0 if use_sh_coda else 0.0, noise_ratio],
            dtype=torch.float32,
        )
        return x_noisy, label, onset, meta

    def __getitem__(self, index: int):
        rng = self._rng_from_index(index)
        y_native = int(self.Y[index].item())
        if y_native == 2:
            x_raw = self.X[index].clone()
            random_shift = (
                int(rng.integers(self.random_shift_min, self.random_shift_max + 1))
                if self.random_shift_max > self.random_shift_min
                else self.random_shift_min
            )
            clean_x = self._extract_window_upsampled(x_raw[0], random_shift, time_scale=1.0)
            x_out = self._finalize_waveform(clean_x)
            label = F.one_hot(torch.tensor(2, dtype=torch.long), num_classes=self.num_classes).float()
            onset = make_onset_gaussian(self.onset_length, None)
            meta = torch.tensor([2.0, -1.0, 0.0, 1.0], dtype=torch.float32)
            return x_out, label, onset, meta

        roll = float(rng.random())

        if roll < self.noise_class_prob:
            p_pure = self.noise_class_prob * self.noise_class_pure_frac
            p_coda = p_pure + self.noise_class_prob * self.noise_class_coda_frac
            if roll < p_pure:
                x = self._make_pure_synthetic_noise(self.signal_length, rng=rng)
                label = F.one_hot(torch.tensor(2, dtype=torch.long), num_classes=self.num_classes).float()
                onset = make_onset_gaussian(self.onset_length, None)
                meta = torch.tensor([2.0, -1.0, 0.0, 1.0], dtype=torch.float32)
                return x, label, onset, meta
            if roll < p_coda:
                x = self._make_coda_only_noise(self.signal_length, exclude_index=index, rng=rng)
                label = F.one_hot(torch.tensor(2, dtype=torch.long), num_classes=self.num_classes).float()
                onset = make_onset_gaussian(self.onset_length, None)
                meta = torch.tensor([2.0, -1.0, 1.0, 1.0], dtype=torch.float32)
                return x, label, onset, meta

            x_raw = self.X[index].clone()
            y = int(self.Y[index].item())
            return self._build_signal_example(index, x_raw, y, rng, force_destructive=True)

        x_raw = self.X[index].clone()
        y = int(self.Y[index].item())
        return self._build_signal_example(index, x_raw, y, rng, force_destructive=False)

    def __len__(self) -> int:
        return len(self.Y)
