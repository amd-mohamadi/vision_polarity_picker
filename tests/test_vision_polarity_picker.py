"""Unit and integration tests for VisionPolarityPicker using purely synthetic waveforms."""

from __future__ import annotations

import tempfile
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F

from VisionPolarityPicker.dataset import PolarityEvalDataset, PolarityTrainDataset, make_onset_gaussian
from VisionPolarityPicker.gpu_augment import GPUPolarityAugmentor, RawPolarityDataset
from VisionPolarityPicker.losses import (
    GeneralizedCrossEntropyLoss,
    PolarityMultiTaskLoss,
    SymmetricCrossEntropyLoss,
    find_suspected_label_errors,
)
from VisionPolarityPicker.model import VisionPolarityPicker, create_model
from VisionPolarityPicker.render import (
    MultiGainWiggleRenderer,
    MultiScaleWiggleRenderer,
    render_polarity_wiggle_uint8,
)
from VisionPolarityPicker.uq import (
    PolarityPredictor,
    causal_bandpass,
    compute_ece,
    fit_temperature,
    mc_dropout_predict,
)
from VisionPolarityPicker.viz import (
    plot_confusion_matrix,
    plot_reliability_diagram,
    plot_wiggle_and_prediction,
)


def _make_synthetic_catalog(n: int = 32, length: int = 600, pick: int = 300, seed: int = 0):
    """Generate clean synthetic 100 Hz polarity waveforms matching Ross et al. HDF5 layout."""
    rng = np.random.default_rng(seed)
    X = np.zeros((n, length), dtype=np.float32)
    Y = np.zeros((n,), dtype=np.int64)
    t = np.arange(length, dtype=np.float32)

    for i in range(n):
        cls = i % 2  # 0=Up (+1), 1=Down (-1)
        sign = 1.0 if cls == 0 else -1.0
        freq = float(rng.uniform(4.0, 14.0))
        decay = float(rng.uniform(20.0, 60.0))
        wf = rng.standard_normal(length).astype(np.float32) * 0.02
        m = t >= pick
        dt = t[m] - pick
        wf[m] += sign * np.exp(-dt / decay) * np.sin(2.0 * np.pi * freq * dt / 100.0)
        X[i] = wf
        Y[i] = cls
    return X, Y


def test_renderer_shapes_modes_and_exact_sign_symmetry():
    rng = np.random.default_rng(1)
    wf = torch.from_numpy(rng.standard_normal((4, 1, 256)).astype(np.float32))

    for mode in ("causal_diff", "high_gain", "local_norm"):
        r = MultiGainWiggleRenderer(img_h=192, img_w=256, band2_mode=mode)
        img = r(wf)
        assert img.shape == (4, 3, 192, 256)
        assert img.dtype == torch.float32
        assert torch.all(torch.isfinite(img))

    # Non-matching length resampling + 2D input
    r = MultiGainWiggleRenderer(img_h=192, img_w=256)
    img_resamp = r(torch.randn(2, 180))
    assert img_resamp.shape == (2, 3, 192, 256)

    # Exact vertical mirror symmetry under sign flip when pos_color == neg_color
    sym_r = MultiGainWiggleRenderer(
        img_h=192,
        img_w=256,
        pos_color=(0.5, 0.5, 0.5),
        neg_color=(0.5, 0.5, 0.5),
        normalize=False,
    )
    img_pos = sym_r(wf[:1])[0]   # (3, 192, 256)
    img_neg = sym_r(-wf[:1])[0]  # (3, 192, 256)
    # Check Band 0 interior (rows 1..62, skipping top/bottom 1px border)
    band0_pos = img_pos[:, 1:63, :]
    band0_neg_flipped = torch.flip(img_neg[:, 1:63, :], dims=[1])
    torch.testing.assert_close(band0_pos, band0_neg_flipped, atol=1e-5, rtol=1e-5)

    # uint8 visualization helper
    u8 = render_polarity_wiggle_uint8(wf[0, 0].numpy())
    assert u8.shape == (192, 256, 3) and u8.dtype == np.uint8


def test_dataset_hdf5_and_sh_coda_augmentation():
    X, Y = _make_synthetic_catalog(n=24, seed=2)

    with tempfile.TemporaryDirectory() as tmp:
        h5_path = Path(tmp) / "synth.hdf5"
        with h5py.File(h5_path, "w") as f:
            f.create_dataset("X", data=X)
            f.create_dataset("Y", data=Y)

        # Training dataset with 100% SH-coda on signal classes to verify pre-pick coda injection
        ds_sh = PolarityTrainDataset(
            h5_path=str(h5_path),
            noise_class_prob=0.0,
            sh_coda_prob=1.0,
            time_stretch_prob=0.5,
            random_shift_min=-12,
            random_shift_max=12,
            deterministic=True,
            deterministic_seed=11,
        )
        assert len(ds_sh) == 24
        x, lbl, onset, meta = ds_sh[0]
        assert x.shape == (1, 256)
        assert lbl.shape == (3,) and abs(float(lbl.sum()) - 1.0) < 1e-5
        assert onset.shape == (1, 256)
        assert meta[2].item() == 1.0  # SH coda flag set
        # Onset Gaussian peak matches reported pick_idx
        pick_idx = int(round(meta[1].item()))
        assert int(torch.argmax(onset[0]).item()) == pick_idx
        # Pre-pick window should contain non-trivial coda energy
        pre_rms = float(torch.sqrt(torch.mean(x[0, max(0, pick_idx - 64) : pick_idx] ** 2)).item())
        assert pre_rms > 0.01

        # Noise-only dataset should produce class 2 and all-zero onset targets
        ds_noi = PolarityTrainDataset(
            X=X,
            Y=Y,
            noise_class_prob=1.0,
            deterministic=True,
            deterministic_seed=12,
        )
        seen_coda_neg = False
        for i in range(len(ds_noi)):
            _, lbl_n, onset_n, meta_n = ds_noi[i]
            assert int(meta_n[0].item()) == 2
            assert int(torch.argmax(lbl_n).item()) == 2
            assert float(onset_n.abs().max().item()) == 0.0
            if meta_n[2].item() > 0.5:
                seen_coda_neg = True
        assert seen_coda_neg, "Expected coda-only hard negatives in Noise class"

        # Eval dataset determinism
        ds_ev = PolarityEvalDataset(h5_path=str(h5_path), sh_coda_prob=0.5, deterministic=True, deterministic_seed=99)
        a = ds_ev[3]
        b = ds_ev[3]
        torch.testing.assert_close(a[0], b[0])
        torch.testing.assert_close(a[1], b[1])
        torch.testing.assert_close(a[2], b[2])


def test_noisy_label_losses_and_error_audit():
    logits = torch.tensor([[3.0, -2.0, -2.0], [-2.0, 3.0, -2.0]], requires_grad=True)
    # Deliberately flipped soft target on sample 0
    targets = torch.tensor([[0.02, 0.96, 0.02], [0.02, 0.96, 0.02]])
    onset_logits = torch.randn(2, 1, 256, requires_grad=True)
    onset_target = torch.stack([make_onset_gaussian(256, 156.0), make_onset_gaussian(256, 148.0)], dim=0)

    for loss_type in ("sce", "gce", "kl"):
        crit = PolarityMultiTaskLoss(loss_type=loss_type, lambda_onset=0.5)
        out = crit(logits, onset_logits, targets, onset_target)
        assert torch.isfinite(out["loss"]) and out["loss"].item() > 0.0
        out["loss"].backward()
        assert logits.grad is not None and torch.all(torch.isfinite(logits.grad))
        logits.grad.zero_()
        onset_logits.grad.zero_()

    # Direct SCE & GCE modules
    assert torch.isfinite(SymmetricCrossEntropyLoss()(logits, targets))
    assert torch.isfinite(GeneralizedCrossEntropyLoss(q=0.5)(logits, targets))

    # Label error audit flags confident Up<->Down flips and skips Noise mismatches
    y_true = np.array([0, 1, 2, 0])
    y_probs = np.array([
        [0.03, 0.95, 0.02],  # confident Up->Down flip -> flagged
        [0.02, 0.96, 0.02],  # correct
        [0.95, 0.03, 0.02],  # Noise->Up -> ignored when only_polarity_flips=True
        [0.45, 0.50, 0.05],  # low confidence -> ignored
    ], dtype=np.float32)
    flagged = find_suspected_label_errors(y_true, y_probs, conf_threshold=0.90, only_polarity_flips=True)
    assert len(flagged) == 1 and flagged[0]["index"] == 0


def test_model_mc_dropout_calibration_causal_filter_and_viz():
    model = create_model(
        backbone_name="tiny_conv2d",
        pretrained=False,
        img_h=192,
        img_w=256,
        fpn_dim=64,
        transformer_layers=2,
        transformer_heads=4,
        dropout_rate=0.3,
        use_onset_head=True,
    )
    # Backbone + head parameter partition is exact and disjoint
    all_p = {id(p) for p in model.parameters()}
    bb_p = {id(p) for p in model.backbone_parameters()}
    hd_p = {id(p) for p in model.head_parameters()}
    assert bb_p.isdisjoint(hd_p) and (bb_p | hd_p) == all_p

    # Forward + backward pass
    x = torch.randn(3, 1, 256)
    cls_logits, onset_logits = model(x)
    assert cls_logits.shape == (3, 3)
    assert onset_logits is not None and onset_logits.shape == (3, 1, 256)
    assert len(model.last_attention_weights) == 2

    loss = cls_logits.pow(2).mean() + onset_logits.pow(2).mean()
    loss.backward()

    # MC-Dropout produces stochastic samples and valid UQ summary
    torch.manual_seed(0)
    uq = mc_dropout_predict(model, x[:1], mc_iters=20, chunk_size=10)
    assert uq["median_probs"].shape == (3,)
    assert uq["probs_mc"].shape == (20, 3)
    assert float(np.std(uq["probs_mc"])) > 1e-6, "Expected nonzero MC-Dropout variance"
    assert uq["cls_attention"] is not None and uq["cls_attention"].shape == (256,)
    assert uq["onset_prob"] is not None and uq["onset_prob"].shape == (256,)

    # Temperature calibration lowers NLL on overconfident logits
    rng = np.random.default_rng(5)
    raw_logits = rng.standard_normal((200, 3)).astype(np.float32) * 5.0
    labels = np.argmax(raw_logits, axis=1)
    # Inject 10% label noise so raw_logits are overconfident
    flip = rng.random(200) < 0.10
    labels[flip] = (labels[flip] + 1) % 3
    t_opt = fit_temperature(raw_logits, labels)
    assert t_opt > 1.0
    nll_before = F.cross_entropy(torch.from_numpy(raw_logits), torch.from_numpy(labels)).item()
    nll_after = F.cross_entropy(torch.from_numpy(raw_logits) / t_opt, torch.from_numpy(labels)).item()
    assert nll_after < nll_before
    ece = compute_ece(labels, F.softmax(torch.from_numpy(raw_logits) / t_opt, dim=-1).numpy())
    assert 0.0 <= ece <= 1.0

    # Strictly causal filter must have ZERO energy before an impulsive onset
    step_sig = np.zeros(1000, dtype=np.float32)
    step_sig[500:] = 1.0
    # Remove only pre-onset mean=0 -> test raw step via sosfilt directly
    filt = causal_bandpass(step_sig - np.mean(step_sig[:500]), sr=2000.0, freqmin=20.0, freqmax=400.0)
    # Note: causal_bandpass subtracts global mean, so test on zero-mean wavelet starting at 500
    wavelet = np.zeros(1000, dtype=np.float32)
    tw = np.arange(100, dtype=np.float32) / 2000.0
    pulse = np.sin(2.0 * np.pi * 80.0 * tw) * np.hanning(100)
    pulse -= pulse.mean()
    wavelet[500:600] = pulse
    filt_w = causal_bandpass(wavelet, sr=2000.0, freqmin=20.0, freqmax=400.0)
    assert np.max(np.abs(filt_w[:500])) < 1e-6, "Causal filter leaked acausal pre-ringing!"

    # High-rate Utah FORGE predictor interface
    predictor = PolarityPredictor(model, device="cpu", temperature=t_opt)
    res = predictor.predict(
        wavelet,
        pick_sample=500,
        sr=2000.0,
        window_pre_s=0.078,
        window_post_s=0.050,
        causal_freqmin=20.0,
        mc_iters=10,
    )
    assert res["pred_label"] in ("Up", "Down", "Noise")
    assert res["window"].shape == (256,)

    # Visualization outputs
    with tempfile.TemporaryDirectory() as tmp:
        p1 = Path(tmp) / "sample.png"
        p2 = Path(tmp) / "cm.png"
        p3 = Path(tmp) / "rel.png"
        plot_wiggle_and_prediction(
            res["window"],
            renderer=model.renderer,
            true_label=0,
            pred_label=res["pred_class"],
            probs=res["median_probs"],
            pick_idx=156.0,
            onset_prob=res["onset_prob"],
            cls_attention=res["cls_attention"],
            uq_info=res,
            save_path=p1,
        )
        plot_confusion_matrix(labels, np.argmax(raw_logits, axis=1), p2)
        plot_reliability_diagram(labels, F.softmax(torch.from_numpy(raw_logits) / t_opt, dim=-1).numpy(), p3)
        assert p1.exists() and p2.exists() and p3.exists()


def test_convnextv2_pico_backbone_shapes():
    try:
        import timm  # noqa: F401
    except ImportError:
        return
    model = create_model(
        backbone_name="convnextv2_pico.fcmae_ft_in1k",
        pretrained=False,
        img_h=192,
        img_w=256,
        fpn_dim=128,
        transformer_layers=2,
        transformer_heads=4,
        dropout_rate=0.25,
        use_onset_head=True,
    )
    x = torch.randn(2, 1, 256)
    cls_logits, onset_logits = model(x)
    assert cls_logits.shape == (2, 3)
    assert onset_logits is not None and onset_logits.shape == (2, 1, 256)
    assert model.last_attention_weights[-1].shape[-1] == 65  # 1 CLS + 64 stride-4 time tokens


def test_gpu_batched_augmentor_and_min_snr():
    X, Y = _make_synthetic_catalog(n=24, seed=7)
    snr = np.linspace(1.0, 20.0, 24, dtype=np.float32)

    with tempfile.TemporaryDirectory() as tmp:
        h5_path = Path(tmp) / "synth_snr.hdf5"
        with h5py.File(h5_path, "w") as f:
            f.create_dataset("X", data=X)
            f.create_dataset("Y", data=Y)
            f.create_dataset("snr", data=snr)

        ds_all = RawPolarityDataset(h5_path=str(h5_path))
        ds_hi = RawPolarityDataset(h5_path=str(h5_path), min_snr=10.0)
        assert len(ds_all) == 24
        assert 0 < len(ds_hi) < 24

    raw_x = torch.from_numpy(X[:16])
    raw_y = torch.from_numpy(Y[:16])

    # Training mode with 100% SH-coda injection
    aug_train = GPUPolarityAugmentor(
        training_mode=True,
        noise_class_prob=0.0,
        sh_coda_prob=1.0,
        time_stretch_prob=0.5,
        random_shift_min=-12,
        random_shift_max=12,
    )
    x_aug, lbl_aug, onset_aug, meta_aug = aug_train(raw_x, raw_y)
    assert x_aug.shape == (16, 1, 256)
    assert torch.all(torch.isfinite(x_aug))
    assert float(x_aug.abs().max().item()) <= 1.0 + 1e-5
    assert lbl_aug.shape == (16, 3)
    torch.testing.assert_close(lbl_aug.sum(dim=-1), torch.ones(16), atol=1e-5, rtol=1e-5)
    assert onset_aug.shape == (16, 1, 256)
    assert torch.all(meta_aug[:, 2] == 1.0)
    for i in range(16):
        pick_i = int(round(meta_aug[i, 1].item()))
        assert int(torch.argmax(onset_aug[i, 0]).item()) == pick_i
        pre_rms = float(torch.sqrt(torch.mean(x_aug[i, 0, max(0, pick_i - 64) : pick_i] ** 2)).item())
        assert pre_rms > 0.01

    # Noise class mode produces coda-only hard negatives and zero onset targets
    aug_noise = GPUPolarityAugmentor(training_mode=True, noise_class_prob=1.0)
    _, lbl_n, onset_n, meta_n = aug_noise(raw_x, raw_y)
    assert torch.all(meta_n[:, 0] == 2.0)
    assert torch.all(torch.argmax(lbl_n, dim=-1) == 2)
    assert float(onset_n.abs().max().item()) == 0.0
    assert torch.any(meta_n[:, 2] > 0.5), "Expected coda-only hard negatives"

    # Deterministic eval mode with seeded generator
    aug_eval = GPUPolarityAugmentor(training_mode=False, sh_coda_prob=0.5)
    g1 = torch.Generator().manual_seed(123)
    g2 = torch.Generator().manual_seed(123)
    a = aug_eval(raw_x, raw_y, generator=g1)
    b = aug_eval(raw_x, raw_y, generator=g2)
    torch.testing.assert_close(a[0], b[0])
    torch.testing.assert_close(a[1], b[1])
    torch.testing.assert_close(a[2], b[2])
    torch.testing.assert_close(a[3], b[3])

    # Clean no-noise-aug fast-path with native class 2 (Noise) preserved
    y_with_noise = raw_y.clone()
    y_with_noise[-4:] = 2
    aug_clean = GPUPolarityAugmentor(
        training_mode=True,
        noise_class_prob=0.0,
        min_smoothing=0.0,
        max_smoothing=0.0,
        amp_lf_max=0.0,
        amp_sig_max=0.0,
        amp_hf_max=0.0,
        sh_coda_prob=0.0,
        time_stretch_prob=0.0,
        random_shift_min=0,
        random_shift_max=0,
    )
    xc, lc, oc, mc = aug_clean(raw_x, y_with_noise)
    assert xc.shape == (16, 1, 256)
    assert torch.all(mc[-4:, 0] == 2.0)
    assert float(oc[-4:].abs().max().item()) == 0.0
    assert torch.all(lc.amax(dim=-1) == 1.0), "Expected exact one-hot labels when smoothing=0"
    assert torch.all(mc[:12, 1] == 156.0)

    # End-to-end model + loss backward pass on GPU-augmented batch
    model = create_model(backbone_name="tiny_conv2d", pretrained=False, fpn_dim=64)
    crit = PolarityMultiTaskLoss(loss_type="sce")
    cl, ol = model(x_aug)
    loss_dict = crit(cl, ol, lbl_aug, onset_aug)
    assert torch.isfinite(loss_dict["loss"])
    loss_dict["loss"].backward()


def test_multi_scale_renderer_and_cross_scale_model():
    # 1. MultiScaleWiggleRenderer shapes & exact sign-flip vertical symmetry
    renderer = MultiScaleWiggleRenderer(img_h=120, img_w=256, normalize=False)
    torch.manual_seed(7)
    wf = torch.randn(4, 1, 800) * 0.1
    wf[:, :, 400:460] += torch.sin(torch.linspace(0, 6.0 * np.pi, 60)).view(1, 1, -1)
    img_pos = renderer(wf)
    img_neg = renderer(-wf)
    assert img_pos.shape == (4, 3, 120, 256)
    assert torch.all(torch.isfinite(img_pos))

    # Exact symmetry when pos_color == neg_color (across micro+NFG, causal_area, signed_energy)
    for b2t, nfk in [("micro", 2.5), ("causal_area", 0.0), ("signed_energy", 0.0)]:
        sym_renderer = MultiScaleWiggleRenderer(
            img_h=120,
            img_w=256,
            gain_micro=1.0,
            band2_type=b2t,
            noise_floor_k=nfk,
            pos_color=(0.5, 0.5, 0.5),
            neg_color=(0.5, 0.5, 0.5),
            normalize=False,
        )
        a = sym_renderer(wf)
        b = sym_renderer(-wf)
        bh = 40
        for band in range(3):
            # Skip divider line at row 0 of bands 1 and 2
            r0 = band * bh + (1 if band > 0 else 0)
            r1 = (band + 1) * bh - (1 if band > 0 else 0)
            fa = a[:, :, r0:r1, :]
            fb = torch.flip(b[:, :, r0:r1, :], dims=[2])
            torch.testing.assert_close(fa, fb, atol=1e-4, rtol=1e-4)

    # 2. GPUPolarityAugmentor with 800-sample macro window, pre-ringing & 256-sample Medium onset target
    X, Y = _make_synthetic_catalog(n=16, seed=11)
    aug_ms = GPUPolarityAugmentor(
        training_mode=True,
        window_pre=400,
        window_post=400,
        onset_length=256,
        noise_class_prob=0.20,
        noise_class_pure_frac=0.50,
        noise_class_coda_frac=0.0,
        sh_coda_prob=0.0,
        time_stretch_prob=0.0,
        pre_ring_prob=0.5,
        preserve_iters=1,
        random_shift_min=-8,
        random_shift_max=8,
    )
    x_ms, lbl_ms, onset_ms, meta_ms = aug_ms(torch.from_numpy(X), torch.from_numpy(Y))
    assert x_ms.shape == (16, 1, 800)
    assert lbl_ms.shape == (16, 3)
    assert onset_ms.shape == (16, 1, 256)
    sig_idx = torch.where(meta_ms[:, 0] < 2.0)[0]
    assert len(sig_idx) > 0
    for i in sig_idx.tolist():
        pk = int(round(meta_ms[i, 1].item()))
        assert 0 <= pk < 256
        assert int(torch.argmax(onset_ms[i, 0]).item()) == pk

    # 3. Cross-Scale VisionPolarityPicker forward, backward, param split, and MC-Dropout UQ
    model = create_model(
        backbone_name="tiny_conv2d",
        pretrained=False,
        img_h=120,
        img_w=256,
        render_mode="multi_scale",
        fpn_dim=64,
        transformer_layers=2,
        transformer_heads=4,
    )
    all_p = {id(p) for p in model.parameters()}
    bb_p = {id(p) for p in model.backbone_parameters()}
    hd_p = {id(p) for p in model.head_parameters()}
    assert bb_p.isdisjoint(hd_p) and (bb_p | hd_p) == all_p

    cl, ol = model(x_ms[:4])
    assert cl.shape == (4, 3)
    assert ol is not None and ol.shape == (4, 1, 256)
    # 1 CLS token + 3 scales * 64 stride-4 tokens = 193
    assert model.last_attention_weights[-1].shape[-1] == 1 + 3 * 64

    crit = PolarityMultiTaskLoss(loss_type="kl")
    loss_dict = crit(cl, ol, lbl_ms[:4], onset_ms[:4])
    assert torch.isfinite(loss_dict["loss"])
    loss_dict["loss"].backward()

    uq = mc_dropout_predict(model, x_ms[:1], mc_iters=10, chunk_size=5)
    assert uq["median_probs"].shape == (3,)
    assert uq["cls_attention"] is not None and uq["cls_attention"].shape == (800,)
    assert uq["onset_prob"] is not None and uq["onset_prob"].shape == (256,)


if __name__ == "__main__":
    test_renderer_shapes_modes_and_exact_sign_symmetry()
    test_dataset_hdf5_and_sh_coda_augmentation()
    test_noisy_label_losses_and_error_audit()
    test_model_mc_dropout_calibration_causal_filter_and_viz()
    test_convnextv2_pico_backbone_shapes()
    test_gpu_batched_augmentor_and_min_snr()
    test_multi_scale_renderer_and_cross_scale_model()
    print("ALL TESTS PASSED")
