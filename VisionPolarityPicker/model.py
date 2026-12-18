"""VisionPolarityPicker: GPU-rendered 2D Vision Backbone + Row-Preserving 1D FPN + CLS Transformer.

Merges the strengths of ``phase_picker`` and ``polarity_picker``:
1. **In-graph GPU Multi-Gain Variable-Area RGB Renderer** (``MultiGainWiggleRenderer``):
   Converts ``(B, 1, L)`` waveforms into ``(B, 3, 192, 256)`` 3-band RGB images on GPU.
2. **Pretrained 2D Vision Backbone** (default ``convnextv2_pico.fcmae_ft_in1k`` via ``timm``,
   plus a lightweight ``"tiny_conv2d"`` offline/unit-test backbone).
3. **Row-Preserving Vertical Collapse + Top-Down 1D FPN**:
   Preserves all 3 gain/derivative bands explicitly at every pyramid stage and fuses them
   to **stride-4** (``64`` time tokens for ``L=256`` — 2x finer temporal resolution than
   the old 8x max-pooled 1D encoder, protecting sharp 2–4 sample first breaks).
4. **CLS-Token Transformer Encoder + Dropout MLP Classifier**:
   Retains interpretable ``CLS -> time`` attention maps (``self.last_attention_weights``)
   and **PoViT-UQ Monte Carlo Dropout** uncertainty quantification.
5. **Auxiliary 1D Onset Localization Head**:
   Supervises the exact shifted ``pick_idx`` so the backbone locks onto the P/SH onset
   even under pick jitter and pre-arrival P-wave coda.
"""

from __future__ import annotations

import math

from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

from VisionPolarityPicker.render import Band2Mode, MultiGainWiggleRenderer, MultiScaleWiggleRenderer

RenderMode = Literal["multi_gain", "multi_scale"]


class ResBlock1D(nn.Module):
    """Lightweight residual 1D convolutional block along the horizontal time axis."""

    def __init__(self, in_ch: int, out_ch: int, k: int = 5, dilation: int = 1):
        super().__init__()
        pad = (k // 2) * dilation
        groups = 8 if out_ch % 8 == 0 else (4 if out_ch % 4 == 0 else 1)
        self.conv1 = nn.Conv1d(in_ch, out_ch, k, padding=pad, dilation=dilation, bias=False)
        self.gn1 = nn.GroupNorm(groups, out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, k, padding=pad, dilation=dilation, bias=False)
        self.gn2 = nn.GroupNorm(groups, out_ch)
        self.skip = nn.Conv1d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return F.gelu(h + self.skip(x))


class MultiHeadSelfAttention(nn.Module):
    """Multi-head self-attention returning both output and attention weights."""

    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.1):
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim={embed_dim} must be divisible by num_heads={num_heads}")
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        self.qkv_proj = nn.Linear(embed_dim, 3 * embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.scale = self.head_dim ** -0.5

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        qkv = self.qkv_proj(x).reshape(B, T, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn_drop = self.dropout(attn)

        out = (attn_drop @ v).transpose(1, 2).reshape(B, T, self.embed_dim)
        out = self.out_proj(out)
        return out, attn


class TransformerEncoderLayer(nn.Module):
    """Pre-norm Transformer encoder layer with explicit attention weight return."""

    def __init__(self, embed_dim: int, num_heads: int, ff_dim: int, dropout: float = 0.2):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.self_attn = MultiHeadSelfAttention(embed_dim, num_heads, dropout=dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.ff = nn.Sequential(
            nn.Linear(embed_dim, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, embed_dim),
            nn.Dropout(dropout),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        attn_out, attn_w = self.self_attn(self.norm1(x))
        x = x + self.dropout(attn_out)
        x = x + self.dropout(self.ff(self.norm2(x)))
        return x, attn_w


class TransformerEncoder(nn.Module):
    """Stack of Transformer encoder layers returning per-layer attention maps."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        ff_dim: int,
        num_layers: int,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.layers = nn.ModuleList(
            [TransformerEncoderLayer(embed_dim, num_heads, ff_dim, dropout) for _ in range(num_layers)]
        )
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor]]:
        attns: list[torch.Tensor] = []
        for layer in self.layers:
            x, attn_w = layer(x)
            attns.append(attn_w)
        return self.norm(x), attns


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding with Dropout."""

    def __init__(self, embed_dim: int, max_len: int = 1024, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, embed_dim)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, embed_dim, 2, dtype=torch.float32) * (-math.log(10000.0) / embed_dim))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(x + self.pe[:, : x.size(1), :])


class _TinyFeatureInfo:
    def __init__(self, channels: list[int]):
        self._channels = channels

    def channels(self) -> list[int]:
        return list(self._channels)


class TinyConv2DBackbone(nn.Module):
    """Lightweight 4-stage pure-PyTorch 2D CNN backbone (strides 4, 8, 16, 32).

    Matches ``timm``'s ``features_only=True`` API so the full ``VisionPolarityPicker``
    pipeline can be tested and benchmarked offline or on CPU without ``timm`` downloads.
    """

    def __init__(self, channels: tuple[int, int, int, int] = (32, 64, 128, 192)):
        super().__init__()
        c0, c1, c2, c3 = channels
        self.feature_info = _TinyFeatureInfo([c0, c1, c2, c3])

        self.stage0 = nn.Sequential(
            nn.Conv2d(3, c0, kernel_size=4, stride=4, padding=0, bias=False),
            nn.GroupNorm(8, c0),
            nn.GELU(),
            nn.Conv2d(c0, c0, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, c0),
            nn.GELU(),
        )
        self.stage1 = self._down_stage(c0, c1)
        self.stage2 = self._down_stage(c1, c2)
        self.stage3 = self._down_stage(c2, c3)

    @staticmethod
    def _down_stage(in_ch: int, out_ch: int) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(8, out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        f0 = self.stage0(x)
        f1 = self.stage1(f0)
        f2 = self.stage2(f1)
        f3 = self.stage3(f2)
        return [f0, f1, f2, f3]


class VisionPolarityPicker(nn.Module):
    """Vision-based seismic P/SH polarity picker with MC-Dropout UQ and onset localization.

    Parameters
    ----------
    backbone_name : str
        Any ``timm`` vision backbone supporting ``features_only=True`` (default
        ``"convnextv2_pico.fcmae_ft_in1k"``), or ``"tiny_conv2d"`` for the built-in
        pure-PyTorch 4-stage CNN.
    pretrained : bool
        Load ImageNet pretrained weights when using a ``timm`` backbone.
    num_classes : int
        Number of output classes (default ``3``: ``0=Up, 1=Down, 2=Noise``).
    img_h, img_w : int
        Rendered wiggle image height (divisible by 3) and width.
    gain_mid : float
        Clipped gain for Band 1 in the wiggle renderer.
    band2_mode : {"causal_diff", "high_gain", "local_norm"}
        Band 2 representation in the wiggle renderer.
    gain_band2 : float | None
        Optional clipped gain override for Band 2.
    fpn_dim : int
        Channel width of the row-collapsed 1D FPN and Transformer sequence tokens.
    transformer_layers : int
        Number of Transformer encoder layers over the stride-4 time tokens.
    transformer_heads : int
        Number of attention heads in the Transformer.
    dropout_rate : float
        Dropout probability in Transformer & classifier MLP (active during MC-Dropout UQ).
    use_onset_head : bool
        If ``True``, include the auxiliary 1D onset localization head predicting ``(B, 1, W)``.
    """

    def __init__(
        self,
        backbone_name: str = "convnextv2_pico.fcmae_ft_in1k",
        pretrained: bool = True,
        num_classes: int = 3,
        img_h: int = 192,
        img_w: int = 256,
        render_mode: RenderMode = "multi_gain",
        gain_mid: float = 5.0,
        band2_mode: Band2Mode = "causal_diff",
        gain_band2: float | None = None,
        macro_len: int = 800,
        med_len: int = 256,
        micro_len: int = 128,
        gain_micro: float = 2.0,
        ms_band2: str = "micro",
        noise_floor_k: float = 0.0,
        stroke: float = 0.85,
        fill_alpha: float = 0.55,
        fpn_dim: int = 128,
        n_bands: int = 3,
        transformer_layers: int = 2,
        transformer_heads: int = 4,
        dropout_rate: float = 0.25,
        use_onset_head: bool = True,
        drop_path_rate: float = 0.1,
    ):
        super().__init__()
        if render_mode not in ("multi_gain", "multi_scale"):
            raise ValueError(f"Unsupported render_mode={render_mode!r}")
        self.backbone_name = backbone_name
        self.render_mode: RenderMode = render_mode
        self.num_classes = int(num_classes)
        self.img_h = int(img_h)
        self.img_w = int(img_w)
        self.fpn_dim = int(fpn_dim)
        self.n_bands = int(n_bands)
        self.use_cls_pooling = True
        self.use_onset_head = bool(use_onset_head)
        self.last_attention_weights: list[torch.Tensor] = []

        if self.render_mode == "multi_scale":
            self.renderer: MultiGainWiggleRenderer = MultiScaleWiggleRenderer(
                img_h=img_h,
                img_w=img_w,
                macro_len=macro_len,
                med_len=med_len,
                micro_len=micro_len,
                gain_micro=gain_micro,
                band2_type=ms_band2,
                noise_floor_k=noise_floor_k,
                stroke=stroke,
                fill_alpha=fill_alpha,
                normalize=True,
            )
        else:
            self.renderer = MultiGainWiggleRenderer(
                img_h=img_h,
                img_w=img_w,
                gain_mid=gain_mid,
                band2_mode=band2_mode,
                gain_band2=gain_band2,
                stroke=stroke,
                fill_alpha=fill_alpha,
                normalize=True,
            )

        if backbone_name == "tiny_conv2d":
            self.backbone: nn.Module = TinyConv2DBackbone()
            chs = self.backbone.feature_info.channels()
        else:
            try:
                import timm
            except ImportError as exc:
                raise ImportError(
                    f"Backbone {backbone_name!r} requires `timm` (`pip install timm`), "
                    "or use `backbone_name='tiny_conv2d'` for the built-in CNN."
                ) from exc

            try:
                self.backbone = timm.create_model(
                    backbone_name,
                    pretrained=pretrained,
                    features_only=True,
                    drop_path_rate=drop_path_rate,
                )
            except TypeError:
                # Some timm backbones do not accept drop_path_rate
                self.backbone = timm.create_model(
                    backbone_name,
                    pretrained=pretrained,
                    features_only=True,
                )
            chs = self.backbone.feature_info.channels()

        self.n_stages = len(chs)

        if self.render_mode == "multi_scale":
            # Per-band vertical collapse preserving Upper (+Up) vs Lower (-Down) halves inside each scale.
            # Each band yields (4 * C, W_s) -> independent top-down 1D FPN per scale, then cross-scale Transformer.
            self.laterals = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Conv1d(c * 4, fpn_dim, kernel_size=1, bias=False),
                        nn.GroupNorm(8, fpn_dim),
                        nn.GELU(),
                    )
                    for c in chs
                ]
            )
            self.scale_embed = nn.Parameter(torch.zeros(1, self.n_bands, 1, fpn_dim))
            nn.init.normal_(self.scale_embed, mean=0.0, std=0.02)
        else:
            # Row-preserving vertical collapse: keeps [1x, 5x, causal_diff] bands separate at every stage
            self.laterals = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Conv1d(c * 2 * self.n_bands, fpn_dim, kernel_size=1, bias=False),
                        nn.GroupNorm(8, fpn_dim),
                        nn.GELU(),
                    )
                    for c in chs
                ]
            )
            self.scale_embed = None
        self.fpn_blocks = nn.ModuleList([ResBlock1D(fpn_dim, fpn_dim, k=5) for _ in range(self.n_stages)])

        # CLS-token Transformer operating on stride-4 time tokens (64 tokens for W=256)
        self.pos_encoder = PositionalEncoding(fpn_dim, max_len=max(256, img_w), dropout=dropout_rate)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, fpn_dim))
        nn.init.normal_(self.cls_token, mean=0.0, std=0.02)

        self.transformer = TransformerEncoder(
            embed_dim=fpn_dim,
            num_heads=transformer_heads,
            ff_dim=fpn_dim * 4,
            num_layers=transformer_layers,
            dropout=dropout_rate,
        )

        # Classifier MLP with Dropout (for PoViT-UQ Monte Carlo Dropout)
        self.classifier = nn.Sequential(
            nn.Linear(fpn_dim, fpn_dim // 2),
            nn.LayerNorm(fpn_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(fpn_dim // 2, fpn_dim // 4),
            nn.LayerNorm(fpn_dim // 4),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(fpn_dim // 4, num_classes),
        )

        # Auxiliary 1D onset localization head: upsamples stride-4 FPN features to full width W
        if self.use_onset_head:
            self.onset_up1 = ResBlock1D(fpn_dim, 64, k=5)
            self.onset_up2 = ResBlock1D(64, 32, k=5)
            self.onset_head = nn.Conv1d(32, 1, kernel_size=1)

    def _collapse_rows(self, feat: torch.Tensor) -> torch.Tensor:
        w = feat.shape[-1]
        avg = F.adaptive_avg_pool2d(feat, (self.n_bands, w))
        mx = F.adaptive_max_pool2d(feat, (self.n_bands, w))
        return torch.cat([avg, mx], dim=1).flatten(1, 2)

    def _collapse_rows_per_band(self, feat: torch.Tensor) -> torch.Tensor:
        """Collapse each vertical perspective band while keeping Upper (+Up) vs Lower (-Down) halves separate.

        Returns shape ``(B * n_bands, 4 * C, W_s)`` so each temporal scale runs its own
        aligned 1D FPN without mixing mismatched timestamps across Macro / Medium / Micro.
        """
        B, C, _, w = feat.shape
        # Pool to 2 vertical halves per band (top half = positive excursions, bottom half = negative)
        avg = F.adaptive_avg_pool2d(feat, (self.n_bands * 2, w)).view(B, C, self.n_bands, 2, w)
        mx = F.adaptive_max_pool2d(feat, (self.n_bands * 2, w)).view(B, C, self.n_bands, 2, w)
        # (B, n_bands, 2_pool, 2_half, C, w) -> (B * n_bands, 4 * C, w)
        combined = torch.stack([avg, mx], dim=2).permute(0, 3, 2, 4, 1, 5).reshape(B * self.n_bands, 4 * C, w)
        return combined

    def render(self, x: torch.Tensor, normalize: bool = False) -> torch.Tensor:
        """Render waveform tensor ``(B, 1, L)`` or ``(B, L)`` into RGB image ``(B, 3, H, W)``."""
        return self.renderer(x, normalize=normalize)

    def backbone_parameters(self):
        """Yield parameters belonging to the pretrained 2D vision backbone."""
        return self.backbone.parameters()

    def head_parameters(self):
        """Yield parameters outside the 2D vision backbone (FPN, Transformer, heads)."""
        backbone_ids = {id(p) for p in self.backbone.parameters()}
        for p in self.parameters():
            if id(p) not in backbone_ids:
                yield p

    def forward(
        self,
        x: torch.Tensor,
        *,
        is_image: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Forward pass.

        Parameters
        ----------
        x : Tensor
            Either raw waveforms ``(B, 1, L)`` / ``(B, L)`` (default) or pre-rendered
            normalized RGB images ``(B, 3, H, W)`` when ``is_image=True``.

        Returns
        -------
        class_logits : Tensor, shape ``(B, num_classes)``
        onset_logits : Tensor | None, shape ``(B, 1, W)`` if ``use_onset_head=True``
        """
        img = x if is_image else self.renderer(x, normalize=True)
        B, _, _, W = img.shape

        feats = self.backbone(img)

        if self.render_mode == "multi_scale":
            lat = [proj(self._collapse_rows_per_band(f)) for proj, f in zip(self.laterals, feats)]
            p = self.fpn_blocks[-1](lat[-1])
            for i in range(self.n_stages - 2, -1, -1):
                p = F.interpolate(p, size=lat[i].shape[-1], mode="linear", align_corners=False)
                p = self.fpn_blocks[i](p + lat[i])

            T_band = p.shape[-1]
            p_bands = p.view(B, self.n_bands, self.fpn_dim, T_band)  # (B, 3, D, W/4)

            # Auxiliary onset localization on the Medium perspective band (index 1, 1.28 s @ 200 Hz)
            onset_logits: torch.Tensor | None = None
            if self.use_onset_head:
                p_med = p_bands[:, 1]
                h = F.interpolate(p_med, size=W // 2, mode="linear", align_corners=False)
                h = self.onset_up1(h)
                h = F.interpolate(h, size=W, mode="linear", align_corners=False)
                h = self.onset_up2(h)
                onset_logits = self.onset_head(h)

            # Cross-Scale Transformer: add shared relative-time PE per scale + learned scale embedding
            seq_bands = p_bands.permute(0, 1, 3, 2)  # (B, 3, T_band, D)
            seq_flat = self.pos_encoder(seq_bands.reshape(B * self.n_bands, T_band, self.fpn_dim))
            seq_bands = seq_flat.view(B, self.n_bands, T_band, self.fpn_dim) + self.scale_embed
            seq = seq_bands.reshape(B, self.n_bands * T_band, self.fpn_dim)  # (B, 3*T_band, D)
        else:
            lat = [proj(self._collapse_rows(f)) for proj, f in zip(self.laterals, feats)]

            # Top-down 1D FPN fusion down to highest-resolution stage (stride-4 -> W/4 tokens)
            p = self.fpn_blocks[-1](lat[-1])
            for i in range(self.n_stages - 2, -1, -1):
                p = F.interpolate(p, size=lat[i].shape[-1], mode="linear", align_corners=False)
                p = self.fpn_blocks[i](p + lat[i])

            # Auxiliary onset localization curve at full pixel width W
            onset_logits = None
            if self.use_onset_head:
                h = F.interpolate(p, size=W // 2, mode="linear", align_corners=False)
                h = self.onset_up1(h)
                h = F.interpolate(h, size=W, mode="linear", align_corners=False)
                h = self.onset_up2(h)
                onset_logits = self.onset_head(h)

            # CLS-token Transformer over stride-4 temporal tokens
            seq = p.permute(0, 2, 1)  # (B, T, fpn_dim)
            seq = self.pos_encoder(seq)

        cls = self.cls_token.expand(B, -1, -1)
        seq_with_cls = torch.cat([cls, seq], dim=1)

        transformed, attn_weights = self.transformer(seq_with_cls)
        self.last_attention_weights = attn_weights

        cls_feat = transformed[:, 0, :]
        class_logits = self.classifier(cls_feat)
        return class_logits, onset_logits

    @torch.no_grad()
    def predict_proba(
        self,
        x: torch.Tensor,
        temperature: float = 1.0,
        *,
        is_image: bool = False,
    ) -> torch.Tensor:
        """Deterministic class probabilities with temperature scaling."""
        if temperature <= 0.0:
            raise ValueError(f"temperature must be > 0, got {temperature}")
        self.eval()
        logits, _ = self.forward(x, is_image=is_image)
        return F.softmax(logits.float() / float(temperature), dim=-1)


def create_model(
    backbone_name: str = "convnextv2_pico.fcmae_ft_in1k",
    pretrained: bool = True,
    num_classes: int = 3,
    img_h: int = 192,
    img_w: int = 256,
    render_mode: RenderMode = "multi_gain",
    gain_mid: float = 5.0,
    band2_mode: Band2Mode = "causal_diff",
    macro_len: int = 800,
    med_len: int = 256,
    micro_len: int = 128,
    gain_micro: float = 2.0,
    ms_band2: str = "micro",
    noise_floor_k: float = 0.0,
    fpn_dim: int = 128,
    transformer_layers: int = 2,
    transformer_heads: int = 4,
    dropout_rate: float = 0.25,
    use_onset_head: bool = True,
    drop_path_rate: float = 0.1,
) -> VisionPolarityPicker:
    """Factory function to build a ``VisionPolarityPicker`` instance."""
    return VisionPolarityPicker(
        backbone_name=backbone_name,
        pretrained=pretrained,
        num_classes=num_classes,
        img_h=img_h,
        img_w=img_w,
        render_mode=render_mode,
        gain_mid=gain_mid,
        band2_mode=band2_mode,
        macro_len=macro_len,
        med_len=med_len,
        micro_len=micro_len,
        gain_micro=gain_micro,
        ms_band2=ms_band2,
        noise_floor_k=noise_floor_k,
        fpn_dim=fpn_dim,
        transformer_layers=transformer_layers,
        transformer_heads=transformer_heads,
        dropout_rate=dropout_rate,
        use_onset_head=use_onset_head,
        drop_path_rate=drop_path_rate,
    )
