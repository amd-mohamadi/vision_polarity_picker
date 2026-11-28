"""Label-noise-robust classification losses and auxiliary onset localization loss.

The Ross et al. (2018) Southern California polarity dataset contains ~3–4% mislabeled
picks, which creates an effective ~96% accuracy ceiling under standard cross-entropy and
causes overconfident errors. Symmetric Cross-Entropy (SCE; Wang et al., ICCV 2019) and
Generalized Cross-Entropy (GCE; Zhang & Sabuncu, NeurIPS 2018) bound the gradient from
mislabeled examples while keeping sharp learning on clean picks and better-calibrated
uncertainty estimates for downstream Bayesian focal mechanism inversion.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

LossType = Literal["sce", "gce", "kl"]


class SymmetricCrossEntropyLoss(nn.Module):
    """Symmetric Cross-Entropy (CE + Reverse CE) supporting soft target distributions.

    ``L = alpha * H(q, p) + beta * H(p, q)``
    where ``q`` is the (possibly label-smoothed) target distribution and ``p = softmax(logits)``.
    The bounded Reverse Cross-Entropy term ``H(p, q)`` prevents noisy/flipped polarity labels
    from dominating gradients.
    """

    def __init__(self, alpha: float = 1.0, beta: float = 0.5, eps: float = 1e-4):
        super().__init__()
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.eps = float(eps)

    def forward(self, logits: torch.Tensor, target_probs: torch.Tensor) -> torch.Tensor:
        log_p = F.log_softmax(logits.float(), dim=-1)
        p = log_p.exp().clamp(min=1e-7, max=1.0)
        q = target_probs.float().clamp(min=self.eps, max=1.0)

        ce = -(target_probs.float() * log_p).sum(dim=-1)
        rce = -(p * torch.log(q)).sum(dim=-1)
        return (self.alpha * ce + self.beta * rce).mean()


class GeneralizedCrossEntropyLoss(nn.Module):
    """Generalized Cross-Entropy (truncated Box-Cox / q-loss) for noisy labels."""

    def __init__(self, q: float = 0.5):
        super().__init__()
        if not (0.0 < q <= 1.0):
            raise ValueError(f"q must be in (0, 1], got {q}")
        self.q = float(q)

    def forward(self, logits: torch.Tensor, target_probs: torch.Tensor) -> torch.Tensor:
        p = F.softmax(logits.float(), dim=-1).clamp(min=1e-7, max=1.0)
        # Soft-target weighted probability assigned to target distribution
        p_t = (p * target_probs.float()).sum(dim=-1).clamp(min=1e-7, max=1.0)
        loss = (1.0 - p_t.pow(self.q)) / self.q
        return loss.mean()


class PolarityMultiTaskLoss(nn.Module):
    """Combined label-noise-robust polarity classification + auxiliary onset localization loss.

    Parameters
    ----------
    loss_type : {"sce", "gce", "kl"}
        Classification loss family. Default ``"sce"`` is robust to ~3–5% SCSN label noise.
    sce_alpha, sce_beta : float
        Weights for forward CE and reverse CE in ``SymmetricCrossEntropyLoss``.
    gce_q : float
        Exponent ``q`` when ``loss_type="gce"``.
    lambda_onset : float
        Weight for the auxiliary 1D Gaussian P/SH onset localization head.
    onset_pos_weight : float
        Positive-class weighting in onset BCE to balance the narrow Gaussian peak (~8 px)
        against the 256-pixel background.
    """

    def __init__(
        self,
        loss_type: LossType = "sce",
        sce_alpha: float = 1.0,
        sce_beta: float = 0.5,
        gce_q: float = 0.5,
        lambda_onset: float = 0.5,
        onset_pos_weight: float = 6.0,
    ):
        super().__init__()
        if loss_type not in ("sce", "gce", "kl"):
            raise ValueError(f"Unsupported loss_type={loss_type!r}")
        self.loss_type = loss_type
        self.lambda_onset = float(lambda_onset)
        self.onset_pos_weight = float(onset_pos_weight)

        if loss_type == "sce":
            self.cls_loss_fn: nn.Module = SymmetricCrossEntropyLoss(alpha=sce_alpha, beta=sce_beta)
        elif loss_type == "gce":
            self.cls_loss_fn = GeneralizedCrossEntropyLoss(q=gce_q)
        else:
            self.cls_loss_fn = nn.Identity()

    def forward(
        self,
        class_logits: torch.Tensor,
        onset_logits: torch.Tensor | None,
        target_probs: torch.Tensor,
        onset_target: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if self.loss_type == "kl":
            log_p = F.log_softmax(class_logits.float(), dim=-1)
            cls_loss = F.kl_div(log_p, target_probs.float(), reduction="batchmean")
        else:
            cls_loss = self.cls_loss_fn(class_logits, target_probs)

        if onset_logits is not None and onset_target is not None and self.lambda_onset > 0.0:
            # Weighted BCE against soft 1D Gaussian target (all-zeros for Noise class)
            target_f = onset_target.float()
            weight = 1.0 + (self.onset_pos_weight - 1.0) * target_f
            onset_loss = F.binary_cross_entropy_with_logits(
                onset_logits.float(),
                target_f,
                weight=weight,
                reduction="mean",
            )
        else:
            onset_loss = torch.zeros((), device=class_logits.device, dtype=torch.float32)

        total = cls_loss + self.lambda_onset * onset_loss
        return {
            "loss": total,
            "cls_loss": cls_loss,
            "onset_loss": onset_loss,
        }


def find_suspected_label_errors(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    conf_threshold: float = 0.85,
    only_polarity_flips: bool = True,
) -> list[dict]:
    """Identify high-confidence disagreements likely caused by noisy catalog labels.

    Useful for auditing the ~3–4% mislabeled Southern California picks rather than
    treating them all as model errors.

    Returns a list of dicts sorted by predicted confidence descending.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_probs = np.asarray(y_probs, dtype=np.float32)
    y_pred = np.argmax(y_probs, axis=1)
    conf = np.max(y_probs, axis=1)

    flagged: list[dict] = []
    for idx in range(len(y_true)):
        t = int(y_true[idx])
        p = int(y_pred[idx])
        c = float(conf[idx])
        if t == p or c < conf_threshold:
            continue
        if only_polarity_flips and not (t in (0, 1) and p in (0, 1)):
            continue
        flagged.append(
            {
                "index": idx,
                "catalog_label": t,
                "pred_label": p,
                "pred_conf": c,
                "catalog_prob": float(y_probs[idx, t]),
                "probs": y_probs[idx].tolist(),
            }
        )

    flagged.sort(key=lambda d: d["pred_conf"], reverse=True)
    return flagged
