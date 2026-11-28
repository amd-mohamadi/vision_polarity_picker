"""VisionPolarityPicker: Vision-based seismic P and SH polarity picking with UQ."""

from VisionPolarityPicker.dataset import (
    CLASS_NAMES,
    PolarityEvalDataset,
    PolarityTrainDataset,
    make_onset_gaussian,
)
from VisionPolarityPicker.losses import (
    GeneralizedCrossEntropyLoss,
    PolarityMultiTaskLoss,
    SymmetricCrossEntropyLoss,
    find_suspected_label_errors,
)
from VisionPolarityPicker.model import (
    TinyConv2DBackbone,
    VisionPolarityPicker,
    create_model,
)
from VisionPolarityPicker.render import (
    MultiGainWiggleRenderer,
    render_polarity_wiggle_uint8,
)
from VisionPolarityPicker.uq import (
    PolarityPredictor,
    causal_bandpass,
    compute_ece,
    enable_mc_dropout,
    extract_cls_attention,
    fit_temperature,
    mc_dropout_predict,
)

__all__ = [
    "CLASS_NAMES",
    "MultiGainWiggleRenderer",
    "render_polarity_wiggle_uint8",
    "PolarityTrainDataset",
    "PolarityEvalDataset",
    "make_onset_gaussian",
    "SymmetricCrossEntropyLoss",
    "GeneralizedCrossEntropyLoss",
    "PolarityMultiTaskLoss",
    "find_suspected_label_errors",
    "TinyConv2DBackbone",
    "VisionPolarityPicker",
    "create_model",
    "PolarityPredictor",
    "causal_bandpass",
    "compute_ece",
    "enable_mc_dropout",
    "extract_cls_attention",
    "fit_temperature",
    "mc_dropout_predict",
]

__version__ = "0.1.0"
