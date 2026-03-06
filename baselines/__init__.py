"""Baselines package for UAV-IR heart-rate estimation.

Unsupervised (signal-processing) methods:
    GREEN, ICA_POH, OMIT          — general rPPG adapted for IR
    IR_MEAN_FFT, IR_DIFF          — IR-native signal processing baselines

Supervised (deep learning) method:
    iBVPNet / iBVPNetBaseline      — IR-native 3D conv encoder–decoder

Utilities:
    BaselineDataset               — loads from global dataset-level cache
    evaluate_baseline             — evaluation loop for unsupervised methods
    compute_metrics, print_metrics
    iBVPNetTrainer                — train / validate / test for iBVPNet
"""

from .unsupervised import (
    BaseRPPGMethod,
    GREEN,
    ICA_POH,
    OMIT,
    IR_MEAN_FFT,
    IR_DIFF,
)

from .supervised import (
    BaseSupervisedMethod,
    iBVPNet,
    iBVPNetBaseline,
)

from .loss import NegPearsonLoss, HRMSELoss

from .dataset import BaselineDataset
from .evaluate import evaluate_baseline, compute_metrics, print_metrics
from .trainer import iBVPNetTrainer

__all__ = [
    # Unsupervised
    "BaseRPPGMethod",
    "GREEN",
    "ICA_POH",
    "OMIT",
    "IR_MEAN_FFT",
    "IR_DIFF",
    # Supervised
    "BaseSupervisedMethod",
    "iBVPNet",
    "iBVPNetBaseline",
    # Loss
    "NegPearsonLoss",
    "HRMSELoss",
    # Utilities
    "BaselineDataset",
    "evaluate_baseline",
    "compute_metrics",
    "print_metrics",
    "iBVPNetTrainer",
]
