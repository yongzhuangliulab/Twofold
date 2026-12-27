"""Twofold: integration of spatial transcriptomics and mass spectrometry imaging (MSI).

integrate               Twofold, a joint representation trained on all sections of a tissue
integrate_single        Twofold-S, the version for one section, without a network
msi_specific_signals    test for MSI features with spatial structure that the transcriptome does not explain
"""
from .data import Section
from .model import Representation, integrate, integrate_single
from .signals import SignalResult, msi_specific_signals

__version__ = "1.0.0"
__all__ = ["Section", "Representation", "SignalResult", "integrate", "integrate_single", "msi_specific_signals"]
