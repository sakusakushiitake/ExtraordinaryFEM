"""Axisymmetric plasma equipment modelling on a local computer."""
import os
if "OMP_NUM_THREADS" not in os.environ:
    try:
        import psutil
        _cores = psutil.cpu_count(logical=False) or os.cpu_count() or 4
    except Exception:
        _cores = os.cpu_count() or 4
    os.environ["OMP_NUM_THREADS"] = str(max(4, min(32, _cores)))
from .project import AutoContinuationError, Project, VERSION as __version__, capabilities
from .result import Result
from .config import ArNIonRates, Model, ar_n2_physics

from .edge import EdgeResult, EdgeStudy
from .swarm import SwarmStudy
from .nonlinear import Layer, LayerStudy
from .arn import ArNRates, ArNState
from .pulse import Pulse, PulseStepError
from .mixtures import ElectronMixture, MixtureStudy
from .ammonia import AmmoniaExposure

__all__ = ["AutoContinuationError", "SwarmStudy", "EdgeResult", "EdgeStudy", "Model", "Project", "Result",
           "ar_n2_physics", "capabilities", "Layer", "LayerStudy", "ArNRates", "ArNIonRates", "ArNState", "Pulse",
           "PulseStepError", "ElectronMixture", "MixtureStudy", "AmmoniaExposure", "__version__"]
