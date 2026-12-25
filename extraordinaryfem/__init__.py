"""Axisymmetric plasma equipment modelling on a local computer."""
import os
from importlib import import_module
if "OMP_NUM_THREADS" not in os.environ:
    try:
        import psutil
        _cores = psutil.cpu_count(logical=False) or os.cpu_count() or 4
    except Exception:
        _cores = os.cpu_count() or 4
    os.environ["OMP_NUM_THREADS"] = str(max(4, min(32, _cores)))

# Keep schema imports independent of the native solver and application modules.
_EXPORTS = {
    "AutoContinuationError": ("continuation", "AutoContinuationError"),
    "Project": ("project", "Project"),
    "__version__": ("project", "VERSION"),
    "capabilities": ("project", "capabilities"),
    "Result": ("result", "Result"),
    "ArNIonRates": ("config", "ArNIonRates"),
    "Model": ("config", "Model"),
    "ar_n2_physics": ("config", "ar_n2_physics"),
    "EdgeResult": ("edge", "EdgeResult"),
    "EdgeStudy": ("edge", "EdgeStudy"),
    "SwarmStudy": ("swarm", "SwarmStudy"),
    "Layer": ("nonlinear", "Layer"),
    "LayerStudy": ("nonlinear", "LayerStudy"),
    "ArNRates": ("arn", "ArNRates"),
    "ArNState": ("arn", "ArNState"),
    "Pulse": ("pulse", "Pulse"),
    "PulseStepError": ("pulse", "PulseStepError"),
    "ElectronMixture": ("mixtures", "ElectronMixture"),
    "MixtureStudy": ("mixtures", "MixtureStudy"),
    "AmmoniaExposure": ("ammonia", "AmmoniaExposure"),
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module, attr = _EXPORTS[name]
    value = getattr(import_module(f".{module}", __name__), attr)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | _EXPORTS.keys())
