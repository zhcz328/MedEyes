from .grn import GazeGuidedReasoningNavigator, ExplorationMode, GRNState
from .cvs import ConfidenceValueSampler, CVSConfig


def __getattr__(name):
    # GRN/CVS are standalone and do not require pretrained-model dependencies.
    from importlib import import_module

    wrappers = {
        "MedEyes": ".medeyes",
        "MedPLIBWrapper": ".medplib_integration",
        "QwenVLWrapper": ".qwen_vl_wrapper",
    }
    if name not in wrappers:
        raise AttributeError(name)
    return getattr(import_module(wrappers[name], __name__), name)


__all__ = [
    "MedEyes",
    "GazeGuidedReasoningNavigator",
    "ExplorationMode",
    "GRNState",
    "ConfidenceValueSampler",
    "CVSConfig",
    "MedPLIBWrapper",
    "QwenVLWrapper",
]

# Version information
__version__ = "1.0.0"
