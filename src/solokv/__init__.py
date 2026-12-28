"""SoloKV — Official Cross-Layer Shared KV Caching Library and Inference Runtime."""

from .backbone import SoloKVBackbone
from .calibrate import calibrate_solokv_codec
from .codec import SoloKVCodec, fit_solokv_codec
from .engine import SoloKVEngine, mount_solokv
from .eval_fidelity import (
    evaluate_fidelity_suite,
    evaluate_passkey_retrieval,
)
from .vllm_plugin import SoloKVPagedLayout, enable_solokv_vllm

__version__ = "0.2.0"

__all__ = [
    "__version__",
    "SoloKVBackbone",
    "SoloKVCodec",
    "SoloKVEngine",
    "SoloKVPagedLayout",
    "calibrate_solokv_codec",
    "enable_solokv_vllm",
    "evaluate_fidelity_suite",
    "evaluate_passkey_retrieval",
    "fit_solokv_codec",
    "mount_solokv",
]
