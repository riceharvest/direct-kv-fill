"""Direct KV Fill: closed-form mid-depth KV prediction and dense prefill-skip runner."""
from .fit import FORMAT, load_adapter, predict_kv  # noqa: F401
from .runner import DirectKVRunner  # noqa: F401
from .structured_calib import build_structured_calib_docs, generate_structured_calib_texts  # noqa: F401

__version__ = "0.2.1"
