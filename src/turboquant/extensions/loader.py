"""Backend resolver with graceful fallback to NumPy reference paths."""

from __future__ import annotations

import importlib
from typing import Any, Callable

from .base import BackendSelection, ExtensionBackend
from .numpy_backend import NumPyExtensionBackend

_NATIVE_MODULES = {
    "cuda": "turboquant_ext_cuda",
    "c": "turboquant_ext_c",
}


class _FunctionBackendAdapter:
    """Adapter for native modules exposing plain functions."""

    def __init__(self, quantize_fn: Callable[..., Any], dequantize_fn: Callable[..., Any], dot_fn: Callable[..., Any]) -> None:
        self._quantize = quantize_fn
        self._dequantize = dequantize_fn
        self._dot = dot_fn

    def quantize(self, keys, **kwargs):
        return self._quantize(keys, **kwargs)

    def dequantize(self, engine, block):
        return self._dequantize(engine, block)

    def dot_estimate(self, engine, queries, block):
        return self._dot(engine, queries, block)


def _load_native_backend(kind: str) -> ExtensionBackend:
    module_name = _NATIVE_MODULES[kind]
    mod = importlib.import_module(module_name)

    if hasattr(mod, "get_backend"):
        return mod.get_backend()
    if hasattr(mod, "ExtensionBackend"):
        return mod.ExtensionBackend()

    has_fns = all(hasattr(mod, n) for n in ("quantize", "dequantize", "dot_estimate"))
    if has_fns:
        return _FunctionBackendAdapter(mod.quantize, mod.dequantize, mod.dot_estimate)

    raise RuntimeError(
        f"native backend module '{module_name}' does not expose a supported backend interface"
    )


def resolve_backend(preferred: str = "auto") -> BackendSelection:
    """Resolve backend by preference with robust fallback.

    Supported preferences: auto | numpy | cuda | c
    """
    pref = preferred.lower().strip()
    if pref not in {"auto", "numpy", "cuda", "c"}:
        raise ValueError("preferred backend must be one of: auto, numpy, cuda, c")

    if pref == "numpy":
        return BackendSelection(name="numpy", backend=NumPyExtensionBackend(), is_fallback=False)

    if pref in {"cuda", "c"}:
        try:
            backend = _load_native_backend(pref)
            return BackendSelection(name=pref, backend=backend, is_fallback=False)
        except Exception as ex:  # graceful fallback
            return BackendSelection(
                name="numpy",
                backend=NumPyExtensionBackend(),
                is_fallback=True,
                reason=f"{pref} backend unavailable: {ex}",
            )

    # auto: prefer cuda then c then numpy
    for candidate in ("cuda", "c"):
        try:
            backend = _load_native_backend(candidate)
            return BackendSelection(name=candidate, backend=backend, is_fallback=False)
        except Exception:
            continue

    return BackendSelection(name="numpy", backend=NumPyExtensionBackend(), is_fallback=False)
