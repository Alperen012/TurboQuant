"""Optional extension backend interface layer with graceful fallback."""

from .base import BackendSelection, ExtensionBackend
from .loader import resolve_backend
from .numpy_backend import NumPyExtensionBackend

__all__ = [
    "BackendSelection",
    "ExtensionBackend",
    "resolve_backend",
    "NumPyExtensionBackend",
]
