"""Extension backend interfaces and resolution metadata."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np


class ExtensionBackend(Protocol):
    """Backend contract for quantize/dequantize/dot-estimate operations."""

    def quantize(self, keys: np.ndarray, **kwargs: Any) -> tuple[Any, Any]:
        ...

    def dequantize(self, engine: Any, block: Any) -> np.ndarray:
        ...

    def dot_estimate(self, engine: Any, queries: np.ndarray, block: Any) -> np.ndarray:
        ...


@dataclass
class BackendSelection:
    """Resolved backend metadata."""

    name: str
    backend: ExtensionBackend
    is_fallback: bool
    reason: str = ""
