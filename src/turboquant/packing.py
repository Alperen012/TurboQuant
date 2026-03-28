"""Bit packing/unpacking for quantization indices."""

from __future__ import annotations

import numpy as np


def pack_indices(indices: np.ndarray, bits: int) -> np.ndarray:
    """Pack uint indices into a flat uint8 buffer."""
    if bits < 1 or bits > 8:
        raise ValueError("bits must be in [1, 8]")

    idx = np.asarray(indices, dtype=np.uint16).ravel()
    max_val = (1 << bits) - 1
    if np.any(idx > max_val):
        raise ValueError("index value exceeds bit width")

    total_bits = idx.size * bits
    total_bytes = (total_bits + 7) // 8
    out = np.zeros(total_bytes, dtype=np.uint8)

    bit_cursor = 0
    for val in idx:
        byte_pos = bit_cursor // 8
        bit_offset = bit_cursor % 8

        current = int(val) << bit_offset
        out[byte_pos] |= current & 0xFF
        if bit_offset + bits > 8:
            out[byte_pos + 1] |= (current >> 8) & 0xFF
            if bit_offset + bits > 16:
                out[byte_pos + 2] |= (current >> 16) & 0xFF
        bit_cursor += bits

    return out


def unpack_indices(buffer: np.ndarray, bits: int, count: int) -> np.ndarray:
    """Unpack uint8 buffer into count indices."""
    if bits < 1 or bits > 8:
        raise ValueError("bits must be in [1, 8]")
    if count < 0:
        raise ValueError("count must be >= 0")

    buf = np.asarray(buffer, dtype=np.uint8).ravel()
    mask = (1 << bits) - 1
    out = np.zeros(count, dtype=np.uint16)

    bit_cursor = 0
    for i in range(count):
        byte_pos = bit_cursor // 8
        bit_offset = bit_cursor % 8

        chunk = int(buf[byte_pos])
        if byte_pos + 1 < buf.size:
            chunk |= int(buf[byte_pos + 1]) << 8
        if byte_pos + 2 < buf.size:
            chunk |= int(buf[byte_pos + 2]) << 16

        out[i] = (chunk >> bit_offset) & mask
        bit_cursor += bits

    return out
