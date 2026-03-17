"""
src/integrity/sha256_hash.py
────────────────────────────
Compute and compare SHA-256 digests of raw pixel arrays.

The hash is computed over the *flattened* raw byte representation of the
NumPy pixel array in C-contiguous order.  Shape and dtype are also encoded
so that a shape-changing attack (e.g. reinterpreting a 512×512 image as
a 1×262144 strip) is detected.

Hash input = sha256( dtype_str_bytes + shape_bytes + pixel_bytes )
"""

import hashlib
import hmac
import struct
import numpy as np


def hash_pixels(pixels: np.ndarray) -> bytes:
    """
    Return a 32-byte SHA-256 digest that commits to an image's pixel data,
    shape, and dtype.

    Args:
        pixels: NumPy array of any shape / dtype (e.g. uint8 HxW or HxWxC).

    Returns:
        32-byte SHA-256 digest.
    """
    h = hashlib.sha256()
    # Commit to dtype name (e.g. "uint8") so a depth-change is detected.
    h.update(pixels.dtype.str.encode())
    # Commit to shape encoded as little-endian uint64 per dimension.
    h.update(struct.pack(f"<{len(pixels.shape)}Q", *pixels.shape))
    # Commit to raw pixel bytes in C-contiguous order.
    h.update(np.ascontiguousarray(pixels).tobytes())
    return h.digest()


def verify_pixels(pixels: np.ndarray, expected_hash: bytes) -> bool:
    """
    Returns True if the SHA-256 of *pixels* matches *expected_hash*.

    Args:
        pixels:        NumPy pixel array.
        expected_hash: 32-byte digest previously returned by hash_pixels().
    """
    return hmac.compare_digest(hash_pixels(pixels), expected_hash)
