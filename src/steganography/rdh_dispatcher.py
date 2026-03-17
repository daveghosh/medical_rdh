"""
src/steganography/rdh_dispatcher.py
────────────────────────────────────
Unified Reversible Data Hiding interface.

Routes embed/extract calls to the appropriate algorithm module based on the
user's choice (embed) or the METHOD byte in the stego header (extract).

Public API
──────────
    embed(pixels, encrypted_blob, method='lsb', bits_per_pixel=1)
        → np.ndarray  (stego image)

    extract(stego_pixels)
        → ExtractionResult  (auto-detects method from header)

ExtractionResult attributes
────────────────────────────
    .encrypted_blob   bytes     — decrypted AES-GCM ciphertext blob
    .restored_pixels  ndarray   — original pixels after inverse transform
    .lsb_backup       bytes     — raw backup bytes (LSB only; empty for DE/HS)
    .method_id        int       — 0=LSB, 1=DE, 2=HS
    .method_name      str       — 'lsb', 'de', or 'hs'
    .bits_per_pixel   int       — bpp used (1–4; meaningful for LSB only)
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config
from config import RDHMethod

MAGIC         = config.PAYLOAD_MAGIC
HEADER_BYTES  = config.HEADER_BYTES    # 14
HEADER_PIXELS = config.HEADER_PIXELS   # 112


# ─── Unified result ───────────────────────────────────────────────────────────

class ExtractionResult:
    """Unified extraction result returned by the dispatcher."""

    def __init__(
        self,
        encrypted_blob: bytes,
        restored_pixels: np.ndarray,
        lsb_backup: bytes = b"",
        method_id: int = 0,
        bits_per_pixel: int = 1,
    ) -> None:
        self.encrypted_blob  = encrypted_blob
        self.restored_pixels = restored_pixels
        self.lsb_backup      = lsb_backup
        self.method_id       = method_id
        self.method_name     = config.METHOD_NAMES.get(method_id, "unknown")
        self.bits_per_pixel  = bits_per_pixel


# ─── Public API ───────────────────────────────────────────────────────────────

def embed(
    pixels: np.ndarray,
    encrypted_blob: bytes,
    method: str = "lsb",
    bits_per_pixel: int = 1,
) -> np.ndarray:
    """
    Embed *encrypted_blob* into *pixels* using the chosen RDH method.

    Args:
        pixels:         Original uint8 image array.
        encrypted_blob: AES-256-GCM ciphertext to embed.
        method:         'lsb', 'de', or 'hs'  (case-insensitive).
        bits_per_pixel: Bits per pixel for LSB (1–4). Ignored for DE/HS.

    Returns:
        New uint8 NumPy array with payload embedded.

    Raises:
        ValueError: Unknown method name or capacity exceeded.
    """
    method = method.lower().strip()
    method_id = config.METHOD_IDS.get(method)
    if method_id is None:
        raise ValueError(
            f"Unknown RDH method '{method}'. Choose from: lsb, de, hs."
        )

    if method_id == RDHMethod.LSB:
        from src.steganography.lsb_embed import embed as lsb_embed
        return lsb_embed(pixels, encrypted_blob, bits_per_pixel=bits_per_pixel)

    elif method_id == RDHMethod.DE:
        from src.steganography.diff_expansion import embed as de_embed
        return de_embed(pixels, encrypted_blob)

    elif method_id == RDHMethod.HS:
        from src.steganography.histogram_shifting import embed as hs_embed
        return hs_embed(pixels, encrypted_blob)

    raise ValueError(f"Unhandled method id {method_id}.")


def extract(stego_pixels: np.ndarray) -> ExtractionResult:
    """
    Auto-detect the RDH method from the header and extract the embedded payload.

    Args:
        stego_pixels: uint8 NumPy array of the stego image.

    Returns:
        ExtractionResult with the decrypted blob, restored pixels, and metadata.

    Raises:
        ValueError: Magic bytes not found, unsupported version/method.
    """
    if stego_pixels.dtype != np.uint8:
        raise TypeError("stego_pixels must be a uint8 array.")

    flat = stego_pixels.flatten()

    # Read METHOD byte (always at byte index 5 of the 14-byte header, stored
    # via 1-bit LSB starting at pixel 0).
    header_bytes = _read_1bit_bytes(flat, 0, HEADER_BYTES)

    if header_bytes[:4] != MAGIC:
        raise ValueError(
            f"Magic bytes not found. "
            f"Expected {MAGIC!r}, got {header_bytes[:4]!r}. "
            "Is this a stego image created by medical_rdh_tool?"
        )

    version = header_bytes[4]
    if version != config.PAYLOAD_VERSION:
        raise ValueError(f"Unsupported stego header version {version}.")

    method_id = header_bytes[5]

    if method_id == RDHMethod.LSB:
        from src.steganography.lsb_extract import extract as lsb_extract
        r = lsb_extract(stego_pixels)
        return ExtractionResult(
            encrypted_blob  = r.encrypted_blob,
            restored_pixels = r.restored_pixels,
            lsb_backup      = r.lsb_backup,
            method_id       = RDHMethod.LSB,
            bits_per_pixel  = getattr(r, "bits_per_pixel", 1),
        )

    elif method_id == RDHMethod.DE:
        from src.steganography.diff_expansion import extract as de_extract
        r = de_extract(stego_pixels)
        return ExtractionResult(
            encrypted_blob  = r.encrypted_blob,
            restored_pixels = r.restored_pixels,
            lsb_backup      = b"",
            method_id       = RDHMethod.DE,
            bits_per_pixel  = 1,
        )

    elif method_id == RDHMethod.HS:
        from src.steganography.histogram_shifting import extract as hs_extract
        r = hs_extract(stego_pixels)
        return ExtractionResult(
            encrypted_blob  = r.encrypted_blob,
            restored_pixels = r.restored_pixels,
            lsb_backup      = b"",
            method_id       = RDHMethod.HS,
            bits_per_pixel  = 1,
        )

    else:
        method_name = config.METHOD_NAMES.get(method_id, str(method_id))
        raise ValueError(
            f"Unknown method ID {method_id} ('{method_name}') in stego header."
        )


# ─── Helper ───────────────────────────────────────────────────────────────────

def _read_1bit_bytes(flat: np.ndarray, start_px: int, n_bytes: int) -> bytes:
    bits = [int(flat[start_px + i]) & 1 for i in range(n_bytes * 8)]
    out = bytearray()
    for i in range(0, len(bits), 8):
        b = 0
        for sh, bit in zip(range(7, -1, -1), bits[i:i + 8]):
            b |= bit << sh
        out.append(b)
    return bytes(out)
