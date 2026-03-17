"""
src/steganography/lsb_extract.py
─────────────────────────────────
Extract and validate an LSB-embedded payload and restore original pixels.

The 14-byte header is always read with 1-bit LSB so the dispatcher can
auto-detect the method byte before calling this module.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config
from config import RDHMethod

MAGIC         = config.PAYLOAD_MAGIC
VERSION       = config.PAYLOAD_VERSION
HEADER_BYTES  = config.HEADER_BYTES    # 14
HEADER_PIXELS = config.HEADER_PIXELS   # 112


# ─── Public API ───────────────────────────────────────────────────────────────

class ExtractionResult:
    """Holds all fields parsed from an embedded LSB payload."""

    def __init__(
        self,
        encrypted_blob: bytes,
        backup_bytes: bytes,
        restored_pixels: np.ndarray,
        bits_per_pixel: int,
    ) -> None:
        self.encrypted_blob  = encrypted_blob
        self.lsb_backup      = backup_bytes       # kept for API compatibility
        self.backup_bytes    = backup_bytes
        self.restored_pixels = restored_pixels
        self.bits_per_pixel  = bits_per_pixel


def extract(
    stego_pixels: np.ndarray,
    bits_per_pixel: int | None = None,   # if None, read from header
) -> ExtractionResult:
    """
    Extract the embedded payload and restore original pixels.

    Args:
        stego_pixels:   uint8 NumPy array of the stego image.
        bits_per_pixel: Override the bpp value read from the header.
                        Normally leave as None for auto-detection.

    Returns:
        ExtractionResult.

    Raises:
        ValueError: No valid RDHT/LSB payload found.
    """
    if stego_pixels.dtype != np.uint8:
        raise TypeError("stego_pixels must be a uint8 array.")

    flat = stego_pixels.flatten()

    # ── 1. Read 14-byte header with 1-bit LSB (always) ───────────────────
    header_bytes = _read_1bit_bytes(flat, 0, HEADER_BYTES)

    if header_bytes[:4] != MAGIC:
        raise ValueError(
            f"Magic bytes not found. Expected {MAGIC!r}, "
            f"got {header_bytes[:4]!r}. "
            "Is this an LSB stego image from medical_rdh_tool?"
        )
    if header_bytes[4] != VERSION:
        raise ValueError(
            f"Unsupported payload version {header_bytes[4]}."
        )
    method = header_bytes[5]
    if method != RDHMethod.LSB:
        raise ValueError(
            f"Header METHOD byte is {method} (expected LSB=0). "
            "Use rdh_dispatcher.extract() to handle all methods."
        )

    DATA_LEN  = int.from_bytes(header_bytes[6:10], "big")
    aux       = int.from_bytes(header_bytes[10:14], "big")
    bpp_hdr   = (aux >> 24) or 1          # 0 stored as default → 1
    backup_len = aux & 0x00FFFFFF

    bpp = bits_per_pixel if bits_per_pixel is not None else bpp_hdr

    # ── 2. Read encrypted_blob via bpp-LSB (pixels 112 .. data_end) ──────
    data_pixels = (DATA_LEN * 8 + bpp - 1) // bpp
    data_end    = HEADER_PIXELS + data_pixels
    encrypted_blob = _read_bpp_bytes(flat, HEADER_PIXELS, DATA_LEN, bpp)

    # ── 3. Read backup via 1-bit LSB (pixels data_end ..) ────────────────
    backup_bytes = _read_1bit_bytes(flat, data_end, backup_len)

    # ── 4. Restore original pixels ────────────────────────────────────────
    restored_flat = flat.copy()
    restored_flat = _restore_from_backup(restored_flat, backup_bytes, bpp, data_pixels)
    restored_pixels = restored_flat.reshape(stego_pixels.shape)

    return ExtractionResult(
        encrypted_blob=encrypted_blob,
        backup_bytes=backup_bytes,
        restored_pixels=restored_pixels,
        bits_per_pixel=bpp,
    )


# ─── Internal Helpers ─────────────────────────────────────────────────────────

def _read_1bit_bytes(flat: np.ndarray, start_px: int, n_bytes: int) -> bytes:
    bits = []
    for i in range(n_bytes * 8):
        bits.append(int(flat[start_px + i]) & 1)
    return _bits_to_bytes(bits)


def _read_bpp_bytes(flat: np.ndarray, start_px: int, n_bytes: int, bpp: int) -> bytes:
    total_bits = n_bytes * 8
    bits = []
    px = start_px
    while len(bits) < total_bits:
        val = int(flat[px])
        for sh in range(bpp - 1, -1, -1):
            bits.append((val >> sh) & 1)
            if len(bits) == total_bits:
                break
        px += 1
    return _bits_to_bytes(bits[:total_bits])


def _bits_to_bytes(bits: list[int]) -> bytes:
    out = bytearray()
    for i in range(0, len(bits), 8):
        b = 0
        for sh, bit in zip(range(7, -1, -1), bits[i:i + 8]):
            b |= bit << sh
        out.append(b)
    return bytes(out)


def _restore_from_backup(
    flat: np.ndarray,
    backup_bytes: bytes,
    bpp: int,
    data_pixels: int,
) -> np.ndarray:
    """
    Restore original bits from backup_bytes:
      header pixels [0, 112): restore 1 bit each (bit 0).
      data   pixels [112, 112+data_pixels): restore bpp bits each.
    """
    # Unpack all backup bits.
    backup_bits = []
    for byte in backup_bytes:
        for sh in range(7, -1, -1):
            backup_bits.append((byte >> sh) & 1)

    bit_idx = 0

    # Restore header region (1-bit per pixel).
    for px in range(HEADER_PIXELS):
        bit = backup_bits[bit_idx]; bit_idx += 1
        flat[px] = (int(flat[px]) & 0xFE) | bit

    # Restore data region (bpp bits per pixel).
    mask_keep = 0xFF ^ ((1 << bpp) - 1)
    for px in range(HEADER_PIXELS, HEADER_PIXELS + data_pixels):
        chunk = 0
        for sh in range(bpp - 1, -1, -1):
            chunk |= backup_bits[bit_idx] << sh
            bit_idx += 1
        flat[px] = (int(flat[px]) & mask_keep) | chunk

    return flat


