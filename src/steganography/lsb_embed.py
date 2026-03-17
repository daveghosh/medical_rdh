"""
src/steganography/lsb_embed.py
───────────────────────────────
Embed an arbitrary byte payload into the Least-Significant Bits (LSBs)
of a pixel array using a reversible scheme.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
UNIFIED 14-BYTE HEADER  (pixels 0–111, always 1-bit LSB — all methods)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Bytes   Field     Size   Description
─────   ─────     ────   ───────────
0-3     MAGIC     4 B    b"RDHT"
4       VERSION   1 B    = 1
5       METHOD    1 B    = RDHMethod.LSB (0)
6-9     DATA_LEN  4 B    big-endian uint32 — AES-GCM blob length
10-13   AUX       4 B    high byte = bits_per_pixel; low 3 bytes = backup_len

After the 112-pixel header region (pixels 112+):
  [data region]   encrypted_blob  via bpp LSBs
  [backup region] backup_bytes    via 1-bit LSB

REVERSIBILITY
━━━━━━━━━━━━━
backup_bytes stores (packed bit-by-bit, MSB first):
  • original 1-bit   LSBs of pixels   0..111        (header region)
  • original bpp-bit LSBs of pixels 112..data_end-1  (data region)
Total always = 112 + D×8 bits = (14+D) bytes, regardless of bpp.
lsb_extract restores ALL modified pixels from backup_bytes.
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

def embed(
    pixels: np.ndarray,
    encrypted_blob: bytes,
    bits_per_pixel: int = config.BITS_PER_PIXEL,
) -> np.ndarray:
    """
    Embed *encrypted_blob* into a copy of *pixels* via LSB substitution.

    The 14-byte header is ALWAYS written with 1-bit LSB (pixels 0–111) so
    that any extractor can auto-detect the method without knowing bpp.
    The data payload uses *bits_per_pixel* starting at pixel 112.

    Args:
        pixels:         Original image pixel array (uint8), not modified in place.
        encrypted_blob: AES-256-GCM ciphertext to conceal.
        bits_per_pixel: 1 (default) or 2.

    Returns:
        New uint8 NumPy array with payload embedded.
    """
    if pixels.dtype != np.uint8:
        raise TypeError("pixels must be a uint8 array.")
    if bits_per_pixel not in (1, 2):
        raise ValueError("bits_per_pixel must be 1 or 2.")

    D           = len(encrypted_blob)
    bpp         = bits_per_pixel
    data_pixels = (D * 8 + bpp - 1) // bpp          # pixels used for encrypted data
    data_end    = HEADER_PIXELS + data_pixels
    backup_len  = HEADER_BYTES + D                   # always (14+D) bytes
    backup_pxs  = backup_len * 8                     # backup stored at 1-bit
    total_pxs   = data_end + backup_pxs

    if total_pxs > pixels.size:
        raise ValueError(
            f"Image too small for LSB embedding: need {total_pxs} pixels "
            f"but image has {pixels.size} ({list(pixels.shape)})."
        )

    flat = pixels.flatten()

    # 1. Snapshot original LSBs BEFORE any modification.
    backup_bits  = _backup_extract(flat, bpp, data_pixels)
    backup_bytes = _pack_bits(backup_bits)   # (14+D) bytes

    # 2. Write 14-byte header via 1-bit LSB (pixels 0..111).
    aux    = (bpp << 24) | backup_len
    header = (
        MAGIC
        + bytes([VERSION])
        + bytes([RDHMethod.LSB])
        + D.to_bytes(4, "big")
        + aux.to_bytes(4, "big")
    )
    stego = _write_1bit(flat.copy(), 0, _bytes_to_bits(header))

    # 3. Write encrypted_blob via bpp-LSB (pixels 112 .. data_end).
    stego = _write_bpp(stego, HEADER_PIXELS, _bytes_to_bits(encrypted_blob), bpp)

    # 4. Write backup via 1-bit LSB (pixels data_end ..).
    stego = _write_1bit(stego, data_end, _bytes_to_bits(backup_bytes))

    return stego.reshape(pixels.shape)


# ─── Bit I/O Helpers ─────────────────────────────────────────────────────────

def _bytes_to_bits(data: bytes) -> list[int]:
    """Convert bytes to a list of bits, MSB first."""
    bits = []
    for byte in data:
        for sh in range(7, -1, -1):
            bits.append((byte >> sh) & 1)
    return bits


def _pack_bits(bits: list[int]) -> bytes:
    """Pack bits (MSB first) into bytes, zero-padding to a full byte."""
    padded = bits + [0] * ((-len(bits)) % 8)
    out = bytearray()
    for i in range(0, len(padded), 8):
        b = 0
        for sh, bit in zip(range(7, -1, -1), padded[i:i + 8]):
            b |= bit << sh
        out.append(b)
    return bytes(out)


def _write_1bit(flat: np.ndarray, start_px: int, bits: list[int]) -> np.ndarray:
    """Overwrite bit-0 of flat[start_px + i] with bits[i]."""
    out = flat.copy()
    for i, bit in enumerate(bits):
        out[start_px + i] = (int(out[start_px + i]) & 0xFE) | bit
    return out


def _write_bpp(flat: np.ndarray, start_px: int, bits: list[int], bpp: int) -> np.ndarray:
    """Overwrite bpp LSBs of flat[start_px:] with *bits* (MSB-first per pixel)."""
    out       = flat.copy()
    mask_keep = 0xFF ^ ((1 << bpp) - 1)
    i, px     = 0, start_px
    while i < len(bits):
        chunk = 0
        for sh in range(bpp - 1, -1, -1):
            if i < len(bits):
                chunk |= bits[i] << sh
                i += 1
        out[px] = (int(out[px]) & mask_keep) | chunk
        px += 1
    return out


def _backup_extract(flat: np.ndarray, bpp: int, data_pixels: int) -> list[int]:
    """
    Extract original LSBs that will be overwritten:
      header pixels [0, 112): 1 bit each.
      data   pixels [112, 112+data_pixels): bpp bits each.
    Returns flat list of bits (MSB-first within each pixel slot).
    Total bits = 112 + data_pixels×bpp = 112 + D×8 = (14+D)×8.
    """
    bits = []
    for px in range(HEADER_PIXELS):
        bits.append(int(flat[px]) & 1)
    mask = (1 << bpp) - 1
    for px in range(HEADER_PIXELS, HEADER_PIXELS + data_pixels):
        val = int(flat[px]) & mask
        for sh in range(bpp - 1, -1, -1):
            bits.append((val >> sh) & 1)
    return bits
