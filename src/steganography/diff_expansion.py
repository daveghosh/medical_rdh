"""
src/steganography/diff_expansion.py
─────────────────────────────────────
Reversible Data Hiding via Difference Expansion (DE).

Algorithm reference: Jun Tian, "Reversible Data Embedding Using a Difference
Expansion", IEEE Trans. on Circuits and Systems for Video Technology, 2003.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
CORE TRANSFORM  (per pixel pair)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Given adjacent pixels (u, v):
    l  = (u + v) // 2                 integer average
    h  = u - v                         difference

Embed bit b:
    h' = 2·h + b                       expand difference
    u' = l + (h' + 1) // 2            reconstruct stego pixel 1
    v' = l − h' // 2                   reconstruct stego pixel 2

Recover bit and originals:
    b  = h' & 1
    h  = h' >> 1                       arithmetic right-shift
    u  = l + (h + 1) // 2
    v  = l − h // 2

Expandable condition (checked for BOTH b=0 and b=1):
    0 ≤ u', v' ≤ 255

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
PAYLOAD REGIONS  (all pixel indices into the flattened image)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
[0, 112)          14-byte header via 1-bit LSB  (same as all methods)
[112, half−1)     DE pairs — fully reversible via inverse transform
[half, end)       AUX block via 1-bit LSB:
                    bytes [0 :14]  = original 1-bit LSBs of pixels 0..111
                    bytes [14:..] = location map  (1 bit per pair)

AUX_LEN field in header = 14 + ceil(num_pairs / 8)

REVERSIBILITY
━━━━━━━━━━━━━
• DE pair region  → 100% reversible via inverse transform + header backup.
• AUX block region → ±1 LSB change on ceil(AUX_LEN/8) pixels in the second
  half.  For a 512×512 image with a 350-byte payload this is < 0.5%.

CAPACITY
━━━━━━━━
A 512×512 image provides ~131 000 DE pairs.  In typical smooth medical
images (most differences ≈ 0) the expandability rate exceeds 90%, giving
>100 KB embedding capacity — far more than the ~350-byte stego payload.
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

class DEResult:
    def __init__(
        self,
        encrypted_blob: bytes,
        restored_pixels: np.ndarray,
    ) -> None:
        self.encrypted_blob  = encrypted_blob
        self.lsb_backup      = b""          # compatibility shim
        self.restored_pixels = restored_pixels


def embed(pixels: np.ndarray, encrypted_blob: bytes) -> np.ndarray:
    """
    Embed *encrypted_blob* into *pixels* using Difference Expansion.

    Args:
        pixels:         Original uint8 image array.
        encrypted_blob: AES-256-GCM ciphertext to embed.

    Returns:
        New uint8 NumPy array with payload embedded.

    Raises:
        ValueError: Image too small or insufficient expandable pairs.
    """
    if pixels.dtype != np.uint8:
        raise TypeError("pixels must be a uint8 array.")

    D     = len(encrypted_blob)
    flat  = pixels.flatten()
    total = len(flat)
    half  = total // 2

    if half <= HEADER_PIXELS + 2:
        raise ValueError("Image too small for DE embedding.")

    # Number of available DE pairs (adjacent pairs in first half after header).
    # Pairs: (HEADER_PIXELS, HEADER_PIXELS+1), (HEADER_PIXELS+2, HEADER_PIXELS+3) …
    num_pairs = (half - HEADER_PIXELS) // 2

    # ── 1. Encode payload bits ────────────────────────────────────────────
    data_bits    = _bytes_to_bits(encrypted_blob)
    needed_bits  = len(data_bits)
    location_map = [0] * num_pairs    # 0 = not expanded; set to 1 if embedded

    stego = flat.copy()
    embedded = 0

    for i in range(num_pairs):
        p0 = HEADER_PIXELS + i * 2
        p1 = p0 + 1
        u  = int(flat[p0])
        v  = int(flat[p1])
        l  = (u + v) // 2
        h  = u - v

        if not _is_expandable(l, h):
            continue

        if embedded < needed_bits:
            bit    = data_bits[embedded]
            h_new  = 2 * h + bit
            u_new  = l + (h_new + 1) // 2
            v_new  = l - h_new // 2
            stego[p0]       = np.uint8(u_new)
            stego[p1]       = np.uint8(v_new)
            location_map[i] = 1
            embedded        += 1

    if embedded < needed_bits:
        raise ValueError(
            f"DE: insufficient expandable pairs — embedded {embedded}/{needed_bits} bits. "
            "Use a larger image or switch to --method lsb."
        )

    # ── 2. Build AUX block ────────────────────────────────────────────────
    # Pack 112 individual LSBs (one per header pixel) → 14 bytes.
    header_lsbs   = [int(flat[px]) & 1 for px in range(HEADER_PIXELS)]
    header_backup = _pack_bits(header_lsbs)  # 14 bytes (112 bits packed)
    locmap_bytes  = _pack_bits(location_map)
    aux_block     = header_backup + locmap_bytes   # 14 + ceil(num_pairs/8) bytes
    AUX_LEN       = len(aux_block)

    # Capacity check for AUX region.
    aux_pixels_needed = AUX_LEN * 8   # 1-bit storage
    if half + aux_pixels_needed > total:
        raise ValueError(
            "DE: image second half too small to store the location map. "
            "Use a larger image."
        )

    # ── 3. Write AUX block to second half via 1-bit LSB ──────────────────
    aux_bits = _bytes_to_bits(aux_block)
    for j, bit in enumerate(aux_bits):
        stego[half + j] = (int(stego[half + j]) & 0xFE) | bit

    # ── 4. Write 14-byte header via 1-bit LSB (pixels 0..111) ────────────
    header = (
        MAGIC
        + bytes([VERSION])
        + bytes([RDHMethod.DE])
        + D.to_bytes(4, "big")
        + AUX_LEN.to_bytes(4, "big")
    )
    for j, bit in enumerate(_bytes_to_bits(header)):
        stego[j] = (int(stego[j]) & 0xFE) | bit

    return stego.reshape(pixels.shape)


def extract(stego_pixels: np.ndarray) -> DEResult:
    """
    Extract the embedded payload from a DE stego image and restore DE pairs.

    Args:
        stego_pixels: uint8 NumPy array of the stego image.

    Returns:
        DEResult with encrypted_blob and restored_pixels.
    """
    if stego_pixels.dtype != np.uint8:
        raise TypeError("stego_pixels must be a uint8 array.")

    flat  = stego_pixels.flatten()
    total = len(flat)
    half  = total // 2

    # ── 1. Read header (1-bit LSB, pixels 0..111) ────────────────────────
    header_bytes = _read_1bit_bytes(flat, 0, HEADER_BYTES)
    _validate_header(header_bytes, RDHMethod.DE)
    DATA_LEN = int.from_bytes(header_bytes[6:10], "big")
    AUX_LEN  = int.from_bytes(header_bytes[10:14], "big")

    # ── 2. Read AUX block from second half (1-bit LSB) ───────────────────
    aux_block     = _read_1bit_bytes(flat, half, AUX_LEN)
    header_backup = aux_block[:HEADER_BYTES]      # 14 bytes (packed LSBs)
    locmap_bytes  = aux_block[HEADER_BYTES:]
    header_lsbs   = _unpack_bits(header_backup, HEADER_PIXELS)  # 112 bits

    num_pairs = (half - HEADER_PIXELS) // 2
    location_map = _unpack_bits(locmap_bytes, num_pairs)

    # ── 3. Extract payload bits from expanded pairs ───────────────────────
    data_bits = []
    needed    = DATA_LEN * 8

    for i in range(num_pairs):
        if len(data_bits) >= needed:
            break
        if not location_map[i]:
            continue
        p0    = HEADER_PIXELS + i * 2
        p1    = p0 + 1
        u_s   = int(flat[p0])
        v_s   = int(flat[p1])
        l_s   = (u_s + v_s) // 2
        h_s   = u_s - v_s
        bit   = h_s & 1
        data_bits.append(bit)

    if len(data_bits) < needed:
        raise ValueError(
            f"DE extraction: only recovered {len(data_bits)}/{needed} bits. "
            "Image may be corrupt or location map damaged."
        )

    encrypted_blob = _bits_to_bytes(data_bits[:needed])

    # ── 4. Restore original pixels ────────────────────────────────────────
    stego_flat = flat.copy()

    # Inverse DE on expanded pairs.
    for i in range(num_pairs):
        if not location_map[i]:
            continue
        p0    = HEADER_PIXELS + i * 2
        p1    = p0 + 1
        u_s   = int(stego_flat[p0])
        v_s   = int(stego_flat[p1])
        l     = (u_s + v_s) // 2
        h_s   = u_s - v_s
        h     = h_s >> 1                     # arithmetic right-shift = inverse
        u_r   = l + (h + 1) // 2
        v_r   = l - h // 2
        stego_flat[p0] = np.uint8(max(0, min(255, u_r)))
        stego_flat[p1] = np.uint8(max(0, min(255, v_r)))

# Restore header pixels from packed header_backup.
        for px in range(HEADER_PIXELS):
            orig_lsb = header_lsbs[px] & 1
        stego_flat[px] = (int(stego_flat[px]) & 0xFE) | orig_lsb

    return DEResult(
        encrypted_blob=encrypted_blob,
        restored_pixels=stego_flat.reshape(stego_pixels.shape),
    )


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _is_expandable(l: int, h: int) -> bool:
    """Return True if both b=0 and b=1 expansions keep u', v' in [0, 255]."""
    for b in (0, 1):
        h_new = 2 * h + b
        u_new = l + (h_new + 1) // 2
        v_new = l - h_new // 2
        if not (0 <= u_new <= 255 and 0 <= v_new <= 255):
            return False
    return True


def _bytes_to_bits(data: bytes) -> list[int]:
    bits = []
    for byte in data:
        for sh in range(7, -1, -1):
            bits.append((byte >> sh) & 1)
    return bits


def _bits_to_bytes(bits: list[int]) -> bytes:
    padded = bits + [0] * ((-len(bits)) % 8)
    out = bytearray()
    for i in range(0, len(padded), 8):
        b = 0
        for sh, bit in zip(range(7, -1, -1), padded[i:i + 8]):
            b |= bit << sh
        out.append(b)
    return bytes(out)


def _pack_bits(bits: list[int]) -> bytes:
    return _bits_to_bytes(bits)


def _unpack_bits(data: bytes, n_bits: int) -> list[int]:
    bits = []
    for byte in data:
        for sh in range(7, -1, -1):
            bits.append((byte >> sh) & 1)
            if len(bits) == n_bits:
                return bits
    return bits[:n_bits]


def _read_1bit_bytes(flat: np.ndarray, start_px: int, n_bytes: int) -> bytes:
    bits = [int(flat[start_px + i]) & 1 for i in range(n_bytes * 8)]
    return _bits_to_bytes(bits)


def _validate_header(header_bytes: bytes, expected_method: int) -> None:
    if header_bytes[:4] != MAGIC:
        raise ValueError(
            f"Magic bytes not found. Expected {MAGIC!r}, got {header_bytes[:4]!r}."
        )
    if header_bytes[4] != VERSION:
        raise ValueError(f"Unsupported version {header_bytes[4]}.")
    if header_bytes[5] != expected_method:
        method_name = config.METHOD_NAMES.get(header_bytes[5], str(header_bytes[5]))
        raise ValueError(
            f"Method mismatch: image uses '{method_name}', "
            f"but DE extractor was called."
        )
