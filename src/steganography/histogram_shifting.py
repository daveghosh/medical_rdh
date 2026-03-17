"""
src/steganography/histogram_shifting.py
────────────────────────────────────────
Reversible Data Hiding via Histogram Shifting (HS).

Algorithm reference: Zhicheng Ni et al., "Reversible Data Hiding", IEEE Trans.
on Circuits and Systems for Video Technology, 2006.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SINGLE-LEVEL ALGORITHM
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
1. Find peak P (most-frequent pixel value) and zero Z (zero-count value
   nearest to P).  Choose direction d: +1 if Z > P, else −1.
2. Shift: for all pixels v where v is strictly between P and Z,
   apply v → v + d.  (Opens a gap at P+d for bit storage.)
3. Embed: for each pixel with value P,
   bit=0 → leave as P;  bit=1 → change to P + d.
   This fills the gap without overlapping the shifted region.

Extraction + restore:
1. For each pixel v:
   - P+d → bit=1, restore to P
   - P   → bit=0, leave as P
   - "between P+d and Z" → shifted: restore to v − d
   (Note: after shift the original Z slot is empty.)

MULTI-LEVEL
━━━━━━━━━━━━
If a single level has insufficient capacity (level_cap < needed_bits),
repeat on the residual shifted image with a new (peak, zero) pair,
continuing until cumulative capacity covers the payload.

PAYLOAD REGIONS
━━━━━━━━━━━━━━━
[0, 112)           14-byte header via 1-bit LSB  (common to all methods)
[112, 112+P*8)     HS param block via 1-bit LSB (P bytes)
[112+P*8, end)     HS embedding region (shifted/embedded pixels)

AUX field in header = hs_params_len (P bytes):
    [0:14]      = original 1-bit LSBs of pixels 0..111  (header backup)
    [14]        = num_levels  N  (uint8)
    [15+6i]     = peak       (uint8)      ┐
    [16+6i]     = zero       (uint8)      │  6-byte entry per level
    [17+6i]     = direction  (uint8, 0→−1, 1→+1)
    [18+6i:21+6i]= level_cap (uint24 big-endian)  ┘
    Total P = 14 + 1 + 6·N bytes

REVERSIBILITY
━━━━━━━━━━━━
• HS embedding region: 100% reversible by inverse shift + bit extraction.
• Header region: restored from header_backup in the AUX block.
• AUX param region: ±1 LSB on (P·8) pixels — a constant small area.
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

class HSResult:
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
    Embed *encrypted_blob* into *pixels* using multi-level Histogram Shifting.

    Args:
        pixels:         Original uint8 image array.
        encrypted_blob: AES-256-GCM ciphertext to embed.

    Returns:
        New uint8 NumPy array with payload embedded.

    Raises:
        ValueError: Insufficient capacity (no usable peak/zero pair found).
    """
    if pixels.dtype != np.uint8:
        raise TypeError("pixels must be a uint8 array.")

    flat        = pixels.flatten()
    data_bits   = _bytes_to_bits(encrypted_blob)
    needed_bits = len(data_bits)

    # ── 1. Plan levels (whole-image histogram for capacity estimation) ────
    level_plan, total_cap = _plan_levels(flat, needed_bits)

    if total_cap < needed_bits:
        raise ValueError(
            f"HS: insufficient capacity — max {total_cap} bits, need {needed_bits}. "
            "Use a larger image, or switch to --method de or --method lsb."
        )

    # ── 2. Pre-compute AUX_LEN so we know hs_start_px before embedding ───
    # AUX format: header_backup(14B) + num_levels(1B) + [peak+zero+dir+bits_emb](6B each)
    N           = len(level_plan)
    AUX_LEN     = 14 + 1 + 6 * N          # 15 + 6·N bytes
    hs_start_px = HEADER_PIXELS + AUX_LEN * 8

    if hs_start_px >= len(flat):
        raise ValueError(
            "HS: AUX param block alone exceeds image size. Use a larger image."
        )

    # ── 3. Apply multi-level shifts + embedding ───────────────────────────
    stego   = flat.copy()
    bit_idx = 0
    # Record actual bits embedded per level (may differ from planned cap).
    actual: list[tuple[int, int, int, int]] = []   # (peak, zero, dir, bits_emb)

    for peak, zero, direction, _ in level_plan:
        if bit_idx >= needed_bits:
            actual.append((peak, zero, direction, 0))
            continue
        bits_slice   = data_bits[bit_idx: needed_bits]   # give all remaining
        stego, n_emb = _apply_level(stego, peak, zero, direction, bits_slice, hs_start_px)
        actual.append((peak, zero, direction, n_emb))
        bit_idx += n_emb

    # ── 4. Build AUX block ────────────────────────────────────────────────
    # Pack 112 header LSBs → 14 bytes.
    header_lsbs   = [int(flat[px]) & 1 for px in range(HEADER_PIXELS)]
    header_backup = _pack_bits(header_lsbs)          # 14 bytes
    params_body   = bytes([N])
    for peak, zero, direction, bits_emb in actual:
        dir_byte     = 1 if direction == 1 else 0
        params_body += bytes([peak & 0xFF, zero & 0xFF, dir_byte]) + bits_emb.to_bytes(3, "big")
    aux_block = header_backup + params_body          # 14 + 1 + 6·N bytes
    assert len(aux_block) == AUX_LEN, f"AUX size mismatch {len(aux_block)} != {AUX_LEN}"

    # ── 5. Write AUX block via 1-bit LSB at pixels HEADER_PIXELS..hs_start_px−1
    for j, bit in enumerate(_bytes_to_bits(aux_block)):
        px = HEADER_PIXELS + j
        stego[px] = (int(stego[px]) & 0xFE) | bit

    # ── 6. Write 14-byte header via 1-bit LSB (pixels 0..111) ────────────
    D      = len(encrypted_blob)
    header = (
        MAGIC
        + bytes([VERSION])
        + bytes([RDHMethod.HS])
        + D.to_bytes(4, "big")
        + AUX_LEN.to_bytes(4, "big")
    )
    for j, bit in enumerate(_bytes_to_bits(header)):
        stego[j] = (int(stego[j]) & 0xFE) | bit

    return stego.reshape(pixels.shape)


def extract(stego_pixels: np.ndarray) -> HSResult:
    """
    Extract payload and restore original pixel values from an HS stego image.

    Args:
        stego_pixels: uint8 NumPy array of the stego image.

    Returns:
        HSResult with encrypted_blob and restored_pixels.
    """
    if stego_pixels.dtype != np.uint8:
        raise TypeError("stego_pixels must be a uint8 array.")

    flat = stego_pixels.flatten()

    # ── 1. Read header ────────────────────────────────────────────────────
    header_bytes = _read_1bit_bytes(flat, 0, HEADER_BYTES)
    _validate_header(header_bytes, RDHMethod.HS)
    DATA_LEN = int.from_bytes(header_bytes[6:10], "big")
    AUX_LEN  = int.from_bytes(header_bytes[10:14], "big")

    hs_start_px = HEADER_PIXELS + AUX_LEN * 8

    # ── 2. Read AUX block ─────────────────────────────────────────────────
    aux_block     = _read_1bit_bytes(flat, HEADER_PIXELS, AUX_LEN)
    header_backup = aux_block[:HEADER_BYTES]        # 14 bytes (packed LSBs)
    params_body   = aux_block[HEADER_BYTES:]
    num_levels    = params_body[0]
    header_lsbs   = _unpack_bits(header_backup, HEADER_PIXELS)   # 112 bits

    level_info: list[tuple[int, int, int, int]] = []
    for i in range(num_levels):
        off      = 1 + i * 6
        peak     = params_body[off]
        zero     = params_body[off + 1]
        direction = 1 if params_body[off + 2] == 1 else -1
        bits_emb = int.from_bytes(params_body[off + 3: off + 6], "big")
        level_info.append((peak, zero, direction, bits_emb))

    # ── 3. Extract payload + inverse shift ───────────────────────────────────
    # Level ranges are guaranteed non-overlapping by _plan_levels (blocked-set
    # approach), so forward extraction order is safe.
    stego     = flat.copy()
    collected: list[int] = []

    for peak, zero, direction, bits_emb in level_info:
        bits_this, stego = _inverse_level(stego, peak, zero, direction, bits_emb, hs_start_px)
        collected.extend(bits_this)

    needed_bits = DATA_LEN * 8
    if len(collected) < needed_bits:
        raise ValueError(
            f"HS extraction: recovered {len(collected)}/{needed_bits} bits. "
            "Image may be corrupt."
        )

    encrypted_blob = _bits_to_bytes(collected[:needed_bits])

    # ── 4. Restore header pixels from packed backup ───────────────────────
    for px in range(HEADER_PIXELS):
        stego[px] = (int(stego[px]) & 0xFE) | header_lsbs[px]

    return HSResult(
        encrypted_blob=encrypted_blob,
        restored_pixels=stego.reshape(stego_pixels.shape),
    )


# ─── Level helpers ────────────────────────────────────────────────────────────

def _plan_levels(
    flat: np.ndarray,
    needed_bits: int,
    max_levels: int = 16,
) -> tuple[list[tuple[int, int, int, int]], int]:
    """
    Plan multi-level histogram shifting until cumulative capacity ≥ needed_bits.

    Each level's affected range (peak..zero inclusive) must not overlap with
    any previous level's range. This ensures extract-level-order-independence.

    Returns:
        (level_plan, total_cap)
        level_plan: list of (peak, zero, direction, level_cap)
    """
    working     = flat.copy()
    plan: list[tuple[int, int, int, int]] = []
    total_cap   = 0
    # Track ranges that are off-limits: any value involved in previous levels.
    blocked: set[int] = set()

    for _ in range(max_levels):
        result = _find_peak_zero_unblocked(working, blocked)
        if result is None:
            break
        peak, zero, direction, cap = result
        if cap == 0:
            break

        plan.append((peak, zero, direction, cap))
        total_cap += cap

        # Block the entire range used by this level so future levels don't
        # pick peaks or zeros inside it (prevents extraction ambiguity).
        lo = min(peak, zero)
        hi = max(peak, zero)
        blocked.update(range(lo, hi + 1))

        if total_cap >= needed_bits:
            break

        # Simulate shift so the next find_peak sees updated histogram.
        working = _shift_only(working, peak, zero, direction, start_px=0)

    return plan, total_cap


def _find_peak_zero_unblocked(
    arr: np.ndarray,
    blocked: set[int],
) -> tuple[int, int, int, int] | None:
    """
    Find the best (peak, zero, direction, capacity) where neither the peak
    nor the adjacent zero falls in the *blocked* set.

    Returns None if no suitable pair is found.
    """
    counts = np.bincount(arr.astype(np.int32), minlength=256)

    # Sort by frequency descending.
    ranked = sorted(range(256), key=lambda v: -counts[v])

    for peak in ranked:
        if counts[peak] == 0:
            break
        if peak in blocked:
            continue

        cap = int(counts[peak])

        # Find nearest zero to the right that's not blocked.
        zero_r = None
        for v in range(peak + 1, 256):
            if counts[v] == 0 and v not in blocked:
                zero_r = v
                break
            if v in blocked:
                break   # can't cross blocked territory

        # Find nearest zero to the left that's not blocked.
        zero_l = None
        for v in range(peak - 1, -1, -1):
            if counts[v] == 0 and v not in blocked:
                zero_l = v
                break
            if v in blocked:
                break

        if zero_r is None and zero_l is None:
            continue    # can't find an unblocked zero; try next peak

        # Choose closest zero.
        if zero_r is None:
            zero, direction = zero_l, -1
        elif zero_l is None:
            zero, direction = zero_r, +1
        else:
            dist_r = zero_r - peak
            dist_l = peak - zero_l
            if dist_l < dist_r:
                zero, direction = zero_l, -1
            else:
                zero, direction = zero_r, +1

        return peak, zero, direction, cap

    return None


def _shift_only(
    arr: np.ndarray,
    peak: int,
    zero: int,
    direction: int,
    start_px: int,
) -> np.ndarray:
    """Apply the histogram shift (no embedding) for planning purposes."""
    out    = arr.copy()
    region = out[start_px:]
    if direction == 1:
        mask = (region > peak) & (region < zero)
    else:
        mask = (region > zero) & (region < peak)
    region[mask] = (region[mask].astype(np.int16) + direction).astype(np.uint8)
    out[start_px:] = region
    return out


def _apply_level(
    stego: np.ndarray,
    peak: int,
    zero: int,
    direction: int,
    bits: list[int],
    start_px: int,
) -> tuple[np.ndarray, int]:
    """
    Apply one level of histogram shifting and embed bits at peak pixels.

    Shift: pixels strictly between peak and zero move by +direction.
    Embed: the first len(bits) peak pixels become peak (bit=0) or peak+direction (bit=1).

    Returns:
        (modified array, number of bits actually embedded)
    """
    out      = stego.copy()
    region   = out[start_px:]
    embedded = 0

    # Shift pixels between peak and zero (exclusive).
    if direction == 1:
        mask = (region > peak) & (region < zero)
    else:
        mask = (region > zero) & (region < peak)
    region[mask] = (region[mask].astype(np.int16) + direction).astype(np.uint8)

    # Embed at peak pixels (sequential scan).
    for idx in range(len(region)):
        if embedded >= len(bits):
            break
        if int(region[idx]) == peak:
            if bits[embedded] == 1:
                region[idx] = np.uint8(peak + direction)
            embedded += 1

    out[start_px:] = region
    return out, embedded


def _inverse_level(
    stego: np.ndarray,
    peak: int,
    zero: int,
    direction: int,
    bits_embedded: int,
    start_px: int,
) -> tuple[list[int], np.ndarray]:
    """
    Extract exactly *bits_embedded* bits from this level and inverse-shift.

    For direction=+1 (zero > peak):
      - After forward pass: embedded pixels at P (bit=0) or P+1 (bit=1);
        shifted pixels at P+2..Z (were originally P+1..Z-1).
      - Extraction: scan region; first bits_embedded encounters of P or P+1
        yield extracted bits (P+1 → restore to P).
      - Inverse shift: all remaining values in [P+2, Z] → v−1.

    For direction=−1 (zero < peak): symmetric.

    Returns:
        (extracted_bits list, restored array)
    """
    out    = stego.copy()
    region = out[start_px:]
    bits: list[int] = []
    found = 0

    # Step 1: extract bits from embedded pixels (in scan order).
    for idx in range(len(region)):
        if found >= bits_embedded:
            break
        v = int(region[idx])
        if v == peak:
            bits.append(0)
            found += 1
        elif v == peak + direction:
            bits.append(1)
            region[idx] = np.uint8(peak)    # restore bit-1 pixel to peak
            found += 1

    # Step 2: inverse-shift the pixels that were shifted during embedding.
    # These sit at  [peak+2*direction .. zero]  (exclusive of peak+direction
    # which now only holds restored peaks and unembedded peaks).
    if direction == 1:
        # Shifted pixels are at values [peak+2, zero] inclusive.
        mask = (region >= peak + 2) & (region <= zero)
        region[mask] = (region[mask].astype(np.int16) - 1).astype(np.uint8)
    else:
        # direction == -1: shifted pixels are at values [zero, peak-2] inclusive.
        mask = (region >= zero) & (region <= peak - 2)
        region[mask] = (region[mask].astype(np.int16) + 1).astype(np.uint8)

    out[start_px:] = region
    return bits, out


# ─── Bit / byte utilities ─────────────────────────────────────────────────────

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
    """Pack a list of 0/1 ints into bytes MSB-first."""
    return _bits_to_bytes(bits)


def _unpack_bits(data: bytes, n_bits: int) -> list[int]:
    """Unpack bytes into a list of exactly n_bits 0/1 ints (MSB-first)."""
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
            f"but HS extractor was called."
        )
