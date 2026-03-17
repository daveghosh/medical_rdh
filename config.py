"""
config.py — Global constants and path configuration.
"""

from pathlib import Path

# ─── Project Paths ────────────────────────────────────────────────────────────
ROOT_DIR        = Path(__file__).resolve().parent
DATA_DIR        = ROOT_DIR / "data"
SAMPLE_DIR      = DATA_DIR / "sample_images"
OUTPUT_DIR      = DATA_DIR / "output"
KEYS_DIR        = DATA_DIR / "keys"

# ─── Reversible Data Hiding Method ──────────────────────────────────────────
class RDHMethod:
    """Integer constants identifying the embedding algorithm."""
    LSB = 0   # Least-Significant Bit substitution  (fastest, moderate reversibility)
    DE  = 1   # Difference Expansion — Tian 2003    (high quality, limited capacity)
    HS  = 2   # Histogram Shifting   — Ni 2006       (lowest distortion, lowest capacity)

METHOD_NAMES: dict = {0: "lsb", 1: "de", 2: "hs"}
METHOD_IDS:   dict = {"lsb": 0, "de": 1, "hs": 2}

# ─── Payload / Steganography Settings ─────────────────────────────────────────
# Number of least-significant bits modified per pixel channel (LSB mode only).
# 1 → virtually imperceptible change (max PSNR preservation).
# 2 → doubles capacity at cost of slight quality loss.
BITS_PER_PIXEL: int = 1

# Magic bytes written at the very start of every embedded payload.
# Used to quickly confirm a stego image was produced by this tool.
PAYLOAD_MAGIC: bytes = b"RDHT"   # Reversible Data Hiding Tool

# Payload format version (bumped when the binary layout changes).
PAYLOAD_VERSION: int = 1

# ── Unified 14-byte header (all methods, always written via 1-bit LSB) ────────
#   [0 :4 ]  MAGIC     (4 B) = b"RDHT"
#   [4 :5 ]  VERSION   (1 B) = 1
#   [5 :6 ]  METHOD    (1 B) = RDHMethod.{LSB|DE|HS}
#   [6 :10]  DATA_LEN  (4 B, big-endian uint32) — length of AES-GCM blob
#   [10:14]  AUX       (4 B, big-endian uint32) — method-specific:
#              LSB: high byte = bits_per_pixel, low 3 bytes = backup_len
#              DE : location_map_len in bytes
#              HS : hs_params_len in bytes
HEADER_BYTES:  int = 14
HEADER_PIXELS: int = 112   # 14 * 8 — number of pixels used for the header (1-bit LSB)

# ─── Cryptography Settings ────────────────────────────────────────────────────
# AES-256-GCM
AES_KEY_BYTES: int  = 32    # 256-bit key
AES_NONCE_BYTES: int = 12   # 96-bit nonce (GCM standard)

# ECDSA — NIST P-256 (secp256r1)
ECDSA_CURVE = "secp256r1"

# Default key file names (stored in KEYS_DIR after generation)
PRIVATE_KEY_FILE = KEYS_DIR / "ecdsa_private.pem"
PUBLIC_KEY_FILE  = KEYS_DIR / "ecdsa_public.pem"
AES_KEY_FILE     = KEYS_DIR / "aes_key.bin"   # Raw 32-byte key

# ─── Supported Input Formats ──────────────────────────────────────────────────
SUPPORTED_EXTENSIONS = {".png", ".tiff", ".tif", ".dcm"}
LOSSLESS_OUTPUT_EXTENSION = ".png"  # Stego images must be lossless
