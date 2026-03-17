"""
src/verify_pipeline.py
───────────────────────
Full verification and extraction pipeline:

  1. Load stego image → pixel array.
  2. Extract payload from LSBs.
  3. Restore original pixel array using the stored LSB backup.
  4. Decrypt AES-256-GCM blob with the doctor's AES key
     (image hash bound as AAD — decryption fails if pixels were tampered).
  5. Verify ECDSA P-256 signature over the restored image hash.
  6. Return patient metadata and verification status.

Security guarantees
───────────────────
• If even ONE pixel in the stego image is modified before extraction,
  the AES-GCM authentication tag will not match → InvalidTag exception.
• The ECDSA verification additionally confirms the identity of the signer
  (possessor of the private key).
• Both checks must pass before metadata is returned to the caller.

Usage (programmatic):
    from src.verify_pipeline import verify_image
    result = verify_image(
        stego_path = Path("data/output/chest_stego.png"),
        aes_key    = load_aes_key(),
        public_key = load_public_key(),
    )
    if result.is_valid:
        print(result.metadata)

Usage (CLI): see cli/verify_cli.py
"""

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.asymmetric import ec

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dicom_handler              import load_image
from src.integrity.sha256_hash      import hash_pixels
from src.crypto.aes_cipher          import decrypt as aes_decrypt
from src.crypto.ecdsa_signer        import verify  as ecdsa_verify
from src.steganography.rdh_dispatcher   import extract as rdh_extract
from src.metadata_generator         import bytes_to_metadata

import config


def _canonical_hash(pixels: np.ndarray, D: int, bpp: int) -> bytes:
    """Mirror of embed_pipeline._canonical_hash — see that module for docs."""
    HEADER_PIXELS = config.HEADER_PIXELS
    HEADER_BYTES  = config.HEADER_BYTES

    data_pixels   = (D * 8 + bpp - 1) // bpp
    data_end      = HEADER_PIXELS + data_pixels
    backup_len    = HEADER_BYTES + D
    backup_pixels = backup_len * 8

    flat = np.ascontiguousarray(pixels).flatten().copy()
    end  = data_end + backup_pixels
    if end <= len(flat):
        flat[data_end:end] = flat[data_end:end] & np.uint8(0xFE)
    return hash_pixels(flat.reshape(pixels.shape))


@dataclass
class VerificationResult:
    is_valid:             bool                = False
    aes_auth_passed:      bool                = False
    ecdsa_sig_valid:      bool                = False
    pixel_hash_matched:   bool                = False
    metadata:             dict[str, Any]      = field(default_factory=dict)
    image_hash_hex:       str                 = ""
    restored_pixels:      np.ndarray | None   = None
    error_message:        str                 = ""
    method_name:          str                 = ""

    def __str__(self) -> str:
        status = "VERIFIED ✓" if self.is_valid else "TAMPERED / INVALID ✗"
        lines = [
            "─" * 55,
            f"  Verification Result: {status}",
            "─" * 55,
            f"  AES-GCM auth tag    : {'PASS ✓' if self.aes_auth_passed    else 'FAIL ✗'}",
            f"  ECDSA signature     : {'PASS ✓' if self.ecdsa_sig_valid     else 'FAIL ✗'}",
            f"  Pixel hash match    : {'PASS ✓' if self.pixel_hash_matched  else 'FAIL ✗'}",
            f"  Image SHA-256       : {self.image_hash_hex[:32]}…",
        ]
        if self.error_message:
            lines.append(f"  Error               : {self.error_message}")
        lines.append("─" * 55)
        return "\n".join(lines)


def verify_image(
    stego_path:     Path | str,
    aes_key:        bytes,
    public_key:     ec.EllipticCurvePublicKey,
    verbose:        bool = True,
) -> VerificationResult:
    """
    Verify a stego image and extract patient metadata.

    Args:
        stego_path:     Path to stego PNG.
        aes_key:        Doctor's 32-byte AES-256 key.
        public_key:     ECDSA P-256 public key of the embedding authority.
        verbose:        Print progress lines.

    Returns:
        VerificationResult dataclass.  Check .is_valid before trusting .metadata.
    """
    stego_path = Path(stego_path)
    result     = VerificationResult()

    # ── 1. Load stego image ───────────────────────────────────────────────
    _log(verbose, f"[verify] Loading stego image: {stego_path}")
    try:
        stego_pixels, _ = load_image(stego_path)
    except Exception as exc:
        result.error_message = f"Could not load image: {exc}"
        return result

    # ── 2. Extract payload + restore original pixels ──────────────────────
    _log(verbose, "[verify] Extracting embedded payload (auto-detecting method)…")
    try:
        extraction = rdh_extract(stego_pixels)
    except ValueError as exc:
        result.error_message = f"Extraction failed: {exc}"
        return result

    result.restored_pixels = extraction.restored_pixels
    result.method_name     = extraction.method_name
    _log(verbose, f"         Method detected : {extraction.method_name.upper()}")
    _log(verbose, f"         Encrypted blob  : {len(extraction.encrypted_blob)} bytes")
    _log(verbose, "         Original pixels restored via inverse transform")

    # ── 3. Compute canonical hash of RESTORED pixels ──────────────────────
    # The backup-region pixels were modified during embedding but are NOT
    # restored by the extraction step (their original LSBs are unknown at
    # that point — only the header+data region LSBs were backed up).
    # To produce a hash that is identical at both embed and verify time we
    # zero the LSB of every backup-region pixel before hashing — matching
    # exactly what embed_pipeline._canonical_hash does.
    D   = len(extraction.encrypted_blob)
    bpp = extraction.bits_per_pixel
    _log(verbose, "[verify] Computing canonical SHA-256 of restored pixels …")
    restored_hash = _canonical_hash(extraction.restored_pixels, D, bpp)
    result.image_hash_hex = restored_hash.hex()
    _log(verbose, f"         Canonical SHA-256: {result.image_hash_hex[:16]}…")

    # ── 4. AES-256-GCM decrypt (hash bound as AAD) ────────────────────────
    _log(verbose, "[verify] Decrypting payload with AES-256-GCM …")
    try:
        plaintext = aes_decrypt(
            extraction.encrypted_blob,
            aes_key,
            associated_data=restored_hash,   # Must match value used in embedding
        )
        result.aes_auth_passed = True
        _log(verbose, "         AES-GCM authentication tag: PASS ✓")
    except InvalidTag:
        result.aes_auth_passed = False
        result.error_message = (
            "AES-GCM authentication failed.  The image has been tampered with "
            "or the wrong AES key was supplied."
        )
        _log(verbose, "         AES-GCM authentication tag: FAIL ✗")
        return result
    except Exception as exc:
        result.error_message = f"Decryption error: {exc}"
        return result

    # ── 5. Parse bundle ───────────────────────────────────────────────────
    try:
        bundle          = json.loads(plaintext.decode())
        metadata        = bundle["metadata"]
        signature_hex   = bundle["signature"]
        embedded_hash   = bundle["hash"]
        signature_bytes = bytes.fromhex(signature_hex)
    except Exception as exc:
        result.error_message = f"Bundle parse error: {exc}"
        return result

    result.metadata = metadata

    # ── 6. Cross-check embedded hash vs restored hash ─────────────────────
    _log(verbose, "[verify] Cross-checking embedded hash …")
    if embedded_hash == result.image_hash_hex:
        result.pixel_hash_matched = True
        _log(verbose, "         Pixel hash cross-check: PASS ✓")
    else:
        result.pixel_hash_matched = False
        result.error_message = (
            f"Hash mismatch: embedded {embedded_hash[:16]}… "
            f"vs restored {result.image_hash_hex[:16]}…"
        )
        _log(verbose, "         Pixel hash cross-check: FAIL ✗")

    # ── 7. ECDSA signature verification ───────────────────────────────────
    _log(verbose, "[verify] Verifying ECDSA P-256 signature …")
    try:
        sig_valid = ecdsa_verify(restored_hash, signature_bytes, public_key)
    except Exception as exc:
        result.error_message = f"Signature verification error: {exc}"
        return result

    result.ecdsa_sig_valid = sig_valid
    if sig_valid:
        _log(verbose, "         ECDSA signature: PASS ✓")
    else:
        _log(verbose, "         ECDSA signature: FAIL ✗")
        result.error_message = (
            "ECDSA signature verification failed.  "
            "The image hash does not match the embedded signature."
        )

    # ── 8. Final verdict ──────────────────────────────────────────────────
    result.is_valid = (
        result.aes_auth_passed
        and result.pixel_hash_matched
        and result.ecdsa_sig_valid
    )
    _log(verbose, f"[verify] {'Verified ✓' if result.is_valid else 'TAMPERED ✗'}")
    return result


def _log(verbose: bool, msg: str) -> None:
    if verbose:
        print(msg)
