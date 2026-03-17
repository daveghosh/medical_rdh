"""
src/embed_pipeline.py
──────────────────────
Full embedding pipeline:

  1. Load image (DICOM / PNG / TIFF) → uint8 pixel array.
  2. Merge surviving DICOM tags with mock patient metadata.
  3. Hash original pixel array with SHA-256.
  4. Sign hash with ECDSA P-256 private key.
  5. Bundle metadata + signature → JSON.
  6. Encrypt bundle with AES-256-GCM (image hash bound as AAD).
  7. Embed ciphertext into image LSBs (with original-LSB backup).
  8. Save stego image as lossless PNG.
  9. Return a summary dict.

Usage (programmatic):
    from src.embed_pipeline import embed_image

    result = embed_image(
        image_path   = Path("data/sample_images/chest.dcm"),
        output_path  = Path("data/output/chest_stego.png"),
        aes_key      = load_aes_key(),
        private_key  = load_private_key(),
    )

Usage (CLI): see cli/embed_cli.py
"""

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dicom_handler        import load_image, save_image
from src.metadata_generator   import (
    generate_mock_metadata,
    metadata_to_bytes,
)
from src.integrity.sha256_hash  import hash_pixels
from src.crypto.aes_cipher      import encrypt as aes_encrypt
from src.crypto.ecdsa_signer    import sign     as ecdsa_sign, RAW_SIG_BYTES
from src.steganography.rdh_dispatcher import embed as rdh_embed

from cryptography.hazmat.primitives.asymmetric import ec
import config

# Fixed lengths that make bundle size deterministic when raw sigs are used.
_SIG_HEX_CHARS  = RAW_SIG_BYTES * 2   # 128
_HASH_HEX_CHARS = 32 * 2              # 64  (SHA-256 is always 32 bytes)


def _canonical_hash(
    pixels: np.ndarray,
    D: int,
    bpp: int,
) -> bytes:
    """
    Return SHA-256 of *pixels* with the LSB of each backup-region pixel
    zeroed so that both the embed and verify pipelines commit to exactly
    the same bytes.

    Background
    ──────────
    The LSB embed scheme writes (HEADER_BYTES + D) bytes of LSB backup into
    pixels [data_end, data_end + backup_pixels).  After extraction only the
    header+data regions are restored; the backup-region pixels retain the
    embedded backup bits in bit-0.  By masking bit-0 of those pixels before
    hashing on both sides we get a canonical value that is identical at
    embed time (from original pixels) and at verify time (from restored
    pixels).
    """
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


def embed_image(
    image_path:   Path | str,
    output_path:  Path | str,
    aes_key:      bytes,
    private_key:  ec.EllipticCurvePrivateKey,
    metadata_overrides: dict[str, Any] | None = None,
    metadata_seed:      int | None = None,
    bits_per_pixel:     int = config.BITS_PER_PIXEL,
    method:             str = "lsb",
    verbose:            bool = True,
) -> dict[str, Any]:
    """
    Run the full embed pipeline on a single image.

    Args:
        image_path:          Source image (.dcm / .png / .tiff).
        output_path:         Where to write the stego PNG.
        aes_key:             32-byte AES-256 key (doctor's secret).
        private_key:         ECDSA P-256 private key for signing.
        metadata_overrides:  Dict of fields that override generated values.
        metadata_seed:       Optional seed for reproducible mock data.
        bits_per_pixel:      LSBs used per pixel channel (1 or 2; only for LSB method).
        method:              RDH algorithm: 'lsb', 'de', or 'hs'.
        verbose:             Print progress lines.

    Returns:
        Summary dict with keys: image_hash_hex, signature_hex,
        payload_bytes, output_path.
    """
    image_path  = Path(image_path)
    output_path = Path(output_path)

    _log(verbose, f"[embed] Loading image: {image_path}")
    pixels, dicom_meta = load_image(image_path)

    # ── 1. Generate and merge metadata ───────────────────────────────────
    _log(verbose, "[embed] Generating patient metadata …")
    overrides = dict(dicom_meta)
    if metadata_overrides:
        overrides.update(metadata_overrides)
    metadata = generate_mock_metadata(seed=metadata_seed, overrides=overrides)
    metadata_bytes = metadata_to_bytes(metadata)
    _log(verbose, f"         Metadata: {len(metadata_bytes)} bytes JSON")

    # ── 2. Compute canonical image hash ──────────────────────────────────────
    # The bundle size (and therefore the payload D) depends on the signature
    # length.  Because sign() now returns a *fixed* 64-byte raw signature
    # (_SIG_HEX_CHARS = 128 hex chars) we can predict D exactly from the
    # metadata alone — without actually signing first.
    _probe_bundle = json.dumps(
        {
            "metadata":  metadata,
            "signature": "0" * _SIG_HEX_CHARS,
            "hash":      "0" * _HASH_HEX_CHARS,
        },
        separators=(",", ":"),
    ).encode()
    D_predicted = len(_probe_bundle) + 12 + 16   # nonce (12 B) + GCM tag (16 B)

    _log(verbose, "[embed] Computing canonical SHA-256 of image …")
    image_hash = _canonical_hash(pixels, D_predicted, bits_per_pixel)
    _log(verbose, f"         Canonical SHA-256: {image_hash.hex()[:16]}…")

    # ── 3. ECDSA sign hash ────────────────────────────────────────────────
    _log(verbose, "[embed] Signing image hash with ECDSA P-256 …")
    signature = ecdsa_sign(image_hash, private_key)
    _log(verbose, f"         Signature: {len(signature)} bytes DER")

    # ── 4. Bundle → AES-256-GCM ───────────────────────────────────────────
    _log(verbose, "[embed] Encrypting payload with AES-256-GCM …")
    bundle = json.dumps(
        {
            "metadata":  metadata,
            "signature": signature.hex(),   # hex-encode DER bytes
            "hash":      image_hash.hex(),  # include for convenience
        },
        separators=(",", ":"),
    ).encode()
    # Bind the image hash as AAD — the ciphertext decryption will fail if
    # the AAD supplied at decryption time doesn't match.
    encrypted_blob = aes_encrypt(bundle, aes_key, associated_data=image_hash)
    _log(verbose, f"         Encrypted blob: {len(encrypted_blob)} bytes")

    # ── 5. Capacity / info line ──────────────────────────────────────────
    D          = len(encrypted_blob)
    total_bits = (config.HEADER_BYTES + D) * 8 * 2   # rough header+data+backup
    capacity   = pixels.size * bits_per_pixel
    pct        = total_bits / capacity * 100
    _log(verbose, f"[embed] Payload: {D} B → ~{total_bits} bits needed "
                  f"/ {capacity} available ({pct:.1f}%) [method={method}]")

    # ── 6. RDH embed ──────────────────────────────────────────────────────
    _log(verbose, f"[embed] Embedding payload via '{method}' …")
    stego_pixels = rdh_embed(pixels, encrypted_blob, method=method, bits_per_pixel=bits_per_pixel)

    # ── 7. Save stego image ───────────────────────────────────────────────
    _log(verbose, f"[embed] Saving stego image → {output_path}")
    save_image(stego_pixels, output_path)

    summary = {
        "image_path":        str(image_path),
        "output_path":       str(output_path.with_suffix(".png")),
        "image_shape":       list(pixels.shape),
        "image_hash_hex":    image_hash.hex(),
        "signature_hex":     signature.hex(),
        "metadata_fields":   list(metadata.keys()),
        "payload_bytes":     len(encrypted_blob),
        "total_embed_bits":  total_bits,
        "capacity_pct":      round(pct, 2),
        "bits_per_pixel":    bits_per_pixel,
        "method":            method,
    }
    _log(verbose, "[embed] Done. ✓")
    return summary


def _log(verbose: bool, msg: str) -> None:
    if verbose:
        print(msg)
