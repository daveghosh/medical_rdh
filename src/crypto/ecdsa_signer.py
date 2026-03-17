"""
src/crypto/ecdsa_signer.py
──────────────────────────
ECDSA P-256 (secp256r1) digital signature helpers.

A signature over the image's SHA-256 hash binds the image content to the
embedded metadata.  Any single-pixel modification invalidates the signature
even before AES decryption is attempted.

Signature format stored inside the payload:
  Raw fixed-width 64-byte format: r (32 B, big-endian) || s (32 B, big-endian).
  Using a fixed-size format (instead of variable-length DER) keeps the JSON
  bundle size deterministic, which allows the embed pipeline to compute the
  exact payload length before deciding which pixels to canonicalise for the
  integrity hash.
"""

import sys
from pathlib import Path

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.utils import (
    decode_dss_signature,
    encode_dss_signature,
    Prehashed,
)
from cryptography.exceptions import InvalidSignature

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

RAW_SIG_BYTES = 64   # r (32 B) || s (32 B)


def sign(image_hash: bytes, private_key: ec.EllipticCurvePrivateKey) -> bytes:
    """
    Sign a SHA-256 *image_hash* with *private_key*.

    The hash is signed directly (Prehashed) so the caller controls which
    bytes are committed to — typically the canonical SHA-256 of the pixel
    array (backup region LSBs zeroed) used at both embed and verify time.

    Args:
        image_hash:  32-byte SHA-256 digest.
        private_key: ECDSA P-256 private key.

    Returns:
        64-byte raw signature: r (32 B big-endian) || s (32 B big-endian).
    """
    if len(image_hash) != 32:
        raise ValueError("image_hash must be a 32-byte SHA-256 digest.")

    der_sig = private_key.sign(
        image_hash,
        ec.ECDSA(Prehashed(hashes.SHA256())),
    )
    r, s = decode_dss_signature(der_sig)
    return r.to_bytes(32, "big") + s.to_bytes(32, "big")


def verify(
    image_hash: bytes,
    signature: bytes,
    public_key: ec.EllipticCurvePublicKey,
) -> bool:
    """
    Verify a raw ECDSA *signature* over *image_hash*.

    Args:
        image_hash: 32-byte SHA-256 digest of the pixel data.
        signature:  64-byte raw signature r||s (from :func:`sign`).
        public_key: Matching ECDSA P-256 public key.

    Returns:
        True if valid, False if the signature or hash does not match.
    """
    if len(image_hash) != 32:
        raise ValueError("image_hash must be a 32-byte SHA-256 digest.")
    if len(signature) != RAW_SIG_BYTES:
        raise ValueError(
            f"Expected {RAW_SIG_BYTES}-byte raw signature, got {len(signature)} bytes."
        )

    r = int.from_bytes(signature[:32], "big")
    s = int.from_bytes(signature[32:], "big")
    der_sig = encode_dss_signature(r, s)

    try:
        public_key.verify(
            der_sig,
            image_hash,
            ec.ECDSA(Prehashed(hashes.SHA256())),
        )
        return True
    except InvalidSignature:
        return False
