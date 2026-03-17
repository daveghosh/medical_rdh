"""
src/crypto/aes_cipher.py
────────────────────────
AES-256-GCM authenticated encryption / decryption.

GCM mode provides:
  • Confidentiality  — ciphertext reveals nothing about plaintext.
  • Integrity        — a forged or corrupted ciphertext is rejected.
  • Authentication   — an optional "associated data" (AAD) field can be
                       bound to the ciphertext without being encrypted;
                       here we bind the image SHA-256 hash so it cannot
                       be swapped between images.

Wire format (bytes written/read from the stego payload):
  [nonce (12 B)] [tag (16 B)] [ciphertext (variable)]
"""

import os
import sys
from pathlib import Path

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config


def encrypt(
    plaintext: bytes,
    key: bytes,
    associated_data: bytes | None = None,
) -> bytes:
    """
    Encrypt *plaintext* with AES-256-GCM.

    Args:
        plaintext:       Raw bytes to encrypt (e.g. JSON metadata).
        key:             32-byte AES key.
        associated_data: Optional bytes authenticated but not encrypted
                         (e.g. the image's SHA-256 hash).  Pass the same
                         value to decrypt() or verification will fail.

    Returns:
        nonce (12 B) + tag (16 B) + ciphertext  — all concatenated.
    """
    if len(key) != config.AES_KEY_BYTES:
        raise ValueError(f"AES key must be {config.AES_KEY_BYTES} bytes.")

    nonce = os.urandom(config.AES_NONCE_BYTES)
    aesgcm = AESGCM(key)
    # AESGCM.encrypt() appends the 16-byte GCM authentication tag to the
    # ciphertext automatically.
    ciphertext_with_tag = aesgcm.encrypt(nonce, plaintext, associated_data)
    return nonce + ciphertext_with_tag


def decrypt(
    ciphertext_blob: bytes,
    key: bytes,
    associated_data: bytes | None = None,
) -> bytes:
    """
    Decrypt an AES-256-GCM blob produced by :func:`encrypt`.

    Args:
        ciphertext_blob: nonce + tag + ciphertext (output of encrypt()).
        key:             32-byte AES key.
        associated_data: Must match the value used during encryption.

    Returns:
        Original plaintext bytes.

    Raises:
        cryptography.exceptions.InvalidTag: if the ciphertext or AAD was
            tampered with — do NOT ignore this exception.
    """
    if len(key) != config.AES_KEY_BYTES:
        raise ValueError(f"AES key must be {config.AES_KEY_BYTES} bytes.")
    if len(ciphertext_blob) < config.AES_NONCE_BYTES:
        raise ValueError("Ciphertext blob is too short to contain a nonce.")

    nonce = ciphertext_blob[: config.AES_NONCE_BYTES]
    ct    = ciphertext_blob[config.AES_NONCE_BYTES :]
    aesgcm = AESGCM(key)
    return aesgcm.decrypt(nonce, ct, associated_data)
