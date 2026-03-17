"""
src/crypto/key_manager.py
─────────────────────────
Generate, persist, and load cryptographic keys:
  • ECDSA P-256 key pair  — used to sign/verify image hashes.
  • AES-256 raw key       — used to encrypt/decrypt metadata payloads.

The ECDSA private key is PEM-encoded and (optionally) password-protected.
The AES key is a raw 32-byte binary file; protect it with OS-level permissions.
"""

import os
import sys
from pathlib import Path

from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.backends import default_backend

# Allow running from repository root without installing the package.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config


# ─── ECDSA Key Pair ───────────────────────────────────────────────────────────

def generate_ecdsa_keypair(
    private_key_path: Path = config.PRIVATE_KEY_FILE,
    public_key_path: Path  = config.PUBLIC_KEY_FILE,
    password: bytes | None = None,
) -> tuple[ec.EllipticCurvePrivateKey, ec.EllipticCurvePublicKey]:
    """
    Generate a new ECDSA P-256 key pair and save both keys to PEM files.

    Args:
        private_key_path: Destination for the PEM-encoded private key.
        public_key_path:  Destination for the PEM-encoded public key.
        password:         Optional passphrase to encrypt the private key.

    Returns:
        (private_key, public_key) objects.
    """
    private_key_path.parent.mkdir(parents=True, exist_ok=True)

    private_key = ec.generate_private_key(ec.SECP256R1(), default_backend())
    public_key  = private_key.public_key()

    # Serialise private key — BestAvailableEncryption if password supplied.
    encryption = (
        serialization.BestAvailableEncryption(password)
        if password
        else serialization.NoEncryption()
    )
    pem_private = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=encryption,
    )
    pem_public = public_key.public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )

    private_key_path.write_bytes(pem_private)
    public_key_path.write_bytes(pem_public)
    # Restrict permissions on private key file (Unix-like OSes).
    try:
        os.chmod(private_key_path, 0o600)
    except AttributeError:
        pass  # Windows; rely on NTFS ACLs instead.

    return private_key, public_key


def load_private_key(
    path: Path = config.PRIVATE_KEY_FILE,
    password: bytes | None = None,
) -> ec.EllipticCurvePrivateKey:
    """Load an ECDSA private key from a PEM file."""
    return serialization.load_pem_private_key(
        path.read_bytes(), password=password, backend=default_backend()
    )


def load_public_key(
    path: Path = config.PUBLIC_KEY_FILE,
) -> ec.EllipticCurvePublicKey:
    """Load an ECDSA public key from a PEM file."""
    return serialization.load_pem_public_key(
        path.read_bytes(), backend=default_backend()
    )


# ─── AES-256 Key ─────────────────────────────────────────────────────────────

def generate_aes_key(
    path: Path = config.AES_KEY_FILE,
) -> bytes:
    """
    Generate a cryptographically secure 256-bit AES key and save it to disk.

    Returns:
        Raw 32-byte key.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    key = os.urandom(config.AES_KEY_BYTES)
    path.write_bytes(key)
    try:
        os.chmod(path, 0o600)
    except AttributeError:
        pass
    return key


def load_aes_key(path: Path = config.AES_KEY_FILE) -> bytes:
    """Load the raw AES key from disk and validate its length."""
    key = path.read_bytes()
    if len(key) != config.AES_KEY_BYTES:
        raise ValueError(
            f"Expected {config.AES_KEY_BYTES}-byte AES key, got {len(key)} bytes."
        )
    return key


def generate_all_keys(password: bytes | None = None) -> None:
    """Convenience helper: generate both key types at once."""
    priv, pub = generate_ecdsa_keypair(password=password)
    aes = generate_aes_key()
    print(f"[key_manager] ECDSA private key  → {config.PRIVATE_KEY_FILE}")
    print(f"[key_manager] ECDSA public  key  → {config.PUBLIC_KEY_FILE}")
    print(f"[key_manager] AES-256 key        → {config.AES_KEY_FILE}")
