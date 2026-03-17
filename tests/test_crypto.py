"""tests/test_crypto.py — Unit tests for AES-256-GCM, ECDSA, and key manager."""

import os
import sys
import tempfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.crypto.aes_cipher   import encrypt, decrypt
from src.crypto.ecdsa_signer import sign, verify
from src.crypto.key_manager  import (
    generate_ecdsa_keypair,
    generate_aes_key,
    load_aes_key,
    load_private_key,
    load_public_key,
)


# ─── AES-256-GCM ──────────────────────────────────────────────────────────────

class TestAESCipher:
    def test_roundtrip(self):
        key       = os.urandom(32)
        plaintext = b"Hello, medical world!"
        blob      = encrypt(plaintext, key)
        assert decrypt(blob, key) == plaintext

    def test_roundtrip_with_aad(self):
        key       = os.urandom(32)
        plaintext = b"Patient data"
        aad       = b"image_hash_here_32_bytes________"
        blob      = encrypt(plaintext, key, associated_data=aad)
        assert decrypt(blob, key, associated_data=aad) == plaintext

    def test_wrong_key_raises(self):
        from cryptography.exceptions import InvalidTag
        key1 = os.urandom(32)
        key2 = os.urandom(32)
        blob = encrypt(b"secret", key1)
        with pytest.raises(InvalidTag):
            decrypt(blob, key2)

    def test_tampered_ciphertext_raises(self):
        from cryptography.exceptions import InvalidTag
        key  = os.urandom(32)
        blob = bytearray(encrypt(b"secret", key))
        # Flip a bit in the ciphertext region.
        blob[-1] ^= 0xFF
        with pytest.raises(InvalidTag):
            decrypt(bytes(blob), key)

    def test_wrong_aad_raises(self):
        from cryptography.exceptions import InvalidTag
        key  = os.urandom(32)
        blob = encrypt(b"data", key, associated_data=b"correct_aad")
        with pytest.raises(InvalidTag):
            decrypt(blob, key, associated_data=b"wrong_aad")

    def test_bad_key_length_raises(self):
        with pytest.raises(ValueError):
            encrypt(b"data", os.urandom(16))    # 16 bytes, not 32


# ─── ECDSA P-256 ──────────────────────────────────────────────────────────────

class TestECDSA:
    @pytest.fixture(autouse=True)
    def keypair(self):
        from cryptography.hazmat.primitives.asymmetric import ec
        from cryptography.hazmat.backends import default_backend
        self.private_key = ec.generate_private_key(ec.SECP256R1(), default_backend())
        self.public_key  = self.private_key.public_key()

    def test_sign_verify_roundtrip(self):
        image_hash = os.urandom(32)
        sig = sign(image_hash, self.private_key)
        assert verify(image_hash, sig, self.public_key) is True

    def test_wrong_hash_fails(self):
        image_hash  = os.urandom(32)
        wrong_hash  = os.urandom(32)
        sig = sign(image_hash, self.private_key)
        assert verify(wrong_hash, sig, self.public_key) is False

    def test_tampered_signature_fails(self):
        image_hash = os.urandom(32)
        sig        = bytearray(sign(image_hash, self.private_key))
        sig[-1]   ^= 0xFF
        assert verify(image_hash, bytes(sig), self.public_key) is False

    def test_wrong_key_fails(self):
        from cryptography.hazmat.primitives.asymmetric import ec
        from cryptography.hazmat.backends import default_backend
        image_hash  = os.urandom(32)
        other_priv  = ec.generate_private_key(ec.SECP256R1(), default_backend())
        other_pub   = other_priv.public_key()
        sig         = sign(image_hash, self.private_key)
        assert verify(image_hash, sig, other_pub) is False

    def test_bad_hash_length_raises(self):
        with pytest.raises(ValueError):
            sign(b"short", self.private_key)


# ─── Key Manager ──────────────────────────────────────────────────────────────

class TestKeyManager:
    def test_generate_and_load_aes_key(self, tmp_path):
        key_path = tmp_path / "aes.bin"
        key = generate_aes_key(path=key_path)
        assert len(key) == 32
        loaded = load_aes_key(key_path)
        assert key == loaded

    def test_generate_and_load_ecdsa_keypair(self, tmp_path):
        priv_path = tmp_path / "priv.pem"
        pub_path  = tmp_path / "pub.pem"
        priv, pub = generate_ecdsa_keypair(
            private_key_path=priv_path,
            public_key_path=pub_path,
        )
        loaded_priv = load_private_key(priv_path)
        loaded_pub  = load_public_key(pub_path)
        # Verify a signature made with original round-trips correctly.
        h   = os.urandom(32)
        sig = sign(h, loaded_priv)
        assert verify(h, sig, loaded_pub) is True

    def test_encrypted_private_key(self, tmp_path):
        priv_path = tmp_path / "priv.pem"
        pub_path  = tmp_path / "pub.pem"
        password  = b"s3cr3tP@ss"
        priv, _   = generate_ecdsa_keypair(
            private_key_path=priv_path,
            public_key_path=pub_path,
            password=password,
        )
        # Loading without password should fail.
        with pytest.raises(Exception):
            load_private_key(priv_path, password=None)
        # Loading with correct password should succeed.
        loaded = load_private_key(priv_path, password=password)
        h   = os.urandom(32)
        sig = sign(h, loaded)
        assert verify(h, sig, _.public_key() if hasattr(_, "public_key") else priv.public_key()) is True
