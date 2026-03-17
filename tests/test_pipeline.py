"""
tests/test_pipeline.py
───────────────────────
End-to-end integration tests exploring the full embed → verify pipeline.

These tests create synthetic PNG images (no real DICOM files needed) so
the entire suite runs in CI without any external data dependencies.
"""

import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cryptography.hazmat.backends import default_backend
from cryptography.hazmat.primitives.asymmetric import ec

from src.crypto.key_manager import generate_aes_key, generate_ecdsa_keypair
from src.embed_pipeline     import embed_image
from src.verify_pipeline    import verify_image


# ─── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def key_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("keys")


@pytest.fixture(scope="module")
def aes_key(key_dir):
    return generate_aes_key(path=key_dir / "aes.bin")


@pytest.fixture(scope="module")
def keypair(key_dir):
    return generate_ecdsa_keypair(
        private_key_path=key_dir / "priv.pem",
        public_key_path=key_dir  / "pub.pem",
    )


@pytest.fixture(scope="module")
def sample_png(tmp_path_factory):
    """Create a 256×256 synthetic chest-like grayscale PNG."""
    p = tmp_path_factory.mktemp("images")
    img_path = p / "synthetic_chest.png"
    rng = np.random.default_rng(0)
    pixels = rng.integers(40, 200, size=(256, 256), dtype=np.uint8)
    Image.fromarray(pixels).save(str(img_path))
    return img_path


# ─── Tests ────────────────────────────────────────────────────────────────────

class TestEmbedVerifyPipeline:

    def test_full_roundtrip(self, sample_png, aes_key, keypair, tmp_path):
        """Embed then verify with matching keys → is_valid and metadata returned."""
        private_key, public_key = keypair
        out = tmp_path / "stego.png"

        summary = embed_image(
            image_path=sample_png,
            output_path=out,
            aes_key=aes_key,
            private_key=private_key,
            metadata_seed=42,
            verbose=False,
        )
        assert out.with_suffix(".png").exists()
        assert summary["payload_bytes"] > 0

        result = verify_image(
            stego_path=out.with_suffix(".png"),
            aes_key=aes_key,
            public_key=public_key,
            verbose=False,
        )
        assert result.is_valid is True
        assert result.aes_auth_passed is True
        assert result.ecdsa_sig_valid is True
        assert result.pixel_hash_matched is True
        assert "patient_id" in result.metadata

    def test_wrong_aes_key_fails(self, sample_png, aes_key, keypair, tmp_path):
        """Wrong AES key → AES-GCM auth tag fails → is_valid False."""
        private_key, public_key = keypair
        out = tmp_path / "stego_badkey.png"
        embed_image(
            image_path=sample_png, output_path=out,
            aes_key=aes_key, private_key=private_key,
            metadata_seed=1, verbose=False,
        )
        wrong_key = os.urandom(32)
        result = verify_image(
            stego_path=out.with_suffix(".png"),
            aes_key=wrong_key,
            public_key=public_key,
            verbose=False,
        )
        assert result.is_valid is False
        assert result.aes_auth_passed is False

    def test_pixel_tampering_detected(self, sample_png, aes_key, keypair, tmp_path):
        """
        Modifying even a single pixel after embedding must fail verification.
        The AES-GCM AAD is bound to the image hash, so a pixel change makes
        the restored-image hash differ from the AAD used during encryption.
        """
        private_key, public_key = keypair
        out = tmp_path / "stego_tamper.png"
        embed_image(
            image_path=sample_png, output_path=out,
            aes_key=aes_key, private_key=private_key,
            metadata_seed=2, verbose=False,
        )
        stego_file = out.with_suffix(".png")

        # Open, flip one pixel, save back.
        img    = Image.open(str(stego_file))
        pixels = np.array(img)
        pixels[100, 100] = (int(pixels[100, 100]) + 1) % 256
        Image.fromarray(pixels).save(str(stego_file))

        result = verify_image(
            stego_path=stego_file,
            aes_key=aes_key,
            public_key=public_key,
            verbose=False,
        )
        assert result.is_valid is False

    def test_wrong_public_key_fails(self, sample_png, aes_key, keypair, tmp_path):
        """A different public key should fail ECDSA even if AES passes."""
        private_key, _ = keypair
        out = tmp_path / "stego_wrongpub.png"
        embed_image(
            image_path=sample_png, output_path=out,
            aes_key=aes_key, private_key=private_key,
            metadata_seed=3, verbose=False,
        )

        # Generate a completely different key pair.
        other_priv = ec.generate_private_key(ec.SECP256R1(), default_backend())
        other_pub  = other_priv.public_key()

        result = verify_image(
            stego_path=out.with_suffix(".png"),
            aes_key=aes_key,
            public_key=other_pub,
            verbose=False,
        )
        assert result.is_valid is False
        assert result.ecdsa_sig_valid is False

    def test_metadata_fields_present(self, sample_png, aes_key, keypair, tmp_path):
        """Verify expected metadata fields are present after successful extraction."""
        private_key, public_key = keypair
        out = tmp_path / "stego_meta.png"
        embed_image(
            image_path=sample_png, output_path=out,
            aes_key=aes_key, private_key=private_key,
            metadata_seed=99,
            metadata_overrides={"patient_id": "PT-TESTXYZ"},
            verbose=False,
        )
        result = verify_image(
            stego_path=out.with_suffix(".png"),
            aes_key=aes_key,
            public_key=public_key,
            verbose=False,
        )
        assert result.is_valid is True
        assert result.metadata.get("patient_id") == "PT-TESTXYZ"
        required_fields = {
            "patient_id", "first_name", "last_name",
            "date_of_birth", "study_date", "modality",
            "institution", "ordering_physician", "diagnosis_notes",
        }
        missing = required_fields - set(result.metadata.keys())
        assert not missing, f"Missing metadata fields: {missing}"

    def test_no_magic_bytes_raises(self, sample_png, aes_key, keypair):
        """Verifying a plain (non-stego) image should return is_valid=False."""
        _, public_key = keypair
        result = verify_image(
            stego_path=sample_png,
            aes_key=aes_key,
            public_key=public_key,
            verbose=False,
        )
        assert result.is_valid is False
        assert "Magic" in result.error_message or "Extraction" in result.error_message
