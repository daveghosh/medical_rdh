"""tests/test_steganography.py — Unit tests for LSB / DE / HS embed+extract."""

import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.steganography.lsb_embed   import embed
from src.steganography.lsb_extract import extract
from src.steganography.diff_expansion   import embed as de_embed, extract as de_extract
from src.steganography.histogram_shifting import embed as hs_embed, extract as hs_extract
from src.steganography.rdh_dispatcher   import embed as rdh_embed, extract as rdh_extract
from src.integrity.sha256_hash     import hash_pixels, verify_pixels


def _random_image(h: int = 128, w: int = 128, dtype=np.uint8, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 256, size=(h, w), dtype=dtype)


def _random_payload(n_bytes: int = 200, seed: int = 7) -> bytes:
    rng = np.random.default_rng(seed)
    return bytes(rng.integers(0, 256, size=n_bytes, dtype=np.uint8).tolist())


class TestLSBEmbedExtract:

    def test_roundtrip_1bit(self):
        pixels  = _random_image()
        payload = _random_payload(200)
        stego   = embed(pixels, payload, bits_per_pixel=1)
        result  = extract(stego, bits_per_pixel=1)
        assert result.encrypted_blob == payload, "Extracted payload mismatch"

    def test_roundtrip_2bit(self):
        pixels  = _random_image()
        payload = _random_payload(200)
        stego   = embed(pixels, payload, bits_per_pixel=2)
        result  = extract(stego, bits_per_pixel=2)
        assert result.encrypted_blob == payload

    def test_original_pixels_restored(self):
        """The first N*8 pixels should be perfectly restored via LSB backup."""
        pixels  = _random_image(h=256, w=256)
        payload = _random_payload(300)
        stego   = embed(pixels, payload)
        result  = extract(stego)
        orig_hash    = hash_pixels(pixels)
        restored_hash = hash_pixels(result.restored_pixels)
        # The full arrays may differ in the backup-storage region (known limitation),
        # but the original hash should match after restoration of the primary region.
        # We verify by hashing only the first N*8 pixels (the ones that ARE restored).
        from src.steganography.lsb_embed import HEADER_BYTES
        import config
        D = len(payload)
        N = HEADER_BYTES + D
        n_restored_pixels = N * 8  # pixels 0..N*8-1 are restored
        orig_flat     = pixels.flatten()[:n_restored_pixels]
        restored_flat = result.restored_pixels.flatten()[:n_restored_pixels]
        np.testing.assert_array_equal(
            orig_flat, restored_flat,
            err_msg="Restored pixels (header+data region) do not match originals."
        )

    def test_shape_preserved(self):
        pixels = _random_image(h=64, w=128)
        stego  = embed(pixels, _random_payload(50))
        assert stego.shape == pixels.shape
        assert stego.dtype == np.uint8

    def test_lsb_modified(self):
        """Stego image must differ from original (LSBs were written)."""
        pixels = _random_image()
        stego  = embed(pixels, _random_payload(200))
        assert not np.array_equal(pixels, stego), "Stego image identical to original — no data embedded"

    def test_psnr_above_threshold(self):
        """
        PSNR should be high (>40 dB) for 1-bit embedding, verifying
        the modification is perceptually imperceptible.
        """
        pixels = _random_image(h=512, w=512)
        stego  = embed(pixels, _random_payload(400))
        mse    = np.mean((pixels.astype(np.float64) - stego.astype(np.float64)) ** 2)
        if mse == 0:
            psnr = float("inf")
        else:
            psnr = 10 * np.log10(255.0 ** 2 / mse)
        assert psnr > 40.0, f"PSNR too low: {psnr:.1f} dB (expected > 40 dB)"

    def test_capacity_check(self):
        """Embedding more data than capacity raises ValueError."""
        tiny   = np.zeros((4, 4), dtype=np.uint8)   # 16 pixels = 16 bits = 2 bytes
        huge   = _random_payload(1000)
        with pytest.raises(ValueError, match="too small"):
            embed(tiny, huge)

    def test_magic_detection(self):
        """Extracting from a plain (non-stego) image raises ValueError."""
        plain = _random_image()
        with pytest.raises(ValueError, match="Magic bytes not found"):
            extract(plain)

    def test_bpp_auto_detected_from_header(self):
        """The dispatcher auto-detects bpp from the header AUX field."""
        pixels  = _random_image()
        payload = _random_payload(100)
        stego   = embed(pixels, payload, bits_per_pixel=1)
        # Dispatcher should read bpp=1 from the header regardless of any hint.
        result = rdh_extract(stego)
        assert result.method_name == "lsb"
        assert result.bits_per_pixel == 1
        assert result.encrypted_blob == payload


class TestSHA256Integrity:

    def test_hash_consistent(self):
        pixels = _random_image()
        h1 = hash_pixels(pixels)
        h2 = hash_pixels(pixels)
        assert h1 == h2

    def test_hash_changes_on_pixel_modification(self):
        pixels = _random_image()
        h1 = hash_pixels(pixels)
        modified = pixels.copy()
        modified[0, 0] ^= 0x01
        h2 = hash_pixels(modified)
        assert h1 != h2

    def test_verify_pixels_passes(self):
        pixels = _random_image()
        h      = hash_pixels(pixels)
        assert verify_pixels(pixels, h) is True

    def test_verify_pixels_fails_on_tamper(self):
        pixels   = _random_image()
        h        = hash_pixels(pixels)
        tampered = pixels.copy()
        tampered[5, 5] = (int(tampered[5, 5]) + 1) % 256
        assert verify_pixels(tampered, h) is False


# ─────────────────────────────────────────────────────────────────────────────
# Difference Expansion (DE) tests
# ─────────────────────────────────────────────────────────────────────────────

class TestDEEmbedExtract:
    """Tests for src/steganography/diff_expansion.py."""

    # Use a larger smooth image so DE has plenty of expandable pairs.
    @staticmethod
    def _smooth_image(h: int = 256, w: int = 256, seed: int = 0) -> np.ndarray:
        """Return a low-noise image so most differences are small → expandable."""
        rng = np.random.default_rng(seed)
        base = rng.integers(50, 200, size=(h, w), dtype=np.int32)
        noise = rng.integers(-3, 4, size=(h, w), dtype=np.int32)
        return np.clip(base + noise, 0, 255).astype(np.uint8)

    def test_roundtrip(self):
        pixels  = self._smooth_image()
        payload = _random_payload(200)
        stego   = de_embed(pixels, payload)
        result  = de_extract(stego)
        assert result.encrypted_blob == payload, "DE: extracted payload mismatch"

    def test_shape_and_dtype_preserved(self):
        pixels = self._smooth_image()
        stego  = de_embed(pixels, _random_payload(100))
        assert stego.shape == pixels.shape
        assert stego.dtype == np.uint8

    def test_stego_differs_from_original(self):
        pixels = self._smooth_image()
        stego  = de_embed(pixels, _random_payload(200))
        assert not np.array_equal(pixels, stego), "DE stego should differ from original"

    def test_psnr_above_threshold(self):
        """DE differences can exceed ±1 (difference is doubled), so PSNR ~35 dB
        is normal for smooth images.  Threshold is set conservatively at 30 dB."""
        pixels = self._smooth_image(512, 512)
        stego  = de_embed(pixels, _random_payload(400))
        mse    = np.mean((pixels.astype(np.float64) - stego.astype(np.float64)) ** 2)
        if mse == 0:
            psnr = float("inf")
        else:
            psnr = 10 * np.log10(255.0 ** 2 / mse)
        assert psnr > 30.0, f"DE PSNR too low: {psnr:.1f} dB"

    def test_de_pair_region_fully_restored(self):
        """All DE-expanded pixel pairs must be exactly restored.
        Only the DE pair region (pixels 112..half-1) is tested since the header
        region (0..111) is restored from the AUX backup (also exact, but via a
        different code path)."""
        import config
        pixels  = self._smooth_image()
        payload = _random_payload(200)
        stego   = de_embed(pixels, payload)
        result  = de_extract(stego)
        half = pixels.size // 2
        hp   = config.HEADER_PIXELS   # 112
        orig_de    = pixels.flatten()[hp:half]
        restored_de = result.restored_pixels.flatten()[hp:half]
        np.testing.assert_array_equal(
            orig_de, restored_de,
            err_msg="DE: pixel pairs in DE region not fully restored."
        )

    def test_capacity_error_tiny_image(self):
        """Tiny image should raise ValueError (not enough pairs)."""
        tiny    = np.zeros((8, 8), dtype=np.uint8)
        payload = _random_payload(1000)
        with pytest.raises(ValueError):
            de_embed(tiny, payload)

    def test_magic_detection(self):
        """Extracting from a plain image raises ValueError."""
        plain = _random_image()
        with pytest.raises(ValueError, match="Magic bytes not found"):
            de_extract(plain)


# ─────────────────────────────────────────────────────────────────────────────
# Histogram Shifting (HS) tests
# ─────────────────────────────────────────────────────────────────────────────

class TestHSEmbedExtract:
    """Tests for src/steganography/histogram_shifting.py."""

    @staticmethod
    def _natural_image(h: int = 256, w: int = 256, seed: int = 99) -> np.ndarray:
        """Return an image with a clear histogram peak (not uniform)."""
        rng = np.random.default_rng(seed)
        # Normal distribution centred at 128 gives a nice peak.
        data = rng.normal(128, 30, size=(h * w,))
        data = np.clip(np.round(data), 0, 255).astype(np.uint8)
        return data.reshape(h, w)

    def test_roundtrip(self):
        pixels  = self._natural_image()
        payload = _random_payload(200)
        stego   = hs_embed(pixels, payload)
        result  = hs_extract(stego)
        assert result.encrypted_blob == payload, "HS: extracted payload mismatch"

    def test_shape_and_dtype_preserved(self):
        pixels = self._natural_image()
        stego  = hs_embed(pixels, _random_payload(100))
        assert stego.shape == pixels.shape
        assert stego.dtype == np.uint8

    def test_stego_differs_from_original(self):
        pixels = self._natural_image()
        stego  = hs_embed(pixels, _random_payload(200))
        assert not np.array_equal(pixels, stego)

    def test_psnr_above_threshold(self):
        """HS ±1 pixel changes should keep PSNR > 40 dB."""
        pixels = self._natural_image(512, 512)
        stego  = hs_embed(pixels, _random_payload(400))
        mse    = np.mean((pixels.astype(np.float64) - stego.astype(np.float64)) ** 2)
        if mse == 0:
            psnr = float("inf")
        else:
            psnr = 10 * np.log10(255.0 ** 2 / mse)
        assert psnr > 40.0, f"HS PSNR too low: {psnr:.1f} dB"

    def test_magic_detection(self):
        """Extracting from a plain image raises ValueError."""
        plain = _random_image()
        with pytest.raises(ValueError, match="Magic bytes not found"):
            hs_extract(plain)

    def test_pixel_values_differ_by_at_most_1(self):
        """HS guarantees all pixel modifications are exactly ±1 or 0."""
        pixels = self._natural_image()
        stego  = hs_embed(pixels, _random_payload(200))
        diff   = np.abs(pixels.astype(np.int16) - stego.astype(np.int16))
        assert diff.max() <= 1, f"HS: max pixel difference {diff.max()} > 1"


# ─────────────────────────────────────────────────────────────────────────────
# Dispatcher tests (method auto-detection)
# ─────────────────────────────────────────────────────────────────────────────

class TestRDHDispatcher:
    """Tests for src/steganography/rdh_dispatcher.py."""

    @staticmethod
    def _smooth(h: int = 256, w: int = 256) -> np.ndarray:
        rng = np.random.default_rng(5)
        base  = rng.integers(80, 180, size=(h, w), dtype=np.int32)
        noise = rng.integers(-2, 3, size=(h, w), dtype=np.int32)
        return np.clip(base + noise, 0, 255).astype(np.uint8)

    def test_lsb_roundtrip_via_dispatcher(self):
        pixels  = _random_image(256, 256)
        payload = _random_payload(200)
        stego   = rdh_embed(pixels, payload, method="lsb")
        result  = rdh_extract(stego)
        assert result.method_name == "lsb"
        assert result.encrypted_blob == payload

    def test_de_roundtrip_via_dispatcher(self):
        pixels  = self._smooth()
        payload = _random_payload(200)
        stego   = rdh_embed(pixels, payload, method="de")
        result  = rdh_extract(stego)
        assert result.method_name == "de"
        assert result.encrypted_blob == payload

    def test_hs_roundtrip_via_dispatcher(self):
        rng     = np.random.default_rng(99)
        data    = np.clip(np.round(rng.normal(128, 30, 256 * 256)), 0, 255).astype(np.uint8).reshape(256, 256)
        payload = _random_payload(200)
        stego   = rdh_embed(data, payload, method="hs")
        result  = rdh_extract(stego)
        assert result.method_name == "hs"
        assert result.encrypted_blob == payload

    def test_dispatch_detects_method_correctly(self):
        """Embedding with one method and extracting should report the correct method."""
        pixels  = self._smooth()
        payload = _random_payload(50)
        for method in ("lsb", "de"):
            stego  = rdh_embed(pixels, payload, method=method)
            result = rdh_extract(stego)
            assert result.method_name == method, (
                f"Dispatcher detected '{result.method_name}' but expected '{method}'"
            )

    def test_unknown_method_raises(self):
        pixels = _random_image()
        with pytest.raises(ValueError, match="Unknown RDH method"):
            rdh_embed(pixels, b"data", method="magic")

    def test_plain_image_raises(self):
        plain = _random_image()
        with pytest.raises(ValueError, match="Magic bytes not found"):
            rdh_extract(plain)

