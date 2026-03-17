"""
src/dicom_handler.py
────────────────────
Load medical images from DICOM (.dcm), PNG, or TIFF files and return a
normalised uint8 NumPy array suitable for LSB embedding.

DICOM notes
───────────
• Pixel data can be 8, 12, or 16 bits per sample.  We normalise to uint8
  because 8-bit is the universal baseline for LSB steganography and we want
  reproducible PSNR comparisons.
• De-identified TCIA/NIH files have most metadata stripped.  This module
  extracts whatever DICOM tags survive (or substitutes sensible defaults)
  and returns them as a dict so the caller can merge in mock patient fields.
• We convert photometric interpretation to MONOCHROME2 (higher value = brighter)
  before returning so downstream code can assume a single convention.

Output image saving
───────────────────
Always save stego images as lossless PNG.  JPEG and lossy TIFF will destroy
the embedded LSB payload.
"""

import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config

# pydicom is optional at import time so tests without DICOM files still run.
try:
    import pydicom
    from pydicom.pixel_data_handlers.util import apply_modality_lut
    _PYDICOM_AVAILABLE = True
except ImportError:
    _PYDICOM_AVAILABLE = False


# ─── Public API ───────────────────────────────────────────────────────────────

def load_image(path: Path | str) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Load a medical image file and return normalised pixels + extracted metadata.

    Supports: .dcm  .png  .tiff  .tif

    Returns:
        pixels:   uint8 NumPy array, shape (H, W) for grayscale or (H, W, 3)
                  for RGB.
        dicom_meta: Dict of DICOM tag values (or empty dict for non-DICOM files).

    Raises:
        ValueError: Unsupported file extension.
        FileNotFoundError: File does not exist.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")

    suffix = path.suffix.lower()
    if suffix not in config.SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported extension '{suffix}'. "
            f"Supported: {config.SUPPORTED_EXTENSIONS}"
        )

    if suffix == ".dcm":
        return _load_dicom(path)
    else:
        return _load_pillow(path)


def save_image(pixels: np.ndarray, path: Path | str) -> None:
    """
    Save a uint8 pixel array as a lossless PNG.

    Args:
        pixels: uint8 NumPy array (H×W) or (H×W×C).
        path:   Destination path.  Extension is forced to .png.
    """
    path = Path(path).with_suffix(config.LOSSLESS_OUTPUT_EXTENSION)
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(pixels)
    img.save(str(path), format="PNG", compress_level=1)


def capacity_bits(pixels: np.ndarray, bits_per_pixel: int = config.BITS_PER_PIXEL) -> int:
    """Return total embeddable bits for the given pixel array."""
    return pixels.size * bits_per_pixel


# ─── Internal Loaders ─────────────────────────────────────────────────────────

def _load_dicom(path: Path) -> tuple[np.ndarray, dict[str, Any]]:
    if not _PYDICOM_AVAILABLE:
        raise ImportError("pydicom is required to load .dcm files. Run: pip install pydicom")

    ds = pydicom.dcmread(str(path), force=True)

    # ── Pull pixel array ──────────────────────────────────────────────────
    raw = ds.pixel_array.astype(np.float32)

    # Apply Rescale Slope / Intercept if present.
    if hasattr(ds, "RescaleSlope"):
        raw = raw * float(ds.RescaleSlope) + float(getattr(ds, "RescaleIntercept", 0))

    # Handle inverted photometric interpretation (MONOCHROME1 = 0 is bright).
    photo = getattr(ds, "PhotometricInterpretation", "MONOCHROME2").strip()
    if photo == "MONOCHROME1":
        raw = raw.max() - raw

    # Normalise to uint8.
    mn, mx = raw.min(), raw.max()
    if mx > mn:
        raw = (raw - mn) / (mx - mn) * 255.0
    pixels = raw.astype(np.uint8)

    # ── Extract surviving DICOM metadata ─────────────────────────────────
    meta: dict[str, Any] = {}
    _safe_tag(ds, "PatientID",          meta, "PatientID")
    _safe_tag(ds, "PatientName",        meta, "PatientName")
    _safe_tag(ds, "PatientBirthDate",   meta, "PatientBirthDate")
    _safe_tag(ds, "StudyDate",          meta, "StudyDate")
    _safe_tag(ds, "Modality",           meta, "Modality")
    _safe_tag(ds, "InstitutionName",    meta, "InstitutionName")
    _safe_tag(ds, "SOPInstanceUID",     meta, "SOPInstanceUID")
    _safe_tag(ds, "StudyDescription",   meta, "StudyDescription")
    _safe_tag(ds, "BodyPartExamined",   meta, "BodyPartExamined")

    return pixels, meta


def _load_pillow(path: Path) -> tuple[np.ndarray, dict]:
    img = Image.open(str(path)).convert("L") if _is_grayscale_candidate(path) \
          else Image.open(str(path)).convert("RGB")
    return np.array(img, dtype=np.uint8), {}


def _is_grayscale_candidate(path: Path) -> bool:
    """Heuristic: treat files without 'color' in name as grayscale."""
    return "color" not in path.stem.lower()


def _safe_tag(ds, attr: str, out: dict, key: str) -> None:
    val = getattr(ds, attr, None)
    if val is not None:
        out[key] = str(val)
