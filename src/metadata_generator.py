"""
src/metadata_generator.py
──────────────────────────
Generate mock (but plausible) patient metadata records.

TCIA, DICOM Library, and NIH Chest X-ray datasets all publish de-identified
images where patient fields are blank or zeroed out.  This module creates
synthetic patient records so the embed/verify pipeline can be demonstrated
end-to-end without real PHI.

The returned dict conforms loosely to the DICOM SR / HL7 FHIR Patient resource
structure, so upgrading to real data later only requires swapping this module.

Metadata schema (all strings unless noted):
    patient_id       — "PT-<8 hex digits>"
    first_name
    last_name
    date_of_birth    — "YYYY-MM-DD"
    sex              — "M" | "F" | "O"
    study_date       — "YYYY-MM-DD"
    study_uid        — DICOM-style UID  "2.25.<random 39-digit integer>"
    modality         — "CR" | "CT" | "MR" | "DX"
    body_part        — e.g. "CHEST"
    institution      — e.g. "General Hospital"
    ordering_physician
    diagnosis_notes
    embedded_by      — tool name + version
    embed_timestamp  — ISO-8601 UTC timestamp
"""

import json
import random
import sys
import uuid
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# ─── Internal Lookup Tables ───────────────────────────────────────────────────
_FIRST_NAMES = [
    "James", "Mary", "John", "Patricia", "Robert", "Jennifer",
    "Michael", "Linda", "William", "Barbara", "David", "Susan",
    "Richard", "Emily", "Thomas", "Sarah", "Charles", "Karen",
]
_LAST_NAMES = [
    "Smith", "Johnson", "Williams", "Brown", "Jones", "Garcia",
    "Miller", "Davis", "Martinez", "Hernandez", "Wilson", "Anderson",
    "Taylor", "Thomas", "Moore", "Jackson", "White", "Harris",
]
_INSTITUTIONS = [
    "General Hospital Medical Center",
    "City University Hospital",
    "St. Mary's Medical Center",
    "Riverside Radiology Institute",
    "Eastern Diagnostic Clinic",
    "Northside Cancer & Imaging Center",
]
_PHYSICIANS = [
    "Dr. A. Patel",
    "Dr. M. Chen",
    "Dr. S. Okonkwo",
    "Dr. R. Bernstein",
    "Dr. L. Torres",
    "Dr. K. Nakamura",
]
_MODALITIES = ["CR", "CT", "MR", "DX"]
_BODY_PARTS = ["CHEST", "ABDOMEN", "HEAD", "SPINE", "KNEE", "SHOULDER"]
_NOTES = [
    "Routine screening. No acute findings.",
    "Follow-up scan. Stable compared to prior study.",
    "Possible infiltrate in left lower lobe.  Clinical correlation recommended.",
    "No pneumothorax or pleural effusion identified.",
    "Mild cardiomegaly noted.  Refer to cardiology.",
    "Incidental finding: small pulmonary nodule.  6-month follow-up suggested.",
]

_TOOL_VERSION = "medical_rdh_tool v1.0"


def generate_mock_metadata(
    seed: int | None = None,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Create a synthetic patient metadata dictionary.

    Args:
        seed:      Optional random seed for reproducible records.
        overrides: Key-value pairs that overwrite generated values
                   (useful when some real DICOM tags survived de-identification).

    Returns:
        Dict ready to be JSON-serialised and embedded into an image.
    """
    rng = random.Random(seed)

    first  = rng.choice(_FIRST_NAMES)
    last   = rng.choice(_LAST_NAMES)
    sex    = rng.choice(["M", "F", "O"])
    dob    = date(
        rng.randint(1940, 2004),
        rng.randint(1, 12),
        rng.randint(1, 28),
    )
    study  = date(
        rng.randint(2018, 2025),
        rng.randint(1, 12),
        rng.randint(1, 28),
    )
    # DICOM-style root UID: 2.25.<UUID-as-integer>
    uid_int = uuid.uuid4().int
    sop_uid = f"2.25.{uid_int}"

    record: dict[str, Any] = {
        "patient_id":          f"PT-{rng.randint(0, 0xFFFFFFFF):08X}",
        "first_name":          first,
        "last_name":           last,
        "date_of_birth":       dob.isoformat(),
        "sex":                 sex,
        "study_date":          study.isoformat(),
        "study_uid":           sop_uid,
        "modality":            rng.choice(_MODALITIES),
        "body_part":           rng.choice(_BODY_PARTS),
        "institution":         rng.choice(_INSTITUTIONS),
        "ordering_physician":  rng.choice(_PHYSICIANS),
        "diagnosis_notes":     rng.choice(_NOTES),
        "embedded_by":         _TOOL_VERSION,
        "embed_timestamp":     datetime.now(timezone.utc).isoformat(),
    }

    if overrides:
        record.update(overrides)

    return record


def metadata_to_bytes(metadata: dict[str, Any]) -> bytes:
    """Serialise a metadata dict to compact UTF-8 JSON bytes."""
    return json.dumps(metadata, separators=(",", ":"), ensure_ascii=False).encode()


def bytes_to_metadata(data: bytes) -> dict[str, Any]:
    """Deserialise JSON bytes back to a metadata dict."""
    return json.loads(data.decode())


def pretty_print(metadata: dict[str, Any]) -> str:
    """
    Return a human-readable multi-line string of the patient record
    (suitable for printing to a terminal or log).
    """
    lines = ["─" * 50, "  PATIENT RECORD (extracted & verified)", "─" * 50]
    for key, val in metadata.items():
        label = key.replace("_", " ").title()
        lines.append(f"  {label:<25} {val}")
    lines.append("─" * 50)
    return "\n".join(lines)
