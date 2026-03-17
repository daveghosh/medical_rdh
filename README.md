# medical_rdh_tool

**Reversible Data Hiding (RDH) for Medical Images**

Embeds encrypted patient identifiers and a digital signature directly into
the pixel data of X-ray or MRI images (PNG / TIFF / DICOM).  Even if the
DICOM header is stripped during a file transfer, the identity and integrity
information travels inside the pixels themselves.

---

## Table of Contents

1. [Security Design](#security-design)
2. [Architecture](#architecture)
3. [Quickstart](#quickstart)
4. [Sample Data Sources](#sample-data-sources)
5. [CLI Reference](#cli-reference)
6. [How the Payload Works](#how-the-payload-works)
7. [Reversibility](#reversibility)
8. [Running Tests](#running-tests)
9. [Project Layout](#project-layout)

---

## Security Design

```
┌─────────────────────────────────────────────────────────────────────┐
│                         EMBED  PIPELINE                             │
│                                                                     │
│  DICOM/PNG/TIFF  ─►  uint8 pixels  ─►  SHA-256 hash (H)            │
│                                              │                      │
│  Mock metadata (JSON)                        ▼                      │
│  +  H  +  ECDSA-P256 signature(H)  ─►  AES-256-GCM  ─►  blob      │
│                     [AAD = H]                                       │
│                                              │                      │
│                                     LSB-embed blob                  │
│                                     + backup original LSBs          │
│                                              │                      │
│                                     Lossless PNG  ◄────────────────┘
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│                        VERIFY  PIPELINE                             │
│                                                                     │
│  Stego PNG  ─►  Extract blob  +  Restore original pixels           │
│                       │                    │                        │
│               AES-256-GCM decrypt    SHA-256 hash (H')              │
│               [AAD = H']                   │                        │
│                       │              must equal H                   │
│               Parse JSON bundle            │                        │
│               metadata + sig_hex      ECDSA-P256 verify(H', sig)    │
│                                                                     │
│  ✓ All three checks pass  →  metadata returned to doctor            │
│  ✗ Any check fails        →  TAMPERED or WRONG KEY                  │
└─────────────────────────────────────────────────────────────────────┘
```

Three independent security layers:

| Layer | Mechanism | What it catches |
|-------|-----------|----------------|
| **Confidentiality** | AES-256-GCM | Metadata unreadable without the AES key |
| **Pixel integrity** | AES-GCM authenticated — image SHA-256 bound as AAD | Single-pixel change makes decryption fail |
| **Identity / non-repudiation** | ECDSA P-256 signature over image hash | Confirms who embedded the data |

---

## Architecture

```
medical_rdh_tool/
├── config.py                    ← Global constants (key sizes, paths, magic bytes)
├── requirements.txt
│
├── src/
│   ├── dicom_handler.py         ← Load .dcm / .png / .tiff → uint8 NumPy array
│   ├── metadata_generator.py    ← Synthetic patient record generator
│   ├── embed_pipeline.py        ← Orchestrate full embed workflow
│   ├── verify_pipeline.py       ← Orchestrate full verify workflow
│   │
│   ├── crypto/
│   │   ├── key_manager.py       ← Generate / save / load ECDSA + AES keys
│   │   ├── aes_cipher.py        ← AES-256-GCM encrypt / decrypt
│   │   └── ecdsa_signer.py      ← ECDSA P-256 sign / verify
│   │
│   ├── steganography/
│   │   ├── lsb_embed.py         ← LSB substitution + original-LSB backup
│   │   └── lsb_extract.py       ← LSB extraction + pixel restoration
│   │
│   └── integrity/
│       └── sha256_hash.py       ← Hash pixel arrays (shape + dtype + data)
│
├── cli/
│   ├── embed_cli.py             ← `python cli/embed_cli.py embed <image>`
│   └── verify_cli.py            ← `python cli/verify_cli.py <stego>`
│
├── tests/
│   ├── test_crypto.py           ← AES, ECDSA, key manager unit tests
│   ├── test_steganography.py    ← LSB embed/extract + PSNR tests
│   └── test_pipeline.py        ← End-to-end integration tests
│
├── notebooks/
│   └── demo.ipynb               ← Full visual walkthrough
│
└── data/
    ├── sample_images/           ← Put your .dcm / .png files here
    ├── output/                  ← Stego PNGs written here
    └── keys/                    ← Generated key files (KEEP PRIVATE)
```

---

## Quickstart

### 1 — Install dependencies

```bash
pip install -r requirements.txt
```

### 2 — Generate keys (one-time)

```bash
python cli/embed_cli.py keygen
```

Writes three files to `data/keys/`:

| File | Contents |
|------|---------|
| `ecdsa_private.pem` | ECDSA P-256 private key — **keep secret** |
| `ecdsa_public.pem`  | ECDSA P-256 public key — share freely |
| `aes_key.bin`       | 32-byte AES-256 key — **keep secret** |

### 3 — Embed metadata

```bash
# With a DICOM file:
python cli/embed_cli.py embed data/sample_images/chest.dcm

# With a PNG:
python cli/embed_cli.py embed data/sample_images/chest.png

# Override specific fields:
python cli/embed_cli.py embed data/sample_images/chest.dcm \
    --meta patient_id=PT-00112233 \
    --meta institution="City Hospital"
```

Outputs a lossless stego PNG to `data/output/`.

### 4 — Verify and extract

```bash
python cli/verify_cli.py data/output/chest_stego.png

# Save the restored (original LSBs) image:
python cli/verify_cli.py data/output/chest_stego.png \
    --restore data/output/chest_restored.png

# Machine-readable JSON output:
python cli/verify_cli.py data/output/chest_stego.png --json-output
```

### 5 — Interactive demo

```bash
jupyter notebook notebooks/demo.ipynb
```

---

## Sample Data Sources

Because de-identified public datasets have patient fields scrubbed, the
tool automatically generates plausible mock patient records.  A real
deployment would swap `src/metadata_generator.py` for a connection to
the hospital's EHR/PACS.

| Source | How to get files | Notes |
|--------|-----------------|-------|
| **The Cancer Imaging Archive (TCIA)** | [cancerimagingarchive.net](https://www.cancerimagingarchive.net) → Collections → **ChestX-ray8** | De-identified CT, MR, CR.  Use the NBIA Data Retriever. |
| **DICOM Library** | [dicomlibrary.com](https://www.dicomlibrary.com) | Single-file downloads; great for quick tests. |
| **NIH Chest X-ray (Kaggle)** | [kaggle.com/datasets/nih-chest-xrays/data](https://www.kaggle.com/datasets/nih-chest-xrays/data) | 100 k+ PNG images. Download a handful of samples. |

Place downloaded files in `data/sample_images/` and pass the path to the CLI.

---

## CLI Reference

### `embed_cli.py`

```
python cli/embed_cli.py keygen [--password TEXT]
python cli/embed_cli.py embed IMAGE_PATH
    [--output PATH]
    [--aes-key PATH]       default: data/keys/aes_key.bin
    [--private-key PATH]   default: data/keys/ecdsa_private.pem
    [--key-password TEXT]
    [--bits {1,2}]         1 = max quality, 2 = double capacity
    [--meta KEY=VALUE]...  override metadata fields
    [--seed INT]
    [--quiet]
```

### `verify_cli.py`

```
python cli/verify_cli.py STEGO_PATH
    [--aes-key PATH]
    [--public-key PATH]
    [--bits {1,2}]
    [--restore PATH]       save restored original pixels here
    [--json-output]
    [--quiet]
```

Exit codes: `0` = verified, `1` = tampered/invalid, `2` = runtime error.

---

## How the Payload Works

```
Offset  Size     Field
──────  ────     ─────
0       4 B      MAGIC = b"RDHT"
4       1 B      VERSION = 1
5       4 B      DATA_LEN   (uint32 big-endian) — length of AES blob
9       4 B      BACKUP_LEN (uint32 big-endian) — length of LSB backup
13      DATA_LEN AES-256-GCM blob  (nonce[12] + tag[16] + ciphertext)
…       BACKUP_LEN  Original LSBs of the header+data pixels (packed)
```

The AES blob decrypts to a JSON object:

```json
{
  "metadata":  { "patient_id": "PT-…", "first_name": "…", … },
  "signature": "<hex-encoded DER ECDSA signature>",
  "hash":      "<hex SHA-256 of original pixels>"
}
```

---

## Reversibility

**What is restored:**  
Pixels 0 … (HEADER + DATA) × 8 − 1 are perfectly restored to their
original values using the packed LSB backup stored at the end of the payload.

**What is NOT restored:**  
The pixels used to store the LSB backup itself retain modified LSBs.  For a
typical 512 × 512 image with a 350-byte payload, this affects ≈ 0.5% of
pixels — all with a maximum value change of ±1 — which is visually
imperceptible and well above clinical diagnostic noise.

**True reversibility upgrade path:**  
Replace `src/steganography/lsb_embed.py` with a Difference Expansion (DE)
or Histogram Shifting (HS) implementation to achieve pixel-perfect
restoration of the entire image at the cost of reduced payload capacity.

---

## Running Tests

```bash
# All tests with coverage:
pytest tests/ -v --cov=src --cov-report=term-missing

# Individual suites:
pytest tests/test_crypto.py -v
pytest tests/test_steganography.py -v
pytest tests/test_pipeline.py -v
```

No DICOM files are required — the integration tests synthesise PNG images
at runtime.

---

## Dependencies

| Package | Purpose |
|---------|---------|
| `cryptography` | AES-256-GCM, ECDSA P-256, key serialisation |
| `numpy` | Pixel array manipulation |
| `Pillow` | PNG / TIFF read-write |
| `pydicom` | DICOM file parsing |
| `click` | CLI framework |
| `rich` | Terminal output formatting |
| `pydantic` | Metadata schema validation |
| `pytest` | Test runner |
| `matplotlib` | Notebook visualisations |
