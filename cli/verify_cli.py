"""
cli/verify_cli.py
──────────────────
Command-line interface for verifying a stego image and extracting patient
metadata.

Usage examples:

  # Basic verification (method auto-detected from stego header):
  python cli/verify_cli.py verify data/output/chest_stego.png

  # Save restored (original) image:
  python cli/verify_cli.py verify data/output/chest_stego.png \\
      --restore data/output/chest_restored.png

  # Use custom key paths:
  python cli/verify_cli.py verify data/output/chest_stego.png \\
      --aes-key /secure/aes_key.bin \\
      --public-key /secure/ecdsa_public.pem

Exit codes:
  0 — Verified successfully.
  1 — Tampered or invalid (signature/AES auth failed).
  2 — Runtime error (bad file path, wrong key, etc.).
"""

import json
import sys
from pathlib import Path

import click
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from src.crypto.key_manager   import load_aes_key, load_public_key
from src.verify_pipeline      import verify_image
from src.metadata_generator   import pretty_print
from src.dicom_handler        import save_image


@click.command()
@click.argument("stego_path", type=click.Path(exists=True, path_type=Path))
@click.option(
    "--aes-key", "aes_key_path",
    type=click.Path(exists=True, path_type=Path),
    default=config.AES_KEY_FILE,
    show_default=True,
    help="Path to the 32-byte AES key file.",
)
@click.option(
    "--public-key", "public_key_path",
    type=click.Path(exists=True, path_type=Path),
    default=config.PUBLIC_KEY_FILE,
    show_default=True,
    help="Path to the ECDSA P-256 public key PEM file.",
)
@click.option(
    "--restore", "restore_path",
    type=click.Path(path_type=Path),
    default=None,
    help="If provided, save the restored original pixel array here as PNG.",
)
@click.option(
    "--json-output", "json_output",
    is_flag=True,
    help="Print full verification result as JSON instead of the pretty table.",
)
@click.option("--quiet", "-q", is_flag=True, help="Suppress progress output.")
def verify(
    stego_path, aes_key_path, public_key_path,
    restore_path, json_output, quiet,
):
    """Verify a stego image and extract embedded patient metadata."""

    # Load keys.
    try:
        aes_key    = load_aes_key(aes_key_path)
        public_key = load_public_key(public_key_path)
    except FileNotFoundError as exc:
        click.secho(f"[error] Key file not found: {exc}", fg="red", err=True)
        sys.exit(2)

    # Run pipeline.
    try:
        result = verify_image(
            stego_path      = stego_path,
            aes_key         = aes_key,
            public_key      = public_key,
            verbose         = not quiet,
        )
    except Exception as exc:
        click.secho(f"[error] {exc}", fg="red", err=True)
        sys.exit(2)

    # Print result.
    if json_output:
        output = {
            "is_valid":           result.is_valid,
            "aes_auth_passed":    result.aes_auth_passed,
            "ecdsa_sig_valid":    result.ecdsa_sig_valid,
            "pixel_hash_matched": result.pixel_hash_matched,
            "image_hash_hex":     result.image_hash_hex,
            "method":             result.method_name,
            "metadata":           result.metadata,
            "error_message":      result.error_message,
        }
        click.echo(json.dumps(output, indent=2))
    else:
        color = "green" if result.is_valid else "red"
        click.secho(str(result), fg=color)
        if result.is_valid and result.metadata:
            click.secho(pretty_print(result.metadata), fg="cyan")

    # Optionally save restored image.
    if restore_path and result.restored_pixels is not None:
        save_image(result.restored_pixels, restore_path)
        click.secho(f"\n[verify] Restored image saved → {restore_path}", fg="green")

    sys.exit(0 if result.is_valid else 1)


if __name__ == "__main__":
    verify()
