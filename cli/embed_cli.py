"""
cli/embed_cli.py
────────────────
Command-line interface for embedding patient metadata into a medical image.

Usage examples:

  # Generate keys first (one-time setup):
  python cli/embed_cli.py keygen

  # Embed metadata into a DICOM file:
  python cli/embed_cli.py embed data/sample_images/chest.dcm

  # Embed with a custom output path and a verbose capacity report:
  python cli/embed_cli.py embed data/sample_images/chest.png \\
      --output data/output/chest_stego.png \\
      --bits 2

  # Override specific metadata fields:
  python cli/embed_cli.py embed data/sample_images/chest.dcm \\
      --meta patient_id=PT-00112233 \\
      --meta institution="City Hospital"
"""

import json
import sys
from pathlib import Path

import click

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from src.crypto.key_manager  import (
    generate_all_keys,
    load_aes_key,
    load_private_key,
)
from src.embed_pipeline import embed_image


@click.group()
def cli():
    """medical_rdh_tool — Reversible Data Hiding for medical images."""


# ─── keygen ───────────────────────────────────────────────────────────────────
@cli.command()
@click.option(
    "--password", "-p",
    default=None,
    help="Optional passphrase to protect the ECDSA private key PEM file.",
)
def keygen(password: str | None):
    """Generate ECDSA key pair and AES-256 key, then save to data/keys/."""
    pw_bytes = password.encode() if password else None
    generate_all_keys(password=pw_bytes)
    click.secho("\n[keygen] Keys written to:", fg="green")
    click.echo(f"  Private key  → {config.PRIVATE_KEY_FILE}")
    click.echo(f"  Public  key  → {config.PUBLIC_KEY_FILE}")
    click.echo(f"  AES key      → {config.AES_KEY_FILE}")
    click.secho("\n  Keep the private key and AES key SECRET.", fg="yellow")


# ─── embed ────────────────────────────────────────────────────────────────────
@cli.command()
@click.argument("image_path", type=click.Path(exists=True, path_type=Path))
@click.option(
    "--output", "-o",
    type=click.Path(path_type=Path),
    default=None,
    help="Output path for the stego PNG.  Defaults to data/output/<name>_stego.png",
)
@click.option(
    "--aes-key", "aes_key_path",
    type=click.Path(exists=True, path_type=Path),
    default=config.AES_KEY_FILE,
    show_default=True,
    help="Path to the 32-byte AES key file.",
)
@click.option(
    "--private-key", "private_key_path",
    type=click.Path(exists=True, path_type=Path),
    default=config.PRIVATE_KEY_FILE,
    show_default=True,
    help="Path to the ECDSA private key PEM file.",
)
@click.option(
    "--key-password", "key_password",
    default=None,
    help="Passphrase for the ECDSA private key (if set during keygen).",
)
@click.option(
    "--bits", "bits_per_pixel",
    type=click.Choice(["1", "2"]),
    default="1",
    show_default=True,
    help="LSBs used per pixel (only for --method lsb; 1 = max quality, 2 = double capacity).",
)
@click.option(
    "--method", "-M",
    type=click.Choice(["lsb", "de", "hs"]),
    default="lsb",
    show_default=True,
    help="RDH algorithm: lsb (LSB substitution), de (Diff Expansion), hs (Histogram Shifting).",
)
@click.option(
    "--meta", "-m",
    multiple=True,
    metavar="KEY=VALUE",
    help="Override a metadata field, e.g. --meta patient_id=PT-ABCD1234",
)
@click.option("--seed", default=None, type=int, help="Random seed for mock metadata.")
@click.option("--quiet", "-q", is_flag=True, help="Suppress progress output.")
def embed(
    image_path, output, aes_key_path, private_key_path,
    key_password, bits_per_pixel, method, meta, seed, quiet,
):
    """Embed encrypted patient metadata into IMAGE_PATH."""

    # Resolve output path.
    if output is None:
        config.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        output = config.OUTPUT_DIR / (image_path.stem + "_stego.png")

    # Parse --meta KEY=VALUE pairs.
    overrides = {}
    for item in meta:
        if "=" not in item:
            raise click.UsageError(f"--meta must be KEY=VALUE, got: {item!r}")
        k, v = item.split("=", 1)
        overrides[k.strip()] = v.strip()

    # Load keys.
    try:
        aes_key     = load_aes_key(aes_key_path)
        pw_bytes    = key_password.encode() if key_password else None
        private_key = load_private_key(private_key_path, password=pw_bytes)
    except FileNotFoundError:
        raise click.ClickException(
            "Key files not found. Run  python cli/embed_cli.py keygen  first."
        )

    # Run pipeline.
    try:
        summary = embed_image(
            image_path          = image_path,
            output_path         = output,
            aes_key             = aes_key,
            private_key         = private_key,
            metadata_overrides  = overrides or None,
            metadata_seed       = seed,
            bits_per_pixel      = int(bits_per_pixel),
            method              = method,
            verbose             = not quiet,
        )
    except Exception as exc:
        raise click.ClickException(str(exc))

    click.secho("\n[embed] Summary:", fg="green")
    click.echo(json.dumps(summary, indent=2))


if __name__ == "__main__":
    cli()
