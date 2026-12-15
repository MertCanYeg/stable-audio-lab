#!/usr/bin/env python3
"""Pre-download Stable Audio 3 model weights into the local Hugging Face cache."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

# Show Hugging Face download progress bars in this interactive CLI tool.
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "0"

load_dotenv(Path(__file__).resolve().parent / ".env")

from core import MODELS, check_model_cache, download_model, get_device_info  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command line arguments for model weight pre-downloading."""
    parser = argparse.ArgumentParser(
        description="Download Stable Audio 3 model weights to the local cache",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Show local cache status for all models and exit",
    )
    parser.add_argument(
        "--models",
        "--model",
        "-m",
        dest="models",
        nargs="+",
        choices=list(MODELS.keys()),
        default=list(MODELS.keys()),
        help="Model(s) to download",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-download even if already cached",
    )
    return parser.parse_args(argv)


def print_status() -> None:
    """Print model cache status table."""
    print(f"\n{'Model':<15} | {'Status':<20} | {'Description'}")
    print("-" * 70)
    for name, spec in MODELS.items():
        status = check_model_cache(name)
        print(f"{name:<15} | {status.status_text:<20} | {spec.description}")
    print("-" * 70)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    if args.status:
        print_status()
        return 0

    print(f"Stable Audio Lab | {get_device_info()}")
    print(
        "Model weights can be several gigabytes each; ensure enough free disk space.\n"
    )

    all_ok = True
    for model_name in args.models:
        status = check_model_cache(model_name)
        if status.downloaded and not args.force:
            print(f"[{model_name}] Already cached: {status.status_text}")
            continue
        print(f"[{model_name}] Downloading required files...")
        ok = download_model(model_name, force=args.force)
        if ok:
            updated = check_model_cache(model_name)
            print(f"[{model_name}] Ready: {updated.status_text}")
        else:
            print(f"[{model_name}] Download failed.")
            all_ok = False

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
