"""Reproduce the four-label silicon campaign comparison."""

import argparse
from pathlib import Path
import subprocess
import sys


def main():
    """Run the archived benchmark from a fresh output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--summarize-existing", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    archive = root / "benchmark/active_learning"
    command = [
        sys.executable,
        "-B",
        str(archive / "si_campaign/replay.py"),
        str(archive),
        str(args.output.resolve()),
        "--workers",
        str(args.workers),
    ]
    if args.summarize_existing:
        command.append("--summarize-existing")
    subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
