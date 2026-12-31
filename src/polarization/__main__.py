"""Standalone polarization calculation and template commands."""

import argparse

from canvas.cli.module import add_json_cli_options, handle_module_cli


def main():
    """Use the shared manifest dispatcher for polarization calculations."""
    status = handle_module_cli("polarization")
    if status is not None:
        return status
    parser = argparse.ArgumentParser(prog="python -m canvas.polarization")
    add_json_cli_options(parser, "polarization")
    parser.parse_args()
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
