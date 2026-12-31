"""Standalone commands and templates for ferroelectricity."""

import argparse

from canvas.cli.module import add_json_cli_options, handle_module_cli


def main():
    """Use the shared manifest dispatcher for ferroelectric calculations."""
    status = handle_module_cli("ferroelectricity")
    if status is not None:
        return status
    parser = argparse.ArgumentParser(prog="python -m canvas.ferroelectricity")
    add_json_cli_options(parser, "ferroelectricity")
    parser.parse_args()
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
