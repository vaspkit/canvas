"""Standalone commands and templates for piezoelectricity."""

import argparse

from canvas.cli.module import add_json_cli_options, handle_module_cli


def main():
    """Use the shared manifest dispatcher for piezoelectric calculations."""
    status = handle_module_cli("piezoelectricity")
    if status is not None:
        return status
    parser = argparse.ArgumentParser(prog="python -m canvas.piezoelectricity")
    add_json_cli_options(parser, "piezoelectricity")
    parser.parse_args()
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
