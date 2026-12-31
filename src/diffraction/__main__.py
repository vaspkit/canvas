"""Standalone entry point for diffraction manifests."""

import argparse

from canvas.cli.module import add_json_cli_options, handle_module_cli


def main():
    status = handle_module_cli("diffraction")
    if status is not None:
        return status
    parser = argparse.ArgumentParser(prog="python -m canvas.diffraction")
    add_json_cli_options(parser, "diffraction")
    parser.parse_args()
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
