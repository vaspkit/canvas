"""Standalone entry point for hydrogen manifests."""

import argparse

from canvas.cli.module import add_json_cli_options, handle_module_cli


def main():
    status = handle_module_cli("hydrogen")
    if status is not None:
        return status
    parser = argparse.ArgumentParser(prog="python -m canvas.hydrogen")
    add_json_cli_options(parser, "hydrogen")
    parser.parse_args()
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
