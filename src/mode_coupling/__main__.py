"""Standalone entry point for mode_coupling manifests."""

import argparse

from canvas.cli.module import add_json_cli_options, handle_module_cli


def main():
    status = handle_module_cli("mode_coupling")
    if status is not None:
        return status
    parser = argparse.ArgumentParser(prog="python -m canvas.mode_coupling")
    add_json_cli_options(parser, "mode_coupling")
    parser.parse_args()
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
