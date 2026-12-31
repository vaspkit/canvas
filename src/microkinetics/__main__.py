"""Standalone entry point for microkinetics manifests."""

import argparse

from canvas.cli.module import add_json_cli_options, handle_module_cli


def main():
    status = handle_module_cli("microkinetics")
    if status is not None:
        return status
    parser = argparse.ArgumentParser(prog="python -m canvas.microkinetics")
    add_json_cli_options(parser, "microkinetics")
    parser.parse_args()
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
