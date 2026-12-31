"""Standalone entry point for cluster_expansion manifests."""

import argparse

from canvas.cli.module import add_json_cli_options, handle_module_cli


def main():
    status = handle_module_cli("cluster_expansion")
    if status is not None:
        return status
    parser = argparse.ArgumentParser(prog="python -m canvas.cluster_expansion")
    add_json_cli_options(parser, "cluster_expansion")
    parser.parse_args()
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
