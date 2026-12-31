"""Start CANVAS MCP directly without using the calculation CLI."""

import argparse

from canvas.core import mpi
from . import serve


@mpi.collective
def main(argv=None):
    """Parse the options for the standalone stdio endpoint."""
    parser = argparse.ArgumentParser(prog="python -m canvas.mcp")
    parser.add_argument("--root", required=True, help="Authorized workspace directory")
    parser.add_argument("--allow-execute", action="store_true")
    parser.add_argument("--allow-operation", action="append", dest="allowed")
    parser.add_argument("--vasp-executable")
    try:
        return serve(**vars(parser.parse_args(argv)))
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
