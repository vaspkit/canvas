"""Write the analytic two-atom argon fixture used by all five CANVAS routes."""

import argparse
from pathlib import Path

POSCAR = """CANVAS Structure
1.0
     15.0000000000000000      0.0000000000000000      0.0000000000000000
      0.0000000000000000     15.0000000000000000      0.0000000000000000
      0.0000000000000000      0.0000000000000000     15.0000000000000000
  Ar
  2
Selective dynamics
Direct
    0.1000000000000000   0.1000000000000000   0.1000000000000000   T  T  T
    0.3500000000000000   0.1000000000000000   0.1000000000000000   T  T  T
"""


def main():
    """Write the fixture without overwriting an existing structure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Calculation directory")
    args = parser.parse_args()
    destination = args.directory.expanduser()
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / "initial.POSCAR"
    with path.open("x", encoding="utf-8") as stream:
        stream.write(POSCAR)
    print(path.resolve())


if __name__ == "__main__":
    main()
