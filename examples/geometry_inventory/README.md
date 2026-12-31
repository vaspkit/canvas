# Geometry catalog checks

From the CANVAS project root run `python examples/geometry_inventory/check.py
> inventory.json`. Optionally supply a PyStrukit package directory after
`check.py` for a read-only file comparison. The Python-only diagnostic runs
[small Al and H fixtures](../../src/geometry/README.md#check-installed-operations).
Inspect each operation's source, status and warnings. Fix missing dependencies
before relying on a method. No potential or material calculation is involved.
