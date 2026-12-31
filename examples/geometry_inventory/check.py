"""Write catalog evidence to stdout without importing external geometry code."""

import json
import sys

from canvas.geometry.operations.inventory import operation_inventory

root = sys.argv[1] if len(sys.argv) > 1 else None
print(json.dumps(operation_inventory(probe=True, external_root=root), indent=2))
