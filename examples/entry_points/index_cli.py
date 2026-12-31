"""Print a reproducible offline preview index from the installed CLI registry."""

import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare import PY_EXAMPLES, direct_args, identify, index, load, selector


def preview_index():
    for path in index().values():
        if PY_EXAMPLES not in path.parents or path.suffix != ".json":
            continue
        doc = load(path)
        if "jobs" in doc:
            continue
        name = path.relative_to(PY_EXAMPLES.parent).as_posix()
        yield name, {
            "operation": selector(doc),
            "family": identify(doc)[0],
            "flags": direct_args(doc),
        }


if __name__ == "__main__":
    print(json.dumps(dict(sorted(preview_index())), indent=2, ensure_ascii=False))
