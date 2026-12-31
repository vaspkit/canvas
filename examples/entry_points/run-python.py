"""Run a documented example through the CANVAS Python request API."""

import argparse
import json
import os
from pathlib import Path

from canvas.cli import run_task


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", help="Public name, such as md.rdf.")
    parser.add_argument("request", type=Path, help="Path to the example JSON.")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--result-file", type=Path)
    parser.add_argument("--result-data", choices=("summary", "full"), default="summary")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    source = args.request.resolve()
    fields = json.loads(source.read_text(encoding="utf-8"))
    parameters = {}
    for key, value in fields.items():
        if key.endswith("_version") or key in {"command", "operation", "analysis"}:
            continue
        if key == "system":
            value = {k: v for k, v in value.items() if k != "task_type"}
        if value != {}:
            parameters[key] = value
    os.chdir(source.parent)
    response = run_task(
        args.operation,
        base_dir=source.parent,
        validate_only=args.validate_only,
        result_file=args.result_file,
        result_data=args.result_data,
        resume=args.resume,
        **parameters,
    )
    print(json.dumps(response, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
