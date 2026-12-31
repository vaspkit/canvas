"""Show or execute the direct CANVAS flags for a documented example."""

import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys


def flags_for(request):
    """Prefer the live deck. Keep the offline index for command previews."""
    root = Path(__file__).resolve().parents[2]
    source = request.resolve()
    if source.suffix != ".json" or not source.is_relative_to(root / "examples"):
        raise ValueError("Choose a JSON request under examples/")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    try:
        from prepare import direct_args, load
    except ModuleNotFoundError as exc:
        if exc.name != "canvas":
            raise
        table = json.loads(Path(__file__).with_name("commands.json").read_text())
        return table[source.relative_to(root).as_posix()]["flags"]
    doc = load(source)
    if "jobs" in doc:
        raise ValueError("Use prepare.py to select an individual job")
    return direct_args(doc)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path, help="Path to the example JSON.")
    parser.add_argument("--execute", action="store_true", help="Run the shown command.")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--result-file", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--work-dir", type=Path, help="Use a prepared copy of the example.")
    args = parser.parse_args()
    try:
        flags = flags_for(args.request)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(f"Cannot prepare this request: {exc}")
    command = ["canvas", *flags]
    if args.validate_only:
        command.append("--validate-only")
    if args.result_file is not None:
        command.extend(["--result-file", str(args.result_file)])
    if args.resume:
        command.append("--resume")
    directory = (args.work_dir or args.request.resolve().parent).resolve()
    if not directory.is_dir():
        parser.error(f"Working directory does not exist: {directory}")
    print(f"cd {shlex.quote(str(directory))}", flush=True)
    print(shlex.join(command), flush=True)
    if args.execute:
        return subprocess.run(command, cwd=directory, check=False).returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
