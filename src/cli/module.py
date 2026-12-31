"""Shared manifest, help and template options for domain CLIs."""

import argparse
import json
from pathlib import Path
import sys

from canvas.core import mpi
from canvas.io.json_config import canonical_task, read_json_config


def add_json_cli_options(parser, task):
    """Advertise shared manifest/template modes on legacy task parsers."""
    existing = parser._option_string_actions
    if '--run' not in existing:
        parser.add_argument('--run', metavar='FILE', help='Run a task manifest.')
    if '--template' not in existing:
        parser.add_argument('--template', metavar='OPERATION',
                            help='Generate a canonical operation template.')
    if '--validate-only' not in existing:
        parser.add_argument('--validate-only', action='store_true',
                            help='Validate a JSON manifest without calculating.')
    if '--result-file' not in existing:
        parser.add_argument('--result-file', metavar='FILE',
                            help='Export a calculation receipt when running a manifest.')
    if '--plot-only' not in existing:
        parser.add_argument('--plot-only', action='store_true',
                            help='Render a saved plot archive with --plot-data.')
        parser.add_argument('--plot-data', metavar='JSON', help='Saved plot archive.')
        parser.add_argument('--plot-receipt', metavar='JSON', help='Source receipt.')


@mpi.collective
def handle_module_cli(task, argv=None, *, override_options=None):
    """Handle shared modes before legacy required CLI arguments are parsed."""
    tokens = list(sys.argv[1:] if argv is None else argv)
    if task != 'md' and any(token in ('--plot-only', '--plot-data')
                            or token.startswith('--plot-data=') for token in tokens):
        from canvas.cli import main

        return main(tokens)
    action = tokens[0].partition("=")[0] if tokens else None
    if action in {"--template", "--describe", "--schema", "--list-tasks"}:
        from canvas.cli import main

        return main(tokens)
    manifest = any(
        token.partition("=")[0] in {"--run", "--result-file", "--validate-only"}
        for token in tokens
    )
    if not manifest:
        if mpi.current():
            raise ValueError("Use --run task.in or --run task.json under MPI")
        return None
    from canvas.cli import main

    parser = argparse.ArgumentParser(prog=f'python -m canvas.{task}')
    parser.add_argument('--run', dest='config', required=True)
    parser.add_argument('--validate-only', action='store_true')
    parser.add_argument('--result-file', metavar='FILE')
    parser.add_argument('--result-format', choices=('text', 'json'))
    for flags, _, _, options in override_options or ():
        parser.add_argument(*flags, default=argparse.SUPPRESS, **options)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args(tokens)
    filename = args.config
    overrides = {}
    for _, section, key, options in override_options or ():
        dest = options["dest"]
        if hasattr(args, dest):
            value = getattr(args, dest)
            if key in {"input_structure", "potential_file"}:
                value = str(Path(value).expanduser().resolve())
            overrides.setdefault(section, {})[key] = value
    if Path(filename).suffix.lower() == '.json':
        try:
            document = json.loads(Path(filename).read_text(encoding='utf-8'))
            plot_request = isinstance(document, dict) and 'plot_request_version' in document
            md_request = (task == 'md' and isinstance(document, dict)
                          and 'md_analysis_version' in document)
            if not plot_request and not md_request:
                read_json_config(filename, expected_task=task, overrides=overrides)
        except (ValueError, OSError) as exc:
            sys.stderr.write(f'[-] CANVAS Config Error: {exc}\n')
            return 1
    else:
        from canvas.io.config import parse_task_types, read_input

        try:
            if not Path(filename).is_file():
                raise FileNotFoundError(filename)
            names = parse_task_types(read_input(filename).get('task_type', []))
            if [canonical_task(name) for name in names] != [canonical_task(task)]:
                raise ValueError(f'The manifest must select task_type={task}')
        except (ValueError, OSError) as exc:
            sys.stderr.write(f'[-] CANVAS Config Error: {exc}\n')
            return 1
    arguments = ["--run", filename]
    if args.validate_only:
        arguments.append('--validate-only')
    if args.resume:
        arguments.append('--resume')
    if args.result_file:
        arguments.extend(('--result-file', args.result_file))
    if args.result_format == 'json':
        arguments.extend(('--result-format', 'json'))
    return main(arguments, config_overrides=overrides) if overrides else main(arguments)
