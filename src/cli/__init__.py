"""Command-line interface for CANVAS scientific operations."""

import argparse
from contextlib import redirect_stdout
from datetime import date
import json
from pathlib import Path
import sys

from canvas.core import mpi
from canvas.settings import __date__, __url__, __version__


def _version_label() -> str:
    """Format the release label independently of the system locale."""
    release = date.fromisoformat(__date__)
    month = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()[release.month - 1]
    return f"CANVAS Version {__version__} ({release.day:02d} {month}. {release.year})"


def print_welcome_banner():
    """Print the 80-column CANVAS banner on the diagnostic stream."""
    import os

    color = sys.stderr.isatty() and not os.getenv("NO_COLOR") and os.getenv("TERM") != "dumb"
    sky = "\033[1;38;2;81;162;227m" if color else ""
    navy = "\033[1;38;2;40;110;184m" if color else ""
    green = "\033[32m" if color else ""
    reset = "\033[0m" if color else ""
    logo = (
        (" ▄████▄   ▄██▄   ██▄   ██", "  ██    ██  ▄██▄   ▄████▄"),
        ("██▀  ▀▀  ▄█▀▀█▄  ███▄  ██", "  ██    ██ ▄█▀▀█▄  ██▄   "),
        ("██      ▄█▀  ▀█▄ ██▀█▄ ██", "   ██  ██ ▄█▀  ▀█▄  ▀███▄"),
        ("██▄  ▄▄ ██    ██ ██ ▀████", "    ████  ██    ██ ▄▄  ██"),
        (" ▀████▀ ▀▀    ▀▀ ██   ███", "     ▀▀   ▀▀    ▀▀ ▀████▀"),
    )
    border = "+" + "-" * 78 + "+"
    lines = [border]
    for can, vas in logo:
        lines.append(f"|              {sky}{can}{navy}{vas}{reset}              |")
    title = "Computational Atomistic Neural-network Versatile Analysis Suite"
    words = [
        (sky if i < 3 else navy) + word[0] + reset + word[1:]
        for i, word in enumerate(title.split())
    ]
    padding = (78 - len(title)) // 2
    lines.append("|" + " " * padding + " ".join(words) + " " * (78 - padding - len(title)) + "|")
    for label in (
        _version_label(),
        "https://github.com/vaspkit/canvas",
        "Lead Developer: Vei WANG (wangvei@icloud.com)",
    ):
        left = (78 - len(label)) // 2
        lines.append("|" + " " * left + green + label + reset + " " * (78-left-len(label)) + "|")
    print("\n".join([*lines, border]), file=sys.stderr)


def _model_action_lines():
    """Render the registered model commands for both help screens."""
    from canvas.validation.schema import MODEL_ACTION_HELP

    return [f"  {'--model ' + name:<33}{help_text}"
            for name, help_text in MODEL_ACTION_HELP.items()]


class _CanvasParser(argparse.ArgumentParser):
    """Keep general help synchronized with the registered CLI options."""

    def format_help(self):
        import textwrap

        lines = [" CANVAS Command-Line Help ".center(80, "="),
                 "Usage: canvas task.in [OPTIONS]",
                 "       canvas --run task.json [OPTIONS]",
                 "       canvas --model ACTION [OPTIONS]",
                 "       canvas --task NAME [OPTIONS]",
                 "       canvas --describe NAME [--json]"]
        groups = {
            "Run Tasks": "task run overwrite_results validate_only resume extend_steps extension_id",
            "Model Actions": None,
            "Results & Plotting": "result_format result_file result_data plot_only plot_data plot_receipt plot_config_file analysis",
            "Workflows": "workflow_status workflow_summary",
            "Tasks & Templates": "list_tasks describe schema template format output json version help",
            "Agent Access": "mcp root allow_execute allow_operation vasp_executable",
        }
        options = {item.dest: item for item in self._actions if item.option_strings}
        for title, names in groups.items():
            lines.extend(["", f" {title} ".center(80, "-")])
            if names is None:
                lines.extend(_model_action_lines())
                continue
            for name in names.split():
                item = options.pop(name)
                label = item.option_strings[0]
                if item.metavar:
                    label += " " + item.metavar
                elif item.choices:
                    label += " " + "|".join(item.choices)
                message = textwrap.wrap(item.help, width=45)
                lines.append(f"  {label:<33}{message[0]}")
                lines.extend(" " * 35 + part for part in message[1:])
        for item in options.values():
            lines.append(f"  {item.option_strings[0]:<33}{item.help}")
        return "\n".join([*lines, "", *textwrap.wrap(self.epilog, width=80), ""])


def _parser():
    parser = _CanvasParser(
        prog="canvas", allow_abbrev=False, add_help=False,
        description="Computational Atomistic Neural-network Versatile Analysis Suite",
        epilog="Examples: canvas task.in | canvas --template md.rdf | "
               "canvas --describe active_learning.select --json",
    )
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--help", action="help", help="Show this help and exit.")
    action.add_argument("--version", action="store_true", help="Show release metadata.")
    action.add_argument("--task", metavar="NAME",
                        help="Direct flags: --task NAME --help")
    action.add_argument("--run", metavar="FILE", help="Read a versioned JSON or INI deck.")
    action.add_argument("--list-tasks", action="store_true", help="List all operations.")
    action.add_argument("--describe", metavar="OPERATION", help="Explain parameters and results.")
    action.add_argument("--schema", metavar="OPERATION", help="Print the JSON Schema.")
    action.add_argument("--template", metavar="OPERATION", help="Generate a request template.")
    action.add_argument("--workflow-status", metavar="RUN", help="Read workflow state.")
    action.add_argument("--workflow-summary", metavar="RUN", help="Read the workflow summary.")
    action.add_argument("--plot-only", action="store_true", help="Render saved data.")
    action.add_argument("--mcp", action="store_true", help="Start the local MCP stdio server.")
    parser.add_argument("task_file", nargs="?", metavar="task.in", help="Shorthand for --run.")
    parser.add_argument("--format", choices=("json", "ini"), help="Template format (default JSON).")
    parser.add_argument("--output", metavar="FILE", help="Template or figure destination.")
    parser.add_argument("--json", action="store_true", help="JSON for list, description or status.")
    parser.add_argument("--validate-only", action="store_true", help="Preflight without computation.")
    parser.add_argument("--extend-steps", type=int, help="Additional MC attempts.")
    parser.add_argument("--extension-id", help="Unique ID for this extension.")
    parser.add_argument("--overwrite-results", "--overwrite", dest="overwrite_results",
                        action=argparse.BooleanOptionalAction, default=None,
                        help="Replace previous results by default. Use --no-overwrite-results to protect them.")
    parser.add_argument("--resume", action="store_true", help="Continue a supported checkpoint.")
    parser.add_argument("--plot-data", metavar="FILE", help="Data archive for --plot-only.")
    parser.add_argument("--plot-receipt", metavar="FILE",
                        help="Verify archived data against an execution receipt.")
    parser.add_argument("--plot-config-file", metavar="FILE", help="Figure preset for --plot-only.")
    parser.add_argument("--analysis", metavar="NAME", help="Property of unlabeled saved MD data.")
    parser.add_argument("--result-format", choices=("text", "json"), help="Terminal result format.")
    parser.add_argument("--result-file", metavar="FILE", help="Write a versioned result receipt.")
    parser.add_argument("--result-data", choices=("summary", "full"), help="Result detail level.")
    parser.add_argument("--root", metavar="DIR", help="Authorized MCP workspace.")
    parser.add_argument("--allow-execute", action="store_true", help="Enable MCP execution.")
    parser.add_argument("--allow-operation", action="append", metavar="OPERATION",
                        help="Authorize a specific operation in the MCP server (repeatable).")
    parser.add_argument("--vasp-executable", metavar="FILE",
                        help="Workspace VASP executable approved for MCP labeling.")
    return parser


def _print_json(value):
    print(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))


def _action(args):
    fields = ("version", "task", "run", "list_tasks", "describe", "schema", "template",
              "workflow_status", "workflow_summary", "plot_only", "mcp")
    selected = next((name for name in fields if getattr(args, name)), None)
    if args.task_file is not None:
        if selected is not None or Path(args.task_file).name != "task.in":
            raise ValueError("Use --run FILE; only task.in has a positional shorthand.")
        return "run"
    if selected is None:
        raise ValueError("Choose an action from canvas --help.")
    return selected


def _validate_options(action, args):
    flags = {
        "run": {"overwrite_results", "extend_steps", "extension_id", "validate_only", "resume", "result_format", "result_file", "result_data"},
        "list_tasks": {"json"}, "describe": {"json"},
        "template": {"format", "output"},
        "workflow_status": {"json"}, "workflow_summary": {"json"},
        "plot_only": {"plot_data", "plot_receipt", "plot_config_file", "analysis", "output",
                      "validate_only", "result_format", "result_file", "result_data"},
        "mcp": {"root", "allow_execute", "allow_operation", "vasp_executable"},
    }
    used = {name for name, value in vars(args).items() if value not in (None, False)}
    conflicts = used - flags.get(action, set()) - {action, "task_file"}
    if conflicts:
        options = ", ".join("--" + field.replace("_", "-") for field in sorted(conflicts))
        raise ValueError(f"Options do not apply to --{action.replace('_', '-')}: {options}.")
    if args.validate_only and args.resume:
        raise ValueError("Choose either --validate-only or --resume.")


def _input(args, action):
    if action == "task":
        raise ValueError("Place --task NAME first for direct flags.")
    if action == "run":
        from canvas.workflow.schema import read_json

        path = Path(args.run or args.task_file).expanduser().resolve()
        if path.suffix.lower() == ".json":
            return read_json(path), path.parent, path
        if path.suffix.lower() != ".in" or not path.is_file():
            raise ValueError(f"Expected an existing .in or .json request: {path}")
        from canvas.cli.direct import read_operation

        return read_operation(path), path.parent, path
    if action == "plot_only":
        return {
            "plot_request_version": 1, "plot_data": args.plot_data,
            "plot_receipt": args.plot_receipt,
            "plot_config_file": args.plot_config_file, "plot_output": args.output,
            "analysis": args.analysis,
        }, Path.cwd(), None
    operation = action.split("_", 1)[1]
    return {
        "workflow_inspection_version": 1, "operation": operation,
        "run": getattr(args, action),
    }, Path.cwd(), None


@mpi.collective
def main(argv=None, *, config_overrides=None):
    """Dispatch all public commands through the operation catalog."""
    from canvas.cli.discovery import (
        describe_operation, operations, render_description, render_template,
        request_schema,
    )

    parser = _parser()
    tokens = list(sys.argv[1:] if argv is None else argv)
    if tokens and tokens[0] in ("--model", "model"):
        from canvas.validation.schema import MODEL_ACTIONS, canonical_model_action

        if len(tokens) < 2 or tokens[1] in ("-h", "--help"):
            print("canvas --model ACTION [--input-structure POSCAR --potential-file FILE ...]")
            print("", " Model Actions ".center(80, "-"), *_model_action_lines(), sep="\n")
            return 0 if len(tokens) > 1 else 2
        action = canonical_model_action(tokens[1])
        if action not in MODEL_ACTIONS:
            print(f"Unknown model action: {tokens[1]}", file=sys.stderr)
            return 2
        if action == "assess" and tokens[2:] in (["--help"], ["-h"]):
            from canvas.validation.presets import PRESETS

            print("canvas --model assess [--preset NAME] [OPTIONS]")
            print("Assess model reliability for a structure and potential.")
            print("Presets: " + ", ".join(PRESETS))
            print("Use --validation.automation for limits and reference files.")
            print("See canvas --task validation --help for all input options.")
            return 0
        if action == "benchmark" and tokens[2:] in (["--help"], ["-h"]):
            print("canvas --model benchmark [--suite quick | --suite standard [--live]] [OPTIONS]")
            print("quick probes the input. standard reuses archived evidence unless --live.")
            print("Use canvas --task validation --help for potential and input controls.")
            return 0
        if action == "benchmark" and "--live" in tokens:
            pos = tokens.index("--live") + 1
            if pos == len(tokens) or tokens[pos].startswith("--"):
                tokens.insert(pos, "true")
        tokens = ["--task", "validation", "--model-action", *tokens[1:]]
    if not tokens or tokens == ["--help"]:
        print_welcome_banner()
        parser.print_help()
        return 0
    try:
        seen = set()
        for token in tokens:
            flag = token.partition("=")[0]
            if flag.startswith("--") and flag != "--allow-operation":
                if flag in seen:
                    raise ValueError(f"Option specified twice: {flag}")
                seen.add(flag)
        if tokens[0].partition("=")[0] == "--task":
            from canvas.cli.direct import parse_direct

            args, document = parse_direct(tokens)
            action = "direct"
        else:
            args = parser.parse_args(tokens)
            action = _action(args)
            _validate_options(action, args)
        if action == "version":
            print(_version_label())
        elif action == "list_tasks":
            entries = list(operations().values())
            if args.json:
                _print_json(entries)
            else:
                for entry in entries:
                    print(f"{entry['operation']:38} {entry['description']}")
        elif action == "describe":
            entry = describe_operation(args.describe)
            if args.json:
                _print_json(entry)
            else:
                print(render_description(entry))
        elif action == "schema":
            _print_json(request_schema(args.schema))
        elif action == "template":
            format_name = args.format or "json"
            rendered = render_template(args.template, format_name).rstrip() + "\n"
            if args.output is not None:
                path = Path(args.output).expanduser()
                extension = ".in" if format_name == "ini" else ".json"
                if path.suffix.lower() != extension:
                    raise ValueError(f"The {format_name} template requires {extension}.")
                with path.open("x", encoding="utf-8") as file:
                    file.write(rendered)
            else:
                sys.stdout.write(rendered)
        elif action == "mcp":
            from canvas.mcp import serve

            return serve(args.root, allow_execute=args.allow_execute,
                         allowed=args.allow_operation, vasp_executable=args.vasp_executable)
        else:
            from canvas.cli.requests import execute

            if action == "direct":
                base, source = Path.cwd(), None
            else:
                document, base, source = _input(args, action)
            if getattr(args, "extend_steps", None) is not None or getattr(
                    args, "extension_id", None):
                if (not args.resume or not args.extension_id
                        or not args.extend_steps or args.extend_steps <= 0):
                    raise ValueError("Use --resume --extend-steps N --extension-id ID")
                config_overrides = dict(config_overrides or {})
                config_overrides["mc"] = dict(
                    config_overrides.get("mc", {}), extend_steps=args.extend_steps,
                    extension_id=args.extension_id,
                )
            if getattr(args, "overwrite_results", None) is not None:
                if document is None:
                    config_overrides = dict(config_overrides or {})
                    config_overrides["system"] = dict(
                        config_overrides.get("system", {}), overwrite_results=args.overwrite_results,
                    )
                else:
                    section = document if "workflow_version" in document else document["system"]
                    section.pop("overwrite", None)
                    section["overwrite_results"] = args.overwrite_results
            as_json = args.json or args.result_format == "json"
            if action in {"direct", "run", "plot_only"} and not args.validate_only:
                print_welcome_banner()
            if as_json:
                with redirect_stdout(sys.stderr):
                    result = execute(document, base, source=source,
                                     check=args.validate_only, resume=args.resume,
                                     receipt=args.result_file, overrides=config_overrides,
                                     result_data=args.result_data or "summary")
                _print_json(result)
            else:
                result = execute(document, base, source=source,
                                 check=args.validate_only, resume=args.resume,
                                 receipt=args.result_file, overrides=config_overrides,
                                     result_data=args.result_data or "summary")
                print(f"{result['operation']}: {result['status']}")
                if action in {"workflow_status", "workflow_summary"} or (
                    args.validate_only and "nodes" in result["data"]
                ):
                    _print_json(result["data"])
                for artifact in result["artifacts"]:
                    print(f"  {artifact['path']}")
            return {"failed": 1, "rejected": 3}.get(result["status"], 0)
        return 0
    except SystemExit as exc:
        return exc.code
    except KeyboardInterrupt:
        print("CANVAS interrupted.", file=sys.stderr)
        return 130
    except (ValueError, TypeError, KeyError, OSError, RuntimeError, ImportError) as exc:
        print(f"CANVAS: {exc}", file=sys.stderr)
        if "args" in locals() and args.result_format == "json":
            _print_json(getattr(exc, "canvas_receipt", {
                "result_version": 2, "status": "failed", "error": str(exc),
            }))
        return 2


@mpi.collective
def run_task(operation, *, base_dir=None, validate_only=False,
             result_file=None, result_data="summary", resume=False, **parameters):
    """Run a registered operation using native Python values and section mappings."""
    from canvas.cli.direct import _layout
    from canvas.cli.requests import execute

    document, fields = _layout(operation)
    sections = {section for section, _ in fields if section}
    if "schema_version" in document:
        sections.update(task.strip() for task in operation.split(","))
    for name, value in parameters.items():
        if name in ("overwrite", "overwrite_results") and "system" in document:
            document["system"][name] = value
        elif ("", name) in fields:
            document[name] = value
        elif isinstance(value, dict) and name in sections:
            if name == "system" and "task_type" in value:
                raise ValueError("Specify the operation only once")
            document.setdefault(name, {}).update(value)
        else:
            raise ValueError(f"Unexpected request field: {name}")
    if validate_only and resume:
        raise ValueError("Choose either validation or resume.")
    base = Path(base_dir or Path.cwd()).expanduser().resolve()
    receipt = base / Path(result_file).expanduser() if result_file else None
    return execute(document, base, check=validate_only, receipt=receipt,
                   result_data=result_data, resume=resume)
