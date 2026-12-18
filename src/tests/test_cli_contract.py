"""Regression coverage for the canonical CLI, JSON and MCP contracts."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from canvas.cli import main
from canvas.cli.discovery import operations
from canvas.mcp import _Server


class OperationContractTests(unittest.TestCase):
    """Check public template parity and rejection at the shared boundary."""

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name).resolve()
        self.server = _Server(self.directory, allow_execute=False, allowed=None,
                              vasp_executable=None)

    def invoke(self, *arguments):
        """Capture the CLI output without launching a scientific process."""
        output = io.StringIO()
        with redirect_stdout(output), redirect_stderr(io.StringIO()):
            status = main(arguments)
        return status, output.getvalue()

    def test_all_operations_publish_the_same_template(self):
        entries = self.server.call("list_operations", {})["operations"]
        self.assertEqual(set(operations()), {entry["operation"] for entry in entries})
        for entry in entries:
            name = entry["operation"]
            with self.subTest(operation=name):
                status, output = self.invoke("--template", name)
                self.assertEqual(status, 0)
                description = self.server.call("describe_operation", {
                    "operation": name, "include_schema": True,
                })
                template = self.server.call("generate_call_template", {
                    "operation": name, "format": "mcp",
                })
                self.assertEqual(json.loads(output), description["template"])
                self.assertEqual(template["request"], description["template"])
                self.assertEqual("call" in template, entry["standalone"])
                if entry["standalone"]:
                    self.assertEqual(template["call"]["arguments"]["request"],
                                     description["template"])
                status, output = self.invoke("--schema", name)
                self.assertEqual(status, 0)
                self.assertEqual(json.loads(output), description["schema"])

    def test_calculation_registry_fields_are_exposed_by_every_adapter(self):
        from canvas.cli.direct import _layout
        from canvas.cli.discovery import describe_operation, request_schema
        from canvas.io.json_config import calculation_sections

        for name, operation in operations().items():
            if operation["family"] != "calculation":
                continue
            with self.subTest(operation=name):
                sections = calculation_sections([name])
                described = describe_operation(name)["sections"]
                schema = request_schema(name)["properties"]
                _, fields = _layout(name)
                for section, specs in sections.items():
                    expected = {spec.name for spec in specs}
                    self.assertEqual(set(described[section]), expected)
                    self.assertEqual(set(schema[section]["properties"]), expected)
                    self.assertEqual(
                        {key for owner, key in fields if owner == section},
                        expected - {"task_type"},
                    )

    def test_new_registry_field_is_discovered_without_adapter_changes(self):
        from unittest.mock import patch

        from canvas.cli import run_task
        from canvas.cli.direct import parse_direct
        from canvas.cli.discovery import describe_operation, render_template
        from canvas.io.config import read_calculation_input
        from canvas.io.json_config import parse_json_config, validate_legacy_scalars
        from canvas.io.schema import ParamSpec, SYSTEM_SPECS

        spec = ParamSpec("test_probe", 1.0, float, aliases=("probe_alias",))
        SYSTEM_SPECS.append(spec)
        self.addCleanup(SYSTEM_SPECS.remove, spec)
        operation = "single_point"
        _, document = parse_direct([
            "--task", operation, "--probe-alias", ".25",
        ])
        self.assertEqual(document["system"]["test_probe"], .25)
        self.assertEqual(parse_json_config(document)["test_probe"], .25)
        self.assertIn("test_probe", describe_operation(operation)["sections"]["system"])
        template = self.server.call("generate_call_template", {
            "operation": operation, "format": "json",
        })
        self.assertEqual(template["request"]["system"]["test_probe"], 1.0)
        self.assertIn("test_probe", render_template(operation, "ini"))
        deck = self.directory / "task.in"
        deck.write_text("task_type = single_point\nprobe_alias = .25\n")
        params = read_calculation_input(deck)
        self.assertEqual(params["test_probe"], .25)
        validate_legacy_scalars(operation, params)
        with patch("canvas.cli.requests.execute") as execute:
            run_task(operation, system={"probe_alias": .25})
            request = execute.call_args.args[0]
            self.assertEqual(parse_json_config(request)["test_probe"], .25)
        for invalid in ("nonsense", "inf"):
            deck.write_text(f"task_type = single_point\ntest_probe = {invalid}\n")
            with self.assertRaises(ValueError):
                validate_legacy_scalars(operation, read_calculation_input(deck))

    def test_shared_boolean_and_nullable_metadata(self):
        from canvas.cli.direct import parse_direct
        from canvas.cli.discovery import request_schema
        from canvas.io.config import read_input

        deck = self.directory / "task.in"
        deck.write_text("task_type = md\nauto_plot = .TRUE.\n")
        self.assertIs(read_input(deck, explicit_only=True)["auto_plot"], True)
        _, document = parse_direct(["--task", "md", "--md.auto-plot", ".TRUE."])
        self.assertIs(document["md"]["auto_plot"], True)
        schema = request_schema("train")["properties"]
        potential = schema["potential"]["properties"]
        self.assertIn("null", potential["potential_path"]["type"])
        self.assertIn("null", schema["plot"]["properties"]["save_bbox"]["type"])

    def test_trajectory_registry_matches_module_defaults(self):
        from canvas.cli.discovery import describe_operation
        from canvas.md.__main__ import build_cli_parser
        from canvas.md.request import TRAJECTORY_SPECS

        args = build_cli_parser().parse_args([])
        metadata = describe_operation("md.msd")["sections"]["trajectory_options"]
        for spec in TRAJECTORY_SPECS:
            self.assertEqual(getattr(args, spec.name), spec.default)
            self.assertEqual(metadata[spec.name]["default"], spec.default)
        self.assertEqual(args.traj_interval, 10)

    def test_mc_trajectory_default_is_independent_of_print_interval(self):
        from canvas.io.config import read_calculation_input
        from canvas.io.json_config import parse_json_config
        from canvas.mc.schema import resolve_mc_params

        deck = self.directory / "task.in"
        for task in ("mc", "monte_carlo"):
            with self.subTest(task=task):
                deck.write_text(f"task_type = {task}\nprint_interval = 4\n")
                ini_params = read_calculation_input(deck)
                json_params = parse_json_config(
                    {"system": {"task_type": "mc"}, "mc": {"print_interval": 4}},
                    base_dir=self.directory,
                )
                self.assertEqual(ini_params["traj_interval"],
                                 resolve_mc_params(json_params).traj_interval)
        deck.write_text("task_type = md, mc\nprint_interval = 4\n")
        params = read_calculation_input(deck)
        self.assertEqual(params["traj_interval"], 4)
        self.assertEqual(params["__task_parameters__"]["mc"]["traj_interval"], 100)
        deck.write_text("task_type = mc\nprint_interval = 4\nntraj = 7\n")
        self.assertEqual(read_calculation_input(deck)["traj_interval"], 7)

    def test_train_uses_output_directory_with_a_filename_prefix(self):
        from canvas.io.config import read_calculation_input
        from canvas.io.json_config import parse_json_config

        deck = self.directory / "task.in"
        deck.write_text("task_type = train\noutput_prefix = dimer\noutput_dir = models\n")
        ini_params = read_calculation_input(deck)
        for section in ("system", "train"):
            with self.subTest(section=section):
                request = {"system": {"task_type": "train"},
                           "train": {"output_dir": "models"}}
                request[section]["output_prefix"] = "dimer"
                json_params = parse_json_config(request, base_dir=self.directory,
                                               validate=False)
                self.assertEqual(ini_params["output_prefix"], "dimer")
                self.assertEqual(ini_params["output_prefix"], json_params["output_prefix"])
                self.assertEqual(ini_params["output_dir"], json_params["output_dir"])

    def test_old_invocations_and_invalid_request_versions_are_rejected(self):
        path = self.directory / "request.json"
        requests = (
            {"active_learning_version": 1, "command": "select",
             "parameters": {"configuration": "settings.json"}},
            {"active_learning_version": 2, "command": "select",
             "parameters": {"configuration": "settings.json"}},
            {"system": {"task_type": "single_point"}},
            {"schema_version": "1.0", "md_analysis_version": 1},
        )
        for request in requests:
            path.write_text(json.dumps(request), encoding="utf-8")
            self.assertEqual(self.invoke("--run", str(path), "--validate-only")[0], 2)
        for arguments in (
            ("template", "--task", "eos"),
            ("--template", "--task", "md"),
            (str(path),),
            ("--run", str(path), "--check"),
            ("--run", str(path), "--run", str(path)),
            ("--describe", "eos", "--output", "out"),
        ):
            self.assertEqual(self.invoke(*arguments)[0], 2)
        self.assertEqual(list(self.directory.iterdir()), [path])


if __name__ == "__main__":
    unittest.main()
