"""Regression coverage for the canonical CLI, JSON and MCP contracts."""

from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from canvas.cli import main
from canvas.cli.discovery import operations
from canvas.io.result_diagnostics import diagnostic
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

    def test_top_level_model_spelling(self):
        from canvas.validation.schema import MODEL_ACTIONS

        status, help_text = self.invoke("--help")
        self.assertEqual(status, 0)
        self.assertIn("canvas --model ACTION", help_text)
        heading = " Model Actions ".center(80, "-")
        self.assertIn(heading, help_text)
        rows = help_text.split(heading)[1].strip("\n").split("\n\n")[0].splitlines()
        self.assertEqual([row[:35].strip() for row in rows],
                         [f"--model {name}" for name in MODEL_ACTIONS])
        self.assertEqual(self.invoke("--model", "--help")[1].splitlines()[-len(rows):], rows)
        for row in rows:
            self.assertTrue(row[35:].strip())
            self.assertLessEqual(len(row), 80)
        for action in ("--help", "assess", "benchmark", "doctor", "unknown"):
            with self.subTest(action=action):
                args = [action] if action == "--help" else [action, "--help"]
                current = self.invoke("--model", *args)
                self.assertEqual(current, self.invoke("model", *args))
                self.assertEqual(current[0], 2 if action == "unknown" else 0)
                if current[0] == 0:
                    self.assertIn("canvas --model ", current[1])
        for action in MODEL_ACTIONS:
            with self.subTest(action=action), patch("canvas.cli.requests.execute") as execute:
                execute.return_value = {
                    "operation": "validation", "status": "completed", "artifacts": [],
                }
                for spelling in ("--model", "model"):
                    status, _ = self.invoke(spelling, action, "--potential-file", "demo.model")
                    self.assertEqual(status, 0)
                self.assertEqual(execute.call_count, 2)
                self.assertEqual(*execute.call_args_list)
                request = execute.call_args.args[0]
                self.assertEqual(request["validation"]["model_action"], action)
                self.assertEqual(request["potential"]["potential_file"], "demo.model")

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

    def test_serial_plot_flags_stay_in_their_own_sections(self):
        from canvas.io.config import read_calculation_input

        deck = self.directory / "task.in"
        deck.write_text("task_type = relax, md\n[md]\nauto_plot = false\n")
        params = read_calculation_input(deck)
        self.assertNotIn("auto_plot", params)
        self.assertIs(params["__task_parameters__"]["md"]["auto_plot"], False)

        deck.write_text(
            "task_type = relax, md\n[plot]\nauto_plot = true\n"
            "[md]\nauto_plot = false\n"
        )
        params = read_calculation_input(deck)
        self.assertIs(params["auto_plot"], True)
        self.assertIs(params["__task_parameters__"]["md"]["auto_plot"], False)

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

    def test_train_ini_checkpoint_alias_matches_json(self):
        from canvas.io.config import read_calculation_input
        from canvas.io.json_config import parse_json_config

        deck = self.directory / "task.in"
        for key in ("potential_file", "potential_path", "model_file"):
            with self.subTest(key=key):
                deck.write_text(
                    f"task_type = train\n[potential]\n{key} = foundation.model\n"
                )
                ini = read_calculation_input(deck)
                request = {
                    "system": {"task_type": "train"},
                    "potential": {key: "foundation.model"},
                }
                data = parse_json_config(
                    request, base_dir=self.directory, validate=False,
                )
                self.assertEqual(ini["potential_path"], data["potential_path"])
        deck.write_text("task_type = train\n")
        self.assertIsNone(read_calculation_input(deck)["potential_path"])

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


class MCPEnhancementTests(unittest.TestCase):
    """Exercise catalog, drafts, scientific evidence and registered paging."""

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.server = _Server(self.root, allow_execute=False, allowed=None,
                              vasp_executable=None)

    def test_search_and_bound_cursor(self):
        args = {"query": "分析已有轨迹，查看锂扩散", "input_kind": "trajectory", "limit": 1}
        page = self.server.call("list_operations", args)
        self.assertGreater(page["total"], 1)
        self.assertEqual(page["operations"][0]["family"], "md_analysis")
        cursor = page["next_cursor"]
        next_page = self.server.call("list_operations", {**args, "cursor": cursor})
        self.assertNotEqual(page["operations"], next_page["operations"])
        with self.assertRaises(ValueError):
            self.server.call("list_operations", {**args, "cursor": cursor, "query": "RDF"})
        with self.assertRaises(ValueError):
            self.server.call("list_operations", {"limit": True})

    def test_draft_is_read_only_and_uses_native_node_references(self):
        with patch("canvas.mcp.run_worker") as worker:
            plan = self.server.call("generate_call_template", {"plan": "supercell_relax"})
            draft = self.server.call("generate_call_template", {"operation": "relax",
                                                                "compact": True})
        worker.assert_not_called()
        self.assertNotIn("potential", draft["request"])
        self.assertIn("potential", draft["pending_inputs"])
        nodes = plan["workflow_draft"]["nodes"]
        self.assertEqual(nodes[0]["operation_type"], "make_supercell")
        self.assertEqual(nodes[1]["inputs"]["structure"], "@supercell.structure")

    @unittest.skipUnless(os.name == "posix", "POSIX worker lease")
    def test_async_status_distinguishes_live_worker_and_interruption(self):
        import fcntl

        run_id = "b" * 32
        folder = self.root / ".canvas-mcp" / run_id
        folder.mkdir(parents=True)
        (folder / "job.json").write_text(json.dumps({
            "run_id": run_id, "status": "running", "attempt": 1,
        }))
        with (folder / "worker.lock").open("xb") as lease:
            fcntl.flock(lease, fcntl.LOCK_EX)
            current = self.server.call("run_status", {"run_id": run_id})
            self.assertEqual(current["status"], "running")
        current = self.server.call("run_status", {"run_id": run_id})
        self.assertEqual(current["status"], "interrupted")
        (folder / "result.json").write_text(json.dumps({"status": "succeeded"}))
        self.assertEqual(self.server.call("run_status", {"run_id": run_id})["status"],
                         "succeeded")

    def test_discovery_without_worker(self):
        with patch("canvas.mcp.supported", return_value=False):
            rows = self.server.call("list_operations", {"query": "声子"})
            self.assertTrue(rows["operations"])
            self.assertFalse(any(row["execute_allowed"] for row in rows["operations"]))

    def test_registered_arrays_reassemble_and_reject_changed_files(self):
        run_id = "a" * 32
        folder = self.root / ".canvas-mcp" / run_id
        folder.mkdir(parents=True)
        file = folder / "arrays.npz"
        values = np.arange(3600, dtype=float).reshape(1200, 3)
        np.savez_compressed(file, forces=values)
        def make_receipt():
            return {"status": "succeeded", "data": {
                "array_file": file.name,
                "array_sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
                "tasks": [{"task": "single_point", "units": {"forces": "eV/angstrom"},
                           "arrays": {"forces": {"key": "forces", "shape": [1200, 3],
                                                 "dtype": "float64"}}}],
            }}
        receipt = make_receipt()
        (folder / "result.json").write_text(json.dumps(receipt))
        args = {"run_id": run_id, "artifact_id": "result_arrays", "array": "forces"}
        detail = self.server.call("read_result", {"run_id": run_id,
                                                  "quantity": "forces"})
        self.assertEqual(detail["matches"][0]["unit"], "eV/angstrom")
        start, merged = 0, []
        while start is not None:
            page = self.server.call("read_artifact", {**args, "start": start})
            merged.extend(page["values"])
            start = page["next_start"]
        np.testing.assert_array_equal(merged, values.ravel())
        page = self.server.call("read_artifact", {**args, "axis": 0, "start": 2, "stop": 7})
        np.testing.assert_array_equal(page["values"], values[2:7])
        with self.assertRaises(ValueError):
            self.server.call("read_artifact", {**args, "stop": 4096})
        with self.assertRaises(ValueError):
            self.server.call("read_artifact", {**args, "artifact_id": "../bad"})
        with self.assertRaises(ValueError):
            self.server.call("read_artifact", {**args, "sha256": "old"})
        with file.open("ab") as stream:
            stream.write(b"modified")
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.server.call("read_artifact", args)
        outside = self.root / "other.npz"
        file.rename(outside)
        file.symlink_to(outside)
        with self.assertRaises(OSError):
            self.server.call("read_artifact", args)

    def test_trajectory_prefix_retains_ambiguity(self):
        from canvas.mcp.preflight import md
        from canvas.md.request import arguments, template

        doc = template("msd")
        path = self.root / "trajectory.extxyz"
        path.write_text(
            '1\nLattice="8 0 0 0 8 0 0 0 8" Time=0\nLi 7.9 0 0\n'
            '1\nLattice="9 0 0 0 8 0 0 0 8" Time=0\nLi 0.1 0 0\n'
        )
        report = {"checks": []}
        md(report, arguments(doc, self.root), doc)
        checks = {row["code"]: row for row in report["checks"]}
        self.assertTrue(checks["TRAJECTORY_PREFIX"]["variable_cell_seen"])
        self.assertTrue(checks["TRAJECTORY_PREFIX"]["nonincreasing_time"])
        self.assertEqual(checks["TRAJECTORY_QUALITY"]["state"], "unknown")
        self.assertEqual(checks["TIME_CALIBRATION"]["state"], "unknown")

    def test_science_reviews_qha_and_preserves_phonon_source_indices(self):
        from canvas.io.result_diagnostics import compare_phonon_spectra

        qha = diagnostic("qha", {
            "raw_volumes": [10., 11., 12.], "v0_t": [11., 12.],
            "cp": [19., 1.], "cv": [20., 1.], "temperatures": [100, 200],
        })
        self.assertEqual(qha["status"], "fit_needs_review")
        self.assertEqual(qha["boundary_or_outside_indices"], [1])
        self.assertEqual(qha["negative_cp_minus_cv_temperatures_k"], [100])
        self.assertEqual(diagnostic("unfolding", {})["status"], "not_assessed")

        gap = float("nan")
        g, x = [0, 0, 0], [.5, 0, 0]
        report = compare_phonon_spectra(
            [g, [gap] * 3, x], [[0], [gap], [1]], [g, x], [[0], [-1]],
            tolerance_thz=.02,
        )
        self.assertFalse(report["path_segments_match"])
        change = report["changed_instability_points"][0]
        self.assertEqual((change["comparison_index"], change["row_a"], change["row_b"]),
                         (1, 2, 1))

    def test_native_scientific_outcomes(self):
        relax = diagnostic("relax", {"converged": False, "params": {"force_tol": .01}})
        self.assertEqual(relax["status"], "unconverged")
        self.assertEqual(diagnostic("coexistence", {"melting_status": "unresolved"})
                         ["status"], "unresolved")
        data = {"is_dynamically_stable": False, "bands": np.array([[0., -1.], [2., 1.]]),
                "dos_omega": np.empty(0), "q_coords_frac": np.zeros((2, 3))}
        phonon = diagnostic("phonon", data)
        self.assertEqual(phonon["scope"], "sampled path only")
        self.assertEqual(phonon["path_minimum"]["frequency"], -1.)
        self.assertEqual(phonon["path_minimum"]["mode_index"], 1)


class ArchivedAssessmentTests(unittest.TestCase):
    def test_model_coverage_and_energy_basis(self):
        from canvas.validation.applicability import compare_model_evidence

        reference = {
            "sha256": "0" * 64, "frames": 1, "energy_basis": "same theory",
            "labels": {"energy_eV_atom": [-1.0], "force_eV_A": [0.0, 0.0, 0.0]},
        }
        candidate = dict(
            id="test", model={"sha256": "1" * 64}, reference_sha256="0" * 64,
            predictions={"energy_eV_atom": [-1.0]}, missing={"force_eV_A": "unsupported"},
        )
        result = compare_model_evidence(reference, [candidate],
                                        limits={"force_eV_A": 0.1})
        row = result["models"]["test"]["quantities"]
        self.assertEqual(result["meeting_all_supplied_limits"], [])
        self.assertEqual(row["energy_eV_atom"]["status"], "energy_basis_unverified")
        self.assertEqual(row["force_eV_A"]["coverage"], 0.0)
        self.assertEqual(row["stress_eV_A3"]["status"], "missing_reference")
        with self.assertRaisesRegex(ValueError, "different ordered reference"):
            compare_model_evidence(reference, [dict(candidate, reference_sha256="2" * 64)])
        with self.assertRaisesRegex(ValueError, "does not cover"):
            compare_model_evidence(reference, [dict(
                candidate, energy_basis="same theory", predictions={"energy_eV_atom": []},
            )])

    def test_joint_scan_budget_and_noisy_samples(self):
        from canvas.convergence import assess_observations

        common = dict(settings=[1, 2], axes={"mesh": [2, 4]}, observable="energy",
                      unit="eV", absolute_tolerance=0.01, relative_tolerance=0.0,
                      stable_steps=1)
        result = assess_observations(observations=[[1.0]] * 4, **common)
        self.assertEqual(result["recommended"], {"primary": 1, "mesh": 2})
        partial = assess_observations(observations=[[1.0]] * 3,
                                      stop_reason="setting_budget", **common)
        self.assertEqual(partial["status"], "budget_exhausted")
        self.assertEqual(partial["evaluated_settings"], 3)
        self.assertIsNone(partial["recommended"])
        with self.assertRaisesRegex(ValueError, "explicit stop reason"):
            assess_observations(observations=[[1.0]] * 3, **common)
        noisy = assess_observations(observations=[[0.5, 1.5]] * 4, **common)
        self.assertEqual(noisy["status"], "unresolved")

    def test_scan_preflight_includes_nested_model_requirements(self):
        from canvas.mcp.preflight import required_properties

        config = {"convergence": dict(
            scan_task="md", scan_parameter="ensemble_type",
            scan_values=["nve", "npt"], fixed_parameters={"calculate_thermal_conductivity": True},
        )}
        self.assertEqual(required_properties(config, True), (True, True, True))
        config["convergence"] = dict(
            scan_task="eos", scan_parameter="num_points", scan_values=[5, 7],
            fixed_parameters={"relax_atoms": False},
        )
        self.assertEqual(required_properties(config, True), (False, False, False))


class RecoveryControlsTests(unittest.TestCase):
    def test_explicit_resource_failures_and_unknown_worker_loss(self):
        import errno

        from canvas.mcp.jobs import failure_kind

        self.assertEqual(failure_kind(MemoryError()), "out_of_memory")
        self.assertEqual(failure_kind(OSError(errno.ENOMEM, "allocation")), "out_of_memory")
        self.assertEqual(failure_kind(OSError(errno.ENOSPC, "write")), "out_of_storage")
        self.assertEqual(failure_kind(RuntimeError("worker exited")), "worker_error")


if __name__ == "__main__":
    unittest.main()
