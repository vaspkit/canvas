"""Check AKMC input equality and rejection before any force evaluations."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from canvas.akmc import resolve_akmc_params
from canvas.core.task_policy import structural_outputs
from canvas.io.config import read_calculation_input
from canvas.io.config_paths import check_results
from canvas.io.json_config import parse_json_config
from canvas.io.result_diagnostics import diagnostic
from canvas.io.template import discover_available_tasks, generate_template


class AKMCInputs(unittest.TestCase):
    def test_examples_and_templates(self):
        self.assertIn("akmc", discover_available_tasks())
        with TemporaryDirectory() as directory:
            for extension in ("in", "json"):
                generate_template("akmc", Path(directory) / f"task.{extension}")
            examples = Path(__file__).resolve().parents[2] / "examples"
            for root in (Path(directory), *examples.glob("akmc_*")):
                with self.subTest(root=root):
                    def read(extension):
                        params = read_calculation_input(root / f"task.{extension}")
                        return resolve_akmc_params(params)

                    self.assertEqual(read("in"), read("json"))

    def test_invalid_controls(self):
        for change in (
            {"kmc_steps": 1.5}, {"random_seed": -1}, {"temperature_k": 0},
            {"max_time_s": -1}, {"force_tol": float("inf")},
            {"initial_displacement": 0}, {"select_atoms": ""},
            {"prefactor_mode": "fallback"}, {"attempt_frequency": 0},
            {"min_searches": 4, "repeat_window": 4, "max_searches": 4},
            {"min_searches": 81}, {"lags_s": [0.1, 0.2, 0.1]},
            {"lags_s": [0.1, 0.2]}, {"output_prefix": "../data"},
            {"single_vacancy": "maybe"}, {"checkpoint_file": ""},
        ):
            with self.subTest(change=change):
                with self.assertRaises(ValueError):
                    resolve_akmc_params(change)
                with self.assertRaises(ValueError):
                    parse_json_config({
                        "schema_version": "1.0",
                        "system": {"task_type": "akmc"}, "akmc": change,
                    })

    def test_parallel_search(self):
        values = resolve_akmc_params({
            "num_workers": 2, "random_seed": 0, "lags_s": [0.1, 0.2, 0.3],
        })
        self.assertEqual(values["num_workers"], 2)
        self.assertEqual(values["lags_s"], [0.1, 0.2, 0.3])
        for invalid in (
            {"num_workers": 2, "compute_device": "cuda"},
            {"num_workers": False}, {"inference_batch": 2},
        ):
            with self.assertRaises(ValueError):
                resolve_akmc_params(invalid)

    def test_protected_paths(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "checkpoint.json"
            path.write_text("{}")
            params = {"task_type": "akmc", "output_dir": folder}
            with self.assertRaises(FileExistsError):
                check_results(params)
            check_results(params, resume=True)
            with self.assertRaises(ValueError):
                check_results(params, sources=[path], resume=True)
            with self.assertRaises(ValueError):
                check_results(params, receipt=path, resume=True)

    def test_partial_sampling_is_visible(self):
        fields = {
            "status": "search_incomplete", "steps": 0, "time_s": 0,
            "transport": {"status": "insufficient_sampling"},
        }
        outcome = diagnostic("akmc", fields)
        self.assertEqual(outcome["status"], "search_incomplete")
        self.assertNotEqual(outcome["quality"]["status"], "PASS")
        failed = type("Failed", (), {"status": "initial_invalid", "final_structure": 1})
        self.assertEqual(structural_outputs("akmc", failed()), {})


if __name__ == "__main__":
    unittest.main()
