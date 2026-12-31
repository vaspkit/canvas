"""Run a small CANVAS workflow using an explicit Python configuration."""

import argparse
from pathlib import Path

from canvas.workflow import WorkflowEngine

BASE_DIR = Path(__file__).resolve().parent
CONFIG = {
    "workflow_version": "1.0",
    "workflow_name": "workflow_serial_soec_Ar",
    "output_directory": (
        "../../benchmark/workflow_examples/" "workflow_serial_soec_Ar/json"
    ),
    "max_workers": 1,
    "cpu_budget": 1,
    "defaults": {
        "potential": {
            "potential_type": "lj",
            "lj_epsilon": 0.01032,
            "lj_sigma": 3.405,
            "lj_cutoff": 5.0,
        }
    },
    "inputs": {"structure": {"file": "initial.POSCAR", "lattice_dim": "3D"}},
    "nodes": [
        {
            "id": "relax",
            "task_type": "relax",
            "inputs": {"structure": "@inputs.structure"},
            "parameters": {
                "relax_mode": "positions",
                "relax_method": "fire_lbfgs",
                "relax_steps": 100,
                "force_tol": 0.001,
                "print_interval": 10,
                "traj_interval": 1,
            },
        },
        {
            "id": "elastic",
            "task_type": "soec",
            "inputs": {"structure": "@relax.structure"},
            "parameters": {
                "soec_method": "stress",
                "strain_range": 0.005,
                "num_points": 4,
                "relax_atoms": True,
                "auto_relax": False,
                "force_tol": 0.001,
            },
        },
    ],
    "outputs": {
        "relaxed_structure": "@relax.structure",
        "relax_result": "@relax.relax_result",
        "soec_result": "@elastic.soec_result",
    },
}


def main():
    """Execute the Python definition with the same scientific inputs as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    directory = args.output_dir or (
        BASE_DIR / "../../benchmark/workflow_examples/workflow_serial_soec_Ar/python"
    )
    engine = WorkflowEngine(CONFIG, base_dir=BASE_DIR, output_directory=directory)
    if args.check:
        for node in engine.check():
            print(node)
        return 0
    result = engine.run(resume=args.resume)
    print(f"Workflow succeeded: {result.success}; state: {result.state_file}")
    return 0 if result.success else 1


if __name__ == "__main__":
    raise SystemExit(main())
