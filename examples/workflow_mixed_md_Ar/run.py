"""Run a small CANVAS workflow using an explicit Python configuration."""

import argparse
from pathlib import Path

from canvas.workflow import WorkflowEngine

BASE_DIR = Path(__file__).resolve().parent
CONFIG = {
    "workflow_version": "1.0",
    "workflow_name": "workflow_mixed_md_Ar",
    "output_directory": "../../benchmark/workflow_examples/workflow_mixed_md_Ar/json",
    "max_workers": 2,
    "cpu_budget": 2,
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
            "id": "cold",
            "task_type": "md",
            "inputs": {"structure": "@relax.structure"},
            "parameters": {
                "ensemble_type": "nve",
                "total_steps": 8,
                "timestep_fs": 0.25,
                "temperature_k": 5.0,
                "random_seed": 7,
                "print_interval": 10,
                "traj_interval": 1,
                "auto_plot": False,
            },
        },
        {
            "id": "hot",
            "task_type": "md",
            "inputs": {"structure": "@relax.structure"},
            "parameters": {
                "ensemble_type": "nvt_bussi",
                "total_steps": 8,
                "timestep_fs": 0.25,
                "temperature_k": 15.0,
                "random_seed": 11,
                "print_interval": 10,
                "traj_interval": 1,
                "auto_plot": False,
                "taut_fs": 50.0,
            },
        },
        {
            "id": "quench_cold",
            "task_type": "relax",
            "inputs": {"structure": "@cold.final_structure"},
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
            "id": "quench_hot",
            "task_type": "relax",
            "inputs": {"structure": "@hot.final_structure"},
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
            "id": "collect",
            "node_type": "transform",
            "operation_type": "collect_structures",
            "inputs": {
                "cold": "@quench_cold.structure",
                "hot": "@quench_hot.structure",
            },
            "parameters": {},
        },
    ],
    "outputs": {
        "structures": "@collect.structures",
        "cold_candidate": "@quench_cold.candidate",
        "hot_candidate": "@quench_hot.candidate",
        "cold_md": "@cold.md_result",
        "hot_md": "@hot.md_result",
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
        BASE_DIR / "../../benchmark/workflow_examples/workflow_mixed_md_Ar/python"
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
