"""Run a small CANVAS workflow using an explicit Python configuration."""

import argparse
from pathlib import Path

from canvas.workflow import WorkflowEngine

BASE_DIR = Path(__file__).resolve().parent
CONFIG = {
    "workflow_version": "1.0",
    "workflow_name": "workflow_map_md_Ar",
    "output_directory": "../../benchmark/workflow_examples/workflow_map_md_Ar/json",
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
            "id": "expand",
            "node_type": "transform",
            "operation_type": "apply_strain",
            "inputs": {"structure": "@inputs.structure"},
            "parameters": {
                "strain_tensor": [[0.01, 0.0, 0.0], [0.0, 0.01, 0.0], [0.0, 0.0, 0.01]],
                "affine_positions": True,
            },
        },
        {
            "id": "collect",
            "node_type": "transform",
            "operation_type": "collect_structures",
            "inputs": {
                "reference": "@inputs.structure",
                "expanded": "@expand.structure",
            },
            "parameters": {},
        },
        {
            "id": "evaluate",
            "node_type": "map",
            "resources": {"cpu_cores": 2},
            "inputs": {"items": "@collect.structures"},
            "workflow": {
                "workflow_version": "1.0",
                "inputs": {"structure": {"type": "structure"}},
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
                        "id": "dynamics",
                        "task_type": "md",
                        "inputs": {"structure": "@relax.structure"},
                        "parameters": {
                            "ensemble_type": "nve",
                            "total_steps": 8,
                            "timestep_fs": 0.25,
                            "temperature_k": 10.0,
                            "random_seed": 42,
                            "print_interval": 10,
                            "traj_interval": 1,
                            "auto_plot": False,
                        },
                    },
                ],
                "outputs": {
                    "structure": "@dynamics.final_structure",
                    "candidate": "@relax.candidate",
                    "md_result": "@dynamics.md_result",
                },
            },
            "candidate_output": "candidate",
            "on_item_failure": "stop",
            "min_successful_items": 2,
        },
    ],
    "outputs": {
        "structures": "@evaluate.structure",
        "records": "@evaluate.records",
        "statistics": "@evaluate.statistics",
        "md_results": "@evaluate.md_result",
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
        BASE_DIR / "../../benchmark/workflow_examples/workflow_map_md_Ar/python"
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
