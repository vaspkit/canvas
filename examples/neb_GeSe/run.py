"""Run the zero-stress GeSe switching path using the public Python API."""

from pathlib import Path

from canvas.cli import run_task


def main():
    """Use the four-site correspondence and the model used for both endpoints."""
    return run_task(
        "neb",
        base_dir=Path(__file__).resolve().parent,
        system=dict(input_structure="POSCAR_IS", lattice_dim="2D"),
        potential=dict(
            potential_type="mace",
            potential_file="../../models/mace-mh-1.model",
            dataset_type="omat_pbe",
            compute_device="cpu",
            tensor_dtype="float64",
        ),
        execution=dict(cpu_threads=1, num_workers=1, inference_batch=1),
        plot=dict(auto_plot=True),
        neb=dict(
            final_structure="POSCAR_FS",
            variable_cell=True,
            image_count=3,
            interp_method="linear",
            climb_image=True,
            force_tol=1e-4,
            in_plane_stress_tol=0.001,
            max_iters=500,
            dt_init=0.025,
            dt_max=0.16,
            output_prefix="gese",
        ),
    )


if __name__ == "__main__":
    main()
