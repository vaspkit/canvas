"""Read variable-size frames with independent PBC and IDs."""
from canvas.cli import run_task


if __name__ == "__main__":
    run_task("single_point", system=dict(input_structure="frames.extxyz",
                                        output_prefix="ar"),
             potential=dict(potential_type="lj", lj_epsilon=.01032,
                            lj_sigma=3.405, lj_cutoff=5.5),
             single_point=dict(all_frames=True))
