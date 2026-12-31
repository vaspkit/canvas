"""Recheck the unchanged historical estimator against its archived values."""

import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

from canvas.coexistence.analysis import fit_interface_displacement, measure_velocity

from run_200ps import BRANCHES, sha

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from assess import read_dump



def main(old, out):
    repo = Path(__file__).resolve().parents[5]
    checks = json.loads((old / "checksums.json").read_text())
    checked = [name for name in checks if (old / name).resolve()
               .is_relative_to(old)]
    for name in checked:
        assert sha(old / name) == checks[name], name
    keys = ("interface_velocities_m_s", "interface_velocity_ci_m_s",
            "interface_fractional", "lattice_step_fractional",
            "lattice_reference_atoms", "displacement_angstrom")
    rows = {}
    for branch in BRANCHES:
        case = old / branch
        steps, cells, frames = read_dump(case / "nph.dump")
        reference = json.loads((case / "interfaces.json").read_text())
        order = {"solid_like": frames[:, :, 6] >= 7}
        with patch("canvas.coexistence.analysis.compute_crystallinity",
                   return_value=order):
            actual = measure_velocity(steps * 2., frames[:, :, :3], cells, 3.6,
                                      [50., 100.], 48, .5)
        for key in ("stationarity_status", "stationarity_reason", "velocity_m_s"):
            assert actual[key] == reference[key]
        errors = {}
        for key in keys:
            x, y = np.array(actual[key]), np.array(reference[key])
            np.testing.assert_allclose(x, y, atol=1e-10, rtol=1e-8)
            errors[key] = float(np.max(np.abs(x - y)))
        halves = json.loads((case / "halves.json").read_text())
        for window, expected in zip(([50, 75], [75, 100]), halves, strict=True):
            got = fit_interface_displacement(actual["time_ps"],
                                             actual["displacement_angstrom"],
                                             window)
            assert got["stationarity_status"] == expected["stationarity_status"]
            np.testing.assert_allclose(got["interface_velocity_ci_m_s"],
                                       expected["interface_velocity_ci_m_s"],
                                       atol=1e-10, rtol=1e-8)
        rows[branch] = errors
    package_files = ("src/coexistence/analysis.py", "src/coexistence/schema.py",
                     "src/md/ordering.py")
    evidence = dict(
        archive_digest_files=len(checked), branches=rows,
        comparison_tolerance=dict(absolute=1e-10, relative=1e-8),
        current_sources={name: sha(repo / name) for name in package_files},
        archive_sources={name: checks["../../../" + name] for name in package_files},
    )
    (out / "historical-replay.json").write_text(json.dumps(evidence, indent=2) + "\n")


if __name__ == "__main__":
    main(*(Path(arg).resolve() for arg in sys.argv[1:]))
