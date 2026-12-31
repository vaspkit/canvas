"""Run one portable analysis against its recorded checks, without a simulation."""

import argparse
import json
from pathlib import Path

from canvas.cli import run_task
import numpy as np


def main():
    root = Path(__file__).resolve().parent
    expected = json.loads((root/"expected.json").read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=sorted(expected), nargs="?",
                        default="debye_cluster")
    name = parser.parse_args().name
    doc = json.loads((root/name/"task.json").read_text())
    case = expected[name]
    if name == "vibronic_emission":
        # Two relaxation energies for m=2 u, f=20 THz and dx=0.1 Å.
        # The CODATA mass conversion differs between SciPy releases.
        from scipy.constants import atomic_mass, elementary_charge

        case["expected"]["stokes_ev"] = (
            2 * atomic_mass * (2 * np.pi * 20e12)**2 * 1e-22 / elementary_charge
        )
    result = run_task("analyze", tool=name, payload=doc["payload"])
    if result["status"] != "succeeded":
        raise RuntimeError(result)
    data = result["data"]["result"]
    for key, reference in case["expected"].items():
        actual = data
        for part in key.split(".") if key else ():
            actual = actual[int(part)] if isinstance(actual, list) else actual[part]
        if np.asarray(reference).dtype.kind in "iuf":
            np.testing.assert_equal(np.shape(reference), np.shape(actual))
            np.testing.assert_allclose(actual, reference, atol=case["atol"],
                                       rtol=case["rtol"], equal_nan=False)
        else:
            np.testing.assert_equal(actual, reference)
    print(json.dumps(data, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
