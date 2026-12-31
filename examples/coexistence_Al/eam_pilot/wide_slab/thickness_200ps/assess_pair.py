"""Compare late NPH temperature windows and separate interface velocities."""

from collections import deque
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np

from canvas.md.ordering import compute_crystallinity

from run_pair import FIRST_STEP, LAST_STEP, SOURCES, thermo_line, write_json

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "independent_930k"))
import assess_930k as baseline

ATOM_COUNTS = {"thin": 2880, "thick": 4320}
WINDOWS = ((100, 150), (150, 200))


def check_seam(parent, case, cells, frames, atoms):
    """Verify both readbacks and the archived 100 ps snapshot."""
    old = parent / "50-100ps"
    for log, reference, step in (
        ("start.verify.log", old / "nph.log", FIRST_STEP),
        ("final.verify.log", case / "nph.log", LAST_STEP),
    ):
        assert thermo_line(case / log, step) == thermo_line(reference, step)

    with (old / "nph.dump").open() as stream:
        saved = list(deque(stream, maxlen=atoms + 9))
    assert int(saved[1]) == FIRST_STEP
    length = np.diff(np.loadtxt(saved[5:8])).ravel()
    original = np.loadtxt(saved[9:])
    np.testing.assert_array_equal(original[:, 0], np.arange(1, atoms + 1))
    np.testing.assert_array_equal(original[:, 4:], frames[0, :, 3:])
    np.testing.assert_array_equal(length, np.diag(cells[0]))
    difference = original[:, 1:4] - frames[0, :, :3]
    error = float(np.max(np.abs(difference - np.rint(difference / length) * length)))
    assert error < 1e-11
    return error


def measure(steps, cells, frames, order):
    """Use the established tracking and confidence intervals on both sides."""
    xyz = frames[:, :, :3]
    with patch("canvas.coexistence.analysis.compute_crystallinity", return_value=order):
        history = baseline.measure_velocity(steps * 2., xyz, cells,
                                            baseline.CUTOFF, [100, 200],
                                            baseline.BINS, baseline.LEVEL)
    displacement = history.get("displacement_angstrom", [])
    sampled = history["time_ps"][:len(displacement)]
    windows = [baseline.fit_interface_displacement(sampled, displacement, window)
               for window in WINDOWS]
    return history, windows


def inspect(label, old, case):
    """Compute diagnostics for one complete 100 ps continuation."""
    start = time.monotonic()
    atoms = ATOM_COUNTS[label]
    with patch.object(baseline, "ATOMS", atoms):
        thermal, steps, cells, frames = baseline.read_segment(case, FIRST_STEP,
                                                               LAST_STEP)
        phase = baseline.phase_profile(steps, cells, frames)
        windows = [baseline.window_stats(thermal, phase, *window)
                   for window in WINDOWS]
    predecessor = np.loadtxt(old / "thermal.dat")
    predecessor_phase = np.loadtxt(old / "phase.dat")
    np.testing.assert_array_equal(predecessor[-1], thermal[0])
    np.testing.assert_array_equal(predecessor_phase[-1], phase[0])
    seam = check_seam(old, case, cells, frames, atoms)
    temp_error = baseline.check_temperature(frames[:, :, 3:6] / 1000,
                                            thermal[::2, 1])

    order = compute_crystallinity(frames[:, :, :3], cells, baseline.CUTOFF)
    np.testing.assert_array_equal(order["solid_bonds"], frames[:, :, 6])
    history, halves = measure(steps, cells, frames, order)
    np.testing.assert_array_equal(history["solid_fraction"], phase[:, 1])
    baseline.write_tables(case, thermal, phase)
    write_json(case / "interfaces.json", history)
    write_json(case / "halves.json", halves)
    np.savetxt(case / "thermal_0_200ps.dat", np.r_[predecessor, thermal[1:]],
               header="time_ps T_K E_ext_eV Pxx_GPa Pyy_GPa Pzz_GPa")
    np.savetxt(case / "phase_0_200ps.dat", np.r_[predecessor_phase, phase[1:]],
               header="time_ps solid_fraction two_interfaces")
    old_start, old_stop = 50, 100
    previous = predecessor[(predecessor[:, 0] > old_start)
                           & (predecessor[:, 0] <= old_stop), 1]
    lost = phase[phase[:, 2] == 0, 0]
    temperature_blocks = [row["mean_K"] for row in windows]
    fit_keys = ("stationarity_status", "stationarity_reason",
                "interface_velocities_m_s", "interface_velocity_ci_m_s",
                "velocity_m_s")
    result = dict(
        atoms=atoms, windows=windows, prior_50_100_ps_mean_K=previous.mean(),
        temperature_shift_K=temperature_blocks[1] - temperature_blocks[0],
        energy_span_meV_atom=np.ptp(thermal[:, 2]) * 1000 / atoms,
        first_unresolved_ps=lost[0] if len(lost) else None,
        visible_frames=int(phase[:, 2].sum()), frames=len(phase),
        tracked_frames=history["valid_frames"], tracking_stop_reason=history["stop_reason"],
        counted_order_labels=order["solid_bonds"].size,
        max_restart_periodic_difference_A=seam,
        kinetic_max_difference_K=temp_error,
        full_fit={k: history.get(k) for k in fit_keys},
        half_fits=[{k: fit.get(k) for k in fit_keys} for fit in halves],
        analysis_s=time.monotonic() - start,
    )
    write_json(case / "checks.json", result)
    print(f"{label}: {result['tracked_frames']}/{len(phase)} tracked, "
          f"{history['stationarity_status']}", flush=True)
    return result


def compare(archive, output):
    start = time.monotonic()
    labels = list(SOURCES)
    sources = [archive / SOURCES[label] for label in labels]
    cases = [output / label for label in labels]
    with ProcessPoolExecutor(max_workers=len(labels)) as pool:
        branches = dict(zip(labels, pool.map(inspect, labels, sources, cases),
                            strict=True))
    values = {label: np.array([row["mean_K"] for row in b["windows"]])
              for label, b in branches.items()}
    difference = values["thick"] - values["thin"]
    write_json(output / "summary.json", dict(
        branches=branches, windows_ps=WINDOWS,
        thick_minus_thin_K=difference.tolist(), plateau_width_K=baseline.LIMITS["width_k"],
        analysis_wall_s=time.monotonic() - start,
        timing=json.loads((output / "elapsed.json").read_text()),
    ))


if __name__ == "__main__":
    compare(*(Path(arg).resolve() for arg in sys.argv[1:]))
