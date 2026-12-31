"""Compare the late equal-enthalpy trajectory against archived Al trajectories."""

from collections import deque
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np

from canvas.md.ordering import compute_crystallinity

from run_continuation import ATOMS, END, SOURCE, START, sha, thermo_line, write_json

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "thickness_200ps"))
from assess_pair import WINDOWS, baseline, measure

REFERENCE = "eam-al-thickness-200ps-20261220"
REF_ATOMS = {"thin": 2880, "thick": 4320}
FIT_START = 50000
FIT_FIELDS = (
    "stationarity_status", "stationarity_reason",
    "interface_velocities_m_s", "interface_velocity_ci_m_s", "velocity_m_s",
)


def read_log(case, first, last):
    strings = [row.split() for row in (case / "nph.log").read_text().splitlines()]
    logs = np.array([row for row in strings if len(row) == 11 and row[0].isdigit()],
                    dtype=float)
    np.testing.assert_array_equal(logs[:, 0], np.arange(first, last + 1, 50))
    return logs


def check_seam(source, case, cell, frame):
    """Check the 50 ps restart seam and the 200 ps binary readback."""
    past = source / "25-50ps"
    for log, path, step in (
        ("start.verify.log", past / "nph.log", START),
        ("final.verify.log", case / "nph.log", END),
    ):
        assert thermo_line(case / log, step) == thermo_line(path, step)
    with (past / "nph.dump").open() as stream:
        lines = list(deque(stream, maxlen=ATOMS + 9))
    assert int(lines[1]) == START
    length = np.diff(np.loadtxt(lines[5:8])).ravel()
    original = np.loadtxt(lines[9:])
    np.testing.assert_array_equal(original[:, 0], np.arange(1, ATOMS + 1))
    np.testing.assert_array_equal(original[:, 4:], frame[:, 3:])
    np.testing.assert_array_equal(length, np.diag(cell))
    delta = original[:, 1:4] - frame[:, :3]
    difference = float(np.max(np.abs(delta - np.rint(delta / length) * length)))
    assert difference < 1e-11
    return difference


def stats(thermal, phase, log, atoms):
    """Compute age-matched temperature, physical/extended enthalpy and phase data."""
    np.testing.assert_array_equal(thermal[:, 0], log[:, 0] * .002)
    rows = []
    for lo, hi in WINDOWS:
        with patch.object(baseline, "ATOMS", atoms):
            row = baseline.window_stats(thermal, phase, lo, hi)
        mask = (thermal[:, 0] > lo) & (thermal[:, 0] <= hi)
        row.update(
            physical_H_meV_atom=log[mask, 3].mean() * 1000 / atoms,
            extended_H_meV_atom=log[mask, 10].mean() * 1000 / atoms,
            liquid_fraction=1 - row["mean_solid_fraction"],
        )
        rows.append(row)
    return rows


def summarize(thermal, phase, log, atoms, history, windows):
    return dict(
        atoms=atoms, windows=stats(thermal, phase, log, atoms),
        tracked_late_frames=history["valid_frames"],
        first_unresolved_late_ps=history["time_ps"][history["valid_frames"]]
        if history["valid_frames"] < len(history["time_ps"]) else None,
        late_tracking_stop_reason=history["stop_reason"],
        full_fit={k: history.get(k) for k in FIT_FIELDS},
        window_fits=[{k: row.get(k) for k in FIT_FIELDS} for row in windows],
    )


def matched(archive, out):
    source, case = archive / SOURCE, out / "50-200ps"
    with patch.object(baseline, "ATOMS", ATOMS):
        thermal, steps, cells, frames = baseline.read_segment(case, START, END)
    seam = check_seam(source, case, cells[0], frames[0])
    phase = baseline.phase_profile(steps, cells, frames)
    t0 = np.loadtxt(source / "matched/thermal.dat")
    p0 = np.loadtxt(source / "matched/phase.dat")
    np.testing.assert_array_equal(t0[-1], thermal[0])
    np.testing.assert_array_equal(p0[-1], phase[0])
    baseline.check_temperature(frames[:, :, 3:6] / 1000, thermal[::2, 1])
    late = steps >= FIT_START
    order = compute_crystallinity(frames[late, :, :3], cells[late], baseline.CUTOFF)
    np.testing.assert_array_equal(order["solid_bonds"], frames[late, :, 6])
    history, halves = measure(steps[late], cells[late], frames[late], order)
    np.testing.assert_array_equal(history["solid_fraction"], phase[late, 1])

    baseline.write_tables(case, thermal, phase)
    write_json(case / "interfaces.json", history)
    write_json(case / "halves.json", halves)
    np.savetxt(case / "thermal_0_200ps.dat", np.r_[t0, thermal[1:]],
               header="time_ps T_K E_ext_eV Pxx_GPa Pyy_GPa Pzz_GPa")
    np.savetxt(case / "phase_0_200ps.dat", np.r_[p0, phase[1:]],
               header="time_ps solid_fraction two_interfaces")
    log = read_log(case, START, END)
    result = summarize(thermal, phase, log, ATOMS, history, halves)
    result.update(
        verified_order_counts=order["solid_bonds"].size,
        visible_continuation_frames=int(phase[:, 2].sum()),
        continuation_frames=len(phase),
        continuation_extended_H_span_meV_atom=np.ptp(thermal[:, 2]) * 1000 / ATOMS,
        maximum_restart_periodic_position_difference_A=seam,
    )
    return result


def archived(archive, label):
    reference = archive / REFERENCE
    hashes = json.loads((reference / "checksums.json").read_text())
    for name in ("nph.log", "interfaces.json", "halves.json", "thermal.dat", "phase.dat"):
        assert sha(reference / label / name) == hashes[f"{label}/{name}"]
    case = reference / label
    thermal, phase = (np.loadtxt(case / f"{n}.dat") for n in ("thermal", "phase"))
    history, halves = (json.loads((case / f"{n}.json").read_text())
                       for n in ("interfaces", "halves"))
    return summarize(thermal, phase, read_log(case, FIT_START, END),
                     REF_ATOMS[label], history, halves)


def compare(archive, out):
    start = time.monotonic()
    branches = {"matched": matched(archive, out)}
    branches.update({label: archived(archive, label) for label in REF_ATOMS})
    temps = {label: np.array([w["mean_K"] for w in sample["windows"]])
             for label, sample in branches.items()}
    before = temps["thin"] - temps["thick"]
    after = temps["matched"] - temps["thick"]
    temperatures = dict(thin_minus_thick_K=before.tolist(),
                        matched_minus_thick_K=after.tolist(),
                        matched_minus_thin_K=(temps["matched"]-temps["thin"]).tolist(),
                        absolute_gap_reduction_K=(abs(before)-abs(after)).tolist())
    write_json(out / "summary.json", dict(
        branches=branches, windows_ps=WINDOWS, temperature_differences=temperatures,
        integration=json.loads((out / "elapsed.json").read_text()),
        analysis_s=time.monotonic()-start,
    ))
    print("Original, matched and reduced temperature gaps:", temperatures, flush=True)


if __name__ == "__main__":
    compare(*(Path(arg).resolve() for arg in sys.argv[1:]))
