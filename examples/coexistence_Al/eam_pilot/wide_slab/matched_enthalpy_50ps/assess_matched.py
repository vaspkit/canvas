"""Gate the 25 ps checkpoint and compare matched-age Al coexistence runs."""

import argparse
from itertools import islice
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np

from canvas.md.ordering import compute_crystallinity

from run_matched import ATOMS, FINAL_STEP, MID_STEP, SCALE, THICK, THIN
from run_stage import sha, thermo_line, write_json

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "independent_930k"))
import assess_930k as baseline

WINDOWS = ((0, 25), (25, 50))


def load_segment(case, start, stop, atoms):
    with patch.object(baseline, "ATOMS", atoms):
        return baseline.read_segment(case, start, stop)


def raw_log(case):
    rows = [line.split() for line in (case / "nph.log").read_text().splitlines()]
    return np.array([r for r in rows if len(r) == 11 and r[0].isdigit()])


def track(trajectory, labels, stop):
    _, steps, cells, frames = trajectory
    with patch("canvas.coexistence.analysis.compute_crystallinity",
               return_value={"solid_like": labels}):
        return baseline.measure_velocity(steps * 2., frames[:, :, :3], cells,
                                         baseline.CUTOFF, [0, stop],
                                         baseline.BINS, baseline.LEVEL)


def gate(root, archive):
    start = time.monotonic()
    case = root / "0-25ps"
    trajectory = load_segment(case, 0, MID_STEP, ATOMS)
    thermal, steps, cells, frames = trajectory
    old_dump = archive / THIN / "0-50ps/nph.dump"
    old_digest = json.loads((archive / THIN / "checksums.json").read_text())
    assert sha(old_dump) == old_digest["0-50ps/nph.dump"]
    with old_dump.open() as stream:
        old = list(islice(stream, ATOMS + 9))
    assert int(old[1]) == 0
    box = np.diff(np.loadtxt(old[5:8])).ravel()
    np.testing.assert_array_equal(box, np.diag(cells[0]))
    original = np.loadtxt(old[9:])
    np.testing.assert_array_equal(original[:, 0], np.arange(1, ATOMS+1))
    dx = original[:, 1:4] - frames[0, :, :3]
    max_periodic_dx = float(np.max(np.abs(dx - np.rint(dx / box) * box)))
    assert max_periodic_dx < 1e-11
    np.testing.assert_allclose(frames[0, :, 3:6], original[:, 4:7] * SCALE,
                               atol=1e-12, rtol=1e-12)
    np.testing.assert_array_equal(frames[0, :, 6], original[:, 7])
    history = track(trajectory, frames[:, :, 6] >= 7, 25)
    phase = baseline.phase_profile(steps, cells, frames)
    stats = baseline.window_stats(thermal, phase, 0, 25)
    range_mev = np.ptp(thermal[:, 2]) * 1000 / ATOMS
    limits = baseline.LIMITS
    pressure_ok = max(map(abs, stats["mean_pressure_GPa"])) <= limits[
        "pressure_tolerance_gpa"
    ]
    assert thermo_line(case / "final.verify.log", MID_STEP) == thermo_line(
        case / "nph.log", MID_STEP
    )
    kinetic_error = baseline.check_temperature(frames[:, :, 3:6] / 1000,
                                               thermal[::2, 1])
    baseline.write_tables(case, thermal, phase)
    write_json(root / "checkpoint-25ps.json", dict(
        accepted=bool(phase[:, 2].all() and history["valid_frames"] == len(phase)
                       and pressure_ok and range_mev <= limits["span_mev_atom"]),
        sampled_frames=len(phase), visible_frames=int(phase[:, 2].sum()),
        tracked_frames=history["valid_frames"], tracking_stop_reason=history["stop_reason"],
        energy_span_meV_atom=range_mev, window=stats,
        periodic_release_position_difference_A=max_periodic_dx,
        max_release_velocity_difference_from_scaled_A_ps=float(np.max(np.abs(
            frames[0, :, 3:6] - original[:, 4:7] * SCALE))),
        max_kinetic_temperature_error_K=kinetic_error,
        restart_sha256=sha(case / "final.restart"),
        analysis_s=time.monotonic()-start,
    ))


def describe(root, name, trajectory, atoms, rows, checked_order=None):
    thermal, steps, cells, frames = trajectory
    labels = frames[:, :, 6] >= 7
    if checked_order is not None:
        np.testing.assert_array_equal(checked_order["solid_bonds"], frames[:, :, 6])
    history = track(trajectory, labels, 50)
    displacement = history.get("displacement_angstrom", [])
    time = history["time_ps"][:len(displacement)]
    fits = [baseline.fit_interface_displacement(time, displacement, w) for w in WINDOWS]
    phase = baseline.phase_profile(steps, cells, frames)

    windows = []
    rows = rows.astype(float)
    np.testing.assert_array_equal(rows[:, 0] * .002, thermal[:, 0])
    for lo, hi in WINDOWS:
        with patch.object(baseline, "ATOMS", atoms):
            stat = baseline.window_stats(thermal, phase, lo, hi)
        t = (thermal[:, 0] > lo) & (thermal[:, 0] <= hi)
        stat["H_meV_atom"] = rows[t, 3].mean() * 1000 / atoms
        stat["extended_H_meV_atom"] = rows[t, 10].mean() * 1000 / atoms
        windows.append(stat)

    folder = root / name
    folder.mkdir()
    baseline.write_tables(folder, thermal, phase)
    write_json(folder / "interfaces.json", history)
    write_json(folder / "windows.json", fits)
    keys = ("stationarity_status", "stationarity_reason",
            "interface_velocities_m_s", "interface_velocity_ci_m_s", "velocity_m_s")
    return dict(
        atoms=atoms, windows=windows, visible_frames=int(phase[:, 2].sum()),
        tracked_frames=history["valid_frames"], total_frames=len(phase),
        release_H_meV_atom=rows[0, 3] * 1000 / atoms,
        release_extended_H_meV_atom=rows[0, 10] * 1000 / atoms,
        extended_H_span_meV_atom=np.ptp(rows[:, 10]) * 1000 / atoms,
        full_fit={k: history.get(k) for k in keys},
        window_fits=[{k: fit.get(k) for k in keys} for fit in fits],
    )


def compare(root, archive):
    start = time.monotonic()
    first, second = (root / name for name in ("0-25ps", "25-50ps"))
    prefix = load_segment(first, 0, MID_STEP, ATOMS)
    tail = load_segment(second, MID_STEP, FINAL_STEP, ATOMS)
    trajectory, seam = baseline.join_segments(prefix, tail)
    del prefix, tail
    old, new = raw_log(first), raw_log(second)
    np.testing.assert_array_equal(old[-1], new[0])
    assert thermo_line(second / "nph.log", FINAL_STEP) == thermo_line(
        second / "final.verify.log", FINAL_STEP
    )
    rows = np.r_[old, new[1:]]
    _, _, cells, frames = trajectory
    order = compute_crystallinity(frames[:, :, :3], cells, baseline.CUTOFF)
    branches = {"matched": describe(root, "matched", trajectory, ATOMS, rows, order)}
    for label, folder, atoms in (("thin", THIN, ATOMS), ("thick", THICK, 4320)):
        source = archive / folder
        manifest = json.loads((source / "checksums.json").read_text())
        for k in ("0-50ps/nph.log", "0-50ps/nph.dump", "halves.json"):
            assert sha(source / k) == manifest[k], k
        case = source / "0-50ps"
        ref = load_segment(case, 0, FINAL_STEP, atoms)
        branches[label] = describe(root, label, ref, atoms, raw_log(case))
        cached = json.loads((source / "halves.json").read_text())[0]
        result = branches[label]["full_fit"]
        assert cached["stationarity_status"] == result["stationarity_status"]
        for k in ("interface_velocities_m_s", "interface_velocity_ci_m_s"):
            np.testing.assert_allclose(cached[k], result[k], atol=1e-10, rtol=1e-8)
    write_json(root / "summary.json", dict(
        branches=branches, windows_ps=WINDOWS, release=json.loads(
            (root / "release.json").read_text()),
        checkpoint_max_periodic_difference_A=seam,
        compared_order_counts=order["solid_bonds"].size,
        analysis_s=time.monotonic()-start,
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("archive", type=Path)
    parser.add_argument("stage", choices=("gate", "compare"))
    args = parser.parse_args()
    (gate if args.stage == "gate" else compare)(args.output.resolve(),
                                               args.archive.resolve())
