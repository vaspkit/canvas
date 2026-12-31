"""Check restart continuity and compare the two 50 ps NPH windows."""

from collections import deque
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np

from canvas.coexistence.analysis import (
    fit_interface_displacement,
    measure_velocity,
)
from canvas.md.ordering import compute_crystallinity

from run_200ps import BRANCHES, FIRST_STEP, LAST_STEP, thermo_line

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from assess import check_temperature, interface_counts, read_dump, save

WINDOWS = ((100, 150), (150, 200))
ATOMS = 2880


def check_restart(parent, case, log, cells, frames):
    """Verify the NPH fix and compare the shared frame modulo periodicity."""
    assert "All restart file global fix info was re-assigned" in log
    assert "fix style: nph, fix ID: coexist" in log
    for filename, source, step in (
        ("start.verify.log", parent, FIRST_STEP),
        ("final.verify.log", case, LAST_STEP),
    ):
        assert thermo_line(case / filename, step) == thermo_line(
            source / "nph.log", step
        )
    with (parent / "nph.dump").open() as stream:
        end = list(deque(stream, maxlen=ATOMS + 9))
    assert int(end[1]) == FIRST_STEP
    bounds = np.loadtxt(end[5:8])
    length = bounds[:, 1] - bounds[:, 0]
    previous = np.loadtxt(end[9:])
    np.testing.assert_array_equal(previous[:, 0], np.arange(1, ATOMS + 1))
    np.testing.assert_array_equal(previous[:, 4:], frames[0, :, 3:])
    np.testing.assert_array_equal(length, np.diag(cells[0]))
    dx = previous[:, 1:4] - frames[0, :, :3]
    mismatch = np.abs(dx - np.rint(dx / length) * length).max()
    assert mismatch < 1e-11
    return mismatch


def fit_interfaces(steps, cells, frames):
    """Cross-check every local bond count with CANVAS and use its own fit."""
    xyz = frames[:, :, :3]
    order = compute_crystallinity(xyz, cells, 3.6)
    np.testing.assert_array_equal(order["solid_bonds"], frames[:, :, 6])
    # Supply the validated result to avoid calculating q6 twice in CANVAS.
    with patch("canvas.coexistence.analysis.compute_crystallinity",
               return_value=order):
        history = measure_velocity(steps * 2., xyz, cells, 3.6,
                                   [100, 200], 48, .5)
    displacement = history.get("displacement_angstrom", [])
    time_ps = history["time_ps"][:len(displacement)]
    halves = [
        fit_interface_displacement(time_ps, displacement, window)
        for window in WINDOWS
    ]
    return history, halves


def inspect(parent, case):
    """Compare one branch with its parent and save merged diagnostic tables."""
    steps, cells, frames = read_dump(case / "nph.dump")
    log = (case / "nph.log").read_text()
    rows = [line.split() for line in log.splitlines()]
    thermo = np.array([r for r in rows if len(r) == 11 and r[0].isdigit()],
                      dtype=float)
    np.testing.assert_array_equal(thermo[:, 0],
                                  np.arange(FIRST_STEP, LAST_STEP + 1, 50))
    np.testing.assert_array_equal(steps, thermo[::2, 0])
    assert frames.shape == (501, ATOMS, 7)
    np.testing.assert_allclose(cells[:, 2, 2], thermo[::2, 9],
                               rtol=0, atol=1e-9)
    restart_error = check_restart(parent, case, log, cells, frames)
    kinetic_error = check_temperature(frames[:, :, 3:6] / 1000,
                                      thermo[::2, 1])
    thermal = np.c_[thermo[:, 0] * .002, thermo[:, 1], thermo[:, 10],
                    thermo[:, 5:8] * 1e-4]
    phase = interface_counts(frames, cells, frames[:, :, 6])
    phase[:, 0] = steps * .002
    old_thermal = np.loadtxt(parent / "thermal.dat")
    old_phase = np.loadtxt(parent / "phase.dat")
    np.testing.assert_array_equal(old_thermal[-1], thermal[0])
    np.testing.assert_array_equal(old_phase[-1], phase[0])
    all_thermal = np.vstack((old_thermal, thermal[1:]))
    all_phase = np.vstack((old_phase, phase[1:]))
    np.testing.assert_allclose(all_thermal[:, 0], np.arange(2001) * .1)
    np.testing.assert_allclose(all_phase[:, 0], np.arange(1001) * .2)
    np.savetxt(case / "thermal.dat", all_thermal,
               header="time_ps T_K E_ext_eV Pxx_GPa Pyy_GPa Pzz_GPa")
    np.savetxt(case / "phase.dat", all_phase,
               header="time_ps solid_fraction two_interfaces")
    history, halves = fit_interfaces(steps, cells, frames)
    np.testing.assert_array_equal(history["solid_fraction"], phase[:, 1])
    save(case / "interfaces.json", history)
    save(case / "halves.json", halves)

    results = []
    for lo, hi in WINDOWS:
        t = thermal[(thermal[:, 0] > lo) & (thermal[:, 0] <= hi)]
        p = phase[(phase[:, 0] > lo) & (phase[:, 0] <= hi)]
        assert len(t) == 500 and len(p) == 250
        results.append(dict(
            window_ps=[lo, hi], mean_K=t[:, 1].mean(),
            mean_solid_fraction=p[:, 1].mean(),
            mean_pressure_GPa=t[:, 3:].mean(0).tolist(),
            mean_extended_energy_eV=t[:, 2].mean(),
            energy_span_meV_atom=np.ptp(t[:, 2]) * 1000 / ATOMS,
            visible_frames=int(p[:, 2].sum()), frames=len(p),
        ))
    lost = all_phase[all_phase[:, 2] == 0, 0]
    energy_means = [w["mean_extended_energy_eV"] for w in results]
    energy_shift = (energy_means[1] - energy_means[0]) * 1000 / ATOMS
    temperature_5ps = all_thermal[1:, 1].reshape(-1, 50).mean(1)
    result = dict(
        windows=results,
        historical_tail_K=old_thermal[old_thermal[:, 0] > 50, 1].mean(),
        continuation_mean_K=thermal[1:, 1].mean(),
        energy_span_meV_atom=np.ptp(thermal[:, 2]) * 1000 / ATOMS,
        window_energy_shift_meV_atom=energy_shift,
        full_energy_span_meV_atom=np.ptp(all_thermal[:, 2]) * 1000 / ATOMS,
        first_unresolved_ps=float(lost[0]) if len(lost) else None,
        restart_max_dx_A=restart_error, kinetic_max_error_K=kinetic_error,
        full_visible_frames=int(all_phase[:, 2].sum()), full_frames=len(all_phase),
        tracked_frames=history["valid_frames"], saved_frames=len(phase),
        local_bond_checks=frames[:, :, 6].size,
        stationarity_status=history["stationarity_status"],
        stationarity_reason=history["stationarity_reason"],
        interface_velocities_m_s=history.get("interface_velocities_m_s"),
        interface_velocity_ci_m_s=history.get("interface_velocity_ci_m_s"),
        velocity_for_melting_m_s=history["velocity_m_s"],
        window_stationarity=[h["stationarity_status"] for h in halves],
        temperature_blocks_5ps_K=temperature_5ps.tolist(),
    )
    save(case / "checks.json", result)
    print(f"{case.name}: {result['stationarity_status']}, "
          f"{result['tracked_frames']}/{result['saved_frames']} tracked frames",
          flush=True)
    return result


def main(parent, root):
    start = time.monotonic()
    sources = [parent / branch for branch in BRANCHES]
    cases = [root / branch for branch in BRANCHES]
    with ProcessPoolExecutor(max_workers=len(cases)) as executor:
        rows = dict(zip(BRANCHES, executor.map(inspect, sources, cases),
                        strict=True))
    temperature = np.array([[branch["historical_tail_K"]]
                            + [w["mean_K"] for w in branch["windows"]]
                            for branch in rows.values()])
    fit_status = ("all_velocity_estimates_available"
                  if all(v["velocity_for_melting_m_s"] is not None
                         for v in rows.values()) else "velocity_not_resolved")
    save(root / "summary.json", dict(
        steps_per_branch=LAST_STEP - FIRST_STEP, branches=rows,
        mean_windows_ps=[[50, 100], *WINDOWS],
        branch_temperature_spreads_K=np.ptp(temperature, axis=0).tolist(),
        analysis_wall_seconds=time.monotonic() - start,
        interface_fit_status=fit_status,
        integration=json.loads((root / "elapsed.json").read_text()),
    ))


if __name__ == "__main__":
    main(*(Path(arg).resolve() for arg in sys.argv[1:]))
