"""Gate the checkpoint and compare two 930 K runs with the original fit."""

import argparse
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np

from canvas.coexistence.analysis import (
    fit_interface_displacement,
    measure_velocity,
    screen_plateaus,
)
from canvas.coexistence.schema import COEXISTENCE_SPECS
from canvas.md.ordering import compute_crystallinity

from run_stage import sha, thermo_line, write_json

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from assess import check_temperature, interface_counts, read_dump

ATOMS = 2880
CUTOFF = 3.6
BINS = 48
LEVEL = .5
WINDOWS = ((0, 50), (50, 100))
DEFAULTS = {spec.name: spec.default for spec in COEXISTENCE_SPECS}
LIMITS = dict(
    width_k=DEFAULTS["target_width_k"],
    pressure_tolerance_gpa=DEFAULTS["fit_pressure_tolerance_gpa"],
    span_mev_atom=DEFAULTS["nph_span_mev_atom"],
)


def read_segment(case, start, stop):
    """Load uniform thermodynamic and crystallinity samples."""
    lines = [line.split() for line in (case / "nph.log").read_text().splitlines()]
    log = np.array([r for r in lines if len(r) == 11 and r[0].isdigit()],
                   dtype=float)
    np.testing.assert_array_equal(log[:, 0], np.arange(start, stop + 1, 50))
    steps, cells, frames = read_dump(case / "nph.dump")
    np.testing.assert_array_equal(steps, log[::2, 0])
    assert frames.shape == (len(steps), ATOMS, 7)
    assert np.isfinite(log).all() and np.isfinite(frames).all()
    np.testing.assert_allclose(cells[:, 2, 2], log[::2, 9],
                               rtol=0, atol=1e-9)
    np.testing.assert_allclose(cells[:, 0, 0], log[::2, 8],
                               rtol=0, atol=1e-9)
    np.testing.assert_array_equal(cells[:, :2, :2],
                                  np.broadcast_to(cells[0, :2, :2],
                                                  (len(steps), 2, 2)))
    thermal = np.c_[log[:, 0] * .002, log[:, 1], log[:, 10], log[:, 5:8] * 1e-4]
    return thermal, steps, cells, frames


def phase_profile(steps, cells, frames):
    """Apply the archived 48-bin phase visibility criterion."""
    phase = interface_counts(frames, cells, frames[:, :, 6])
    phase[:, 0] = steps * .002
    return phase


def window_stats(thermal, phase, lo, hi):
    """Use left-open, right-closed statistics for both data streams."""
    t = thermal[(thermal[:, 0] > lo) & (thermal[:, 0] <= hi)]
    p = phase[(phase[:, 0] > lo) & (phase[:, 0] <= hi)]
    assert len(t) == (hi - lo) * 10 and len(p) == (hi - lo) * 5
    return dict(
        window_ps=[lo, hi], mean_K=t[:, 1].mean(),
        mean_solid_fraction=p[:, 1].mean(),
        mean_pressure_GPa=t[:, 3:].mean(0).tolist(),
        energy_span_meV_atom=np.ptp(t[:, 2]) * 1000 / ATOMS,
        visible_frames=int(p[:, 2].sum()), frames=len(p),
    )


def gate(root, archive):
    """Authorize the second 50 ps only for a continuous two-phase sample."""
    start = time.monotonic()
    case = root / "0-50ps"
    thermal, steps, cells, frames = read_segment(case, 0, 25000)
    phase = phase_profile(steps, cells, frames)
    existing = read_segment(archive / "eam-al-wide-20261212/930K", 0, 6200)
    pos_delta = frames[0, :, :3] - existing[3][0, :, :3]
    vel_delta = frames[0, :, 3:6] - existing[3][0, :, 3:6]
    old_parent = archive / "eam-al-wide-20261212/parent.data"
    source = root / "parent.data"
    assert sha(source) != sha(old_parent)
    assert np.any(pos_delta) and np.any(vel_delta)
    assert abs(thermal[0, 1] - 930) < .01
    kinetic_error = check_temperature(frames[:, :, 3:6] / 1000, thermal[::2, 1])
    assert thermo_line(case / "nph.log", 25000) == thermo_line(
        case / "final.verify.log", 25000
    )
    stats = window_stats(thermal, phase, 0, 50)
    energy_span = np.ptp(thermal[:, 2]) * 1000 / ATOMS
    on_profile = phase[:, 2].astype(bool)
    max_pressure = max(abs(p) for p in stats["mean_pressure_GPa"])
    pressure_ok = max_pressure <= LIMITS["pressure_tolerance_gpa"]
    outcome = {
        "continue": bool(on_profile.all() and pressure_ok
                         and energy_span <= LIMITS["span_mev_atom"]),
        "phase_visible_frames": int(on_profile.sum()),
        "sampled_frames": len(on_profile),
        "unresolved_ps": phase[~on_profile, 0].tolist(),
        "pressure_within_limit": bool(pressure_ok),
        "extended_energy_span_meV_atom": energy_span,
        "first_window": stats,
        "release_temperature_K": thermal[0, 1],
        "release_solid_fraction": phase[0, 1],
        "checkpoint_solid_fraction": phase[-1, 1],
        "kinetic_max_error_K": kinetic_error,
        "restart_sha256": sha(case / "final.restart"),
        "independent_parent_sha256": sha(source),
        "archive_parent_sha256": sha(old_parent),
        "first_position_difference_rms_A": np.sqrt(np.mean(pos_delta**2)),
        "first_velocity_component_difference_rms_A_ps": np.sqrt(np.mean(vel_delta**2)),
        "analysis_s": time.monotonic() - start,
        "limits": LIMITS,
    }
    write_json(root / "checkpoint-50ps.json", outcome)
    write_tables(case, thermal, phase)
    print(json.dumps(outcome, indent=2), flush=True)


def join_segments(left, right):
    """Verify a shared endpoint and concatenate without a duplicate frame."""
    lt, ls, lh, lx = left
    rt, rs, rh, rx = right
    np.testing.assert_array_equal(lt[-1], rt[0])
    np.testing.assert_array_equal(ls[-1], rs[0])
    np.testing.assert_array_equal(lh[-1], rh[0])
    np.testing.assert_array_equal(lx[-1, :, 3:], rx[0, :, 3:])
    lengths = np.diag(lh[-1])
    dx = lx[-1, :, :3] - rx[0, :, :3]
    residual = np.abs(dx - np.rint(dx / lengths) * lengths).max()
    assert residual < 1e-11
    return tuple(np.concatenate((a, b[1:])) for a, b in zip(left, right)), residual


def describe(trajectory, order, out, preparation_id):
    """Measure both interfaces and summarize the prescribed windows."""
    thermal, steps, cells, frames = trajectory
    phase = phase_profile(steps, cells, frames)
    with patch("canvas.coexistence.analysis.compute_crystallinity",
               return_value={"solid_like": order}):
        history = measure_velocity(steps * 2., frames[:, :, :3], cells, CUTOFF,
                                   [0, 100], BINS, LEVEL)
    np.testing.assert_array_equal(history["solid_fraction"], phase[:, 1])
    displacement = history.get("displacement_angstrom", [])
    times = history["time_ps"][:len(displacement)]
    halves = [fit_interface_displacement(times, displacement, window)
              for window in WINDOWS]
    lost = phase[phase[:, 2] == 0, 0]
    windows = [window_stats(thermal, phase, *window) for window in WINDOWS]
    write_tables(out, thermal, phase)
    write_json(out / "interfaces.json", history)
    write_json(out / "halves.json", halves)
    metrics = dict(
        preparation_id=preparation_id, frames=len(phase),
        resolved=int(phase[:, 2].sum()),
        first_loss_ps=lost[0] if len(lost) else None,
        blocks_K=[row["mean_K"] for row in windows],
        blocks_solid=[row["mean_solid_fraction"] for row in windows],
        tail_P_GPa=windows[1]["mean_pressure_GPa"],
        span_meV_atom=np.ptp(thermal[:, 2]) * 1000 / ATOMS,
        release_solid_fraction=phase[0, 1], windows=windows,
        tracked_frames=history["valid_frames"],
        fit_tracking_stop_reason=history["stop_reason"],
        stationarity_status=history["stationarity_status"],
        stationarity_reason=history["stationarity_reason"],
        velocity_for_melting_m_s=history["velocity_m_s"],
        velocities_m_s=history.get("interface_velocities_m_s"),
        velocity_ci_m_s=history.get("interface_velocity_ci_m_s"),
        window_stationarity=[fit["stationarity_status"] for fit in halves],
        window_stationarity_reasons=[fit["stationarity_reason"] for fit in halves],
    )
    return metrics, halves


def write_tables(out, thermal, phase):
    np.savetxt(out / "thermal.dat", thermal,
               header="time_ps T_K E_ext_eV Pxx_GPa Pyy_GPa Pzz_GPa")
    np.savetxt(out / "phase.dat", phase,
               header="time_ps solid_fraction two_interfaces")


def compare(root, archive):
    """Join only the new trajectory and replay the old 930 K reference."""
    start = time.monotonic()
    first = read_segment(root / "0-50ps", 0, 25000)
    second = read_segment(root / "50-100ps", 25000, 50000)
    new, new_seam = join_segments(first, second)
    ref_a = archive / "eam-al-wide-20261212/930K"
    ref_b = archive / "eam-al-wide-50ps-20261212/930K"
    ref_c = archive / "eam-al-wide-100ps-20261212/930K"
    prefix, old_seam_a = join_segments(read_segment(ref_a, 0, 6200),
                                       read_segment(ref_b, 6200, 25000))
    old, old_seam_b = join_segments(prefix, read_segment(ref_c, 25000, 50000))
    del first, second, prefix
    for trajectory in (new, old):
        np.testing.assert_array_equal(trajectory[1], np.arange(0, 50001, 100))
    old_phase = phase_profile(*old[1:])
    archived_phase = np.loadtxt(ref_c / "phase.dat")
    np.testing.assert_allclose(old_phase[:, 0], archived_phase[:, 0],
                               atol=1e-10, rtol=0)
    np.testing.assert_array_equal(old_phase[:, 1:], archived_phase[:, 1:])
    np.testing.assert_array_equal(old[0], np.loadtxt(ref_c / "thermal.dat"))

    gate_info = json.loads((root / "checkpoint-50ps.json").read_text())
    old_metrics, old_halves = describe(old, old[3][:, :, 6] >= 7,
                                      root / "archived-930K",
                                      gate_info["archive_parent_sha256"])
    del old
    archive_fit = json.loads((ref_c / "interfaces.json").read_text())
    for key in ("interface_velocities_m_s", "interface_velocity_ci_m_s"):
        np.testing.assert_allclose(old_halves[1][key], archive_fit[key],
                                   atol=1e-10, rtol=1e-8)
    assert old_halves[1]["stationarity_status"] == archive_fit["stationarity_status"]

    order = compute_crystallinity(new[3][:, :, :3], new[2], CUTOFF)
    np.testing.assert_array_equal(order["solid_bonds"], new[3][:, :, 6])
    new_metrics, _ = describe(new, order["solid_like"], root,
                              gate_info["independent_parent_sha256"])
    max_temp_error = check_temperature(new[3][:, :, 3:6] / 1000, new[0][::2, 1])

    plateau = screen_plateaus([new_metrics, old_metrics], **LIMITS)
    write_json(root / "summary.json", dict(
        new_930K=new_metrics, archived_930K=old_metrics,
        two_preparation_plateau_screen=plateau, plateau_limits=LIMITS,
        kinetic_temperature_max_error_K=max_temp_error,
        checked_local_order_counts=order["solid_bonds"].size,
        restart_position_max_difference_A=new_seam,
        archived_seam_position_max_differences_A=[old_seam_a, old_seam_b],
        new_md_steps=dict(preparation=4500, production=50000),
        analysis_s=time.monotonic() - start,
    ))
    print(f"All {order['solid_bonds'].size} ordered-bond counts agree.", flush=True)
    print(f"Plateau screen: {plateau}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("stage", choices=("gate", "compare"))
    args = parser.parse_args()
    root = args.output.resolve()
    benchmark = Path(__file__).resolve().parents[5] / "benchmark/coexistence"
    if args.stage == "gate":
        gate(root, benchmark)
    else:
        (root / "archived-930K").mkdir(exist_ok=True)
        compare(root, benchmark)
