"""Check the thicker 930 K slab and compare it with the thin-slab archive."""

import argparse
import json
from pathlib import Path
import re
import sys
import time
from unittest.mock import patch

import numpy as np

from canvas.coexistence.analysis import _crossings, measure_velocity
from canvas.md.ordering import compute_crystallinity

from run_stage import sha, thermo_line, write_json

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "independent_930k"))
import assess_930k as baseline

ATOMS = 4320
BASELINE_ATOMS = 2880
BINS_MATCHED_WIDTH = 72


def release_geometry(edges, lx, lz):
    """Measure physical layer lengths from the two periodic profile crossings."""
    fraction = float((edges[1] - edges[0]) % 1) if edges is not None else None
    return dict(
        lateral_length_A=lx, normal_length_A=lz, solid_thickness_fraction=fraction,
        solid_thickness_A=None if fraction is None else lz * fraction,
        liquid_thickness_A=None if fraction is None else lz * (1 - fraction),
    )


def pins(case):
    match = re.search(r"(?m)^\s*(\d+) atoms in group solid\s*$",
                      (case / "prepare.log").read_text())
    if match is None:
        raise ValueError(f"Could not verify the pinned atom count in {case}")
    return int(match[1])


def check_release(root, thin):
    """Match both released layer lengths to within one FCC (001) plane."""
    release = root / "release-check"
    steps, cells, frames = baseline.read_dump(release / "nph.dump")
    np.testing.assert_array_equal(steps, [0])
    assert frames.shape == (1, ATOMS, 7)
    thick_row = thermo_line(release / "release.log", 0)
    thin_row = thermo_line(thin / "0-50ps/nph.log", 0)
    assert thick_row[8] == thin_row[8] and abs(float(thick_row[1]) - 930) < .01
    lx, ly, lz = np.diag(cells[0])
    np.testing.assert_allclose([lx, ly], float(thin_row[8]), atol=1e-9, rtol=0)
    edges, _ = _crossings(frames[0, :, 2] / lz % 1, frames[0, :, 6] >= 7,
                          baseline.BINS, baseline.LEVEL)
    reference = json.loads((thin / "interfaces.json").read_text())
    thin_geometry = release_geometry(reference["interface_fractional"][0],
                                     float(thin_row[8]), float(thin_row[9]))
    thick_geometry = release_geometry(edges, lx, lz)
    plane_spacing = lx / 12
    errors = {}
    for phase in ("solid", "liquid"):
        key = f"{phase}_thickness_A"
        actual = thick_geometry[key]
        errors[phase] = None if actual is None else actual - 1.5 * thin_geometry[key]
    result = dict(
        accepted=all(error is not None and abs(error) <= plane_spacing
                     for error in errors.values()),
        target_scale=1.5, plane_spacing_A=plane_spacing,
        phase_length_offset_from_target_A=errors,
        thick=thick_geometry, thin=thin_geometry,
        thick_pinned_atoms=pins(root), thin_pinned_atoms=pins(thin),
        parent_sha256=sha(root / "parent.data"),
    )
    write_json(root / "release-geometry.json", result)
    print(json.dumps(result, indent=2), flush=True)


def checkpoint(root, thin):
    """Authorize the 50 ps restart using the same health checks as before."""
    start = time.monotonic()
    case = root / "0-50ps"
    with patch.object(baseline, "ATOMS", ATOMS):
        thermal, steps, cells, frames = baseline.read_segment(case, 0, 25000)
        phase = baseline.phase_profile(steps, cells, frames)
        stats = baseline.window_stats(thermal, phase, 0, 50)
    initial = thermo_line(case / "nph.log", 0)
    thin_initial = thermo_line(thin / "0-50ps/nph.log", 0)
    assert initial[8] == thin_initial[8]
    assert abs(thermal[0, 1] - 930) < .01
    np.testing.assert_allclose(cells[0, 1, 1], float(thin_initial[8]),
                               atol=1e-9, rtol=0)
    assert thermo_line(case / "nph.log", 25000) == thermo_line(
        case / "final.verify.log", 25000
    )
    kinetic_error = baseline.check_temperature(frames[:, :, 3:6] / 1000,
                                               thermal[::2, 1])
    root_run = json.loads((root / "run-manifest.json").read_text())
    thin_run = json.loads((thin / "run-manifest.json").read_text())
    for key in ("executable_sha256", "potential_sha256", "preparation_seeds"):
        assert root_run[key] == thin_run[key], key
    height = cells[0, 2, 2]
    solid = frames[0, :, 6] >= 7
    edges, _ = _crossings(frames[0, :, 2] / height % 1, solid,
                          baseline.BINS, baseline.LEVEL)
    release = json.loads((root / "release-geometry.json").read_text())
    assert release["accepted"]
    assert initial == thermo_line(root / "release-check/release.log", 0)
    span = np.ptp(thermal[:, 2]) * 1000 / ATOMS
    visible = phase[:, 2].astype(bool)
    pressure_ok = (
        max(abs(p) for p in stats["mean_pressure_GPa"])
        <= baseline.LIMITS["pressure_tolerance_gpa"]
    )
    result = {
        "continue": bool(visible.all() and pressure_ok
                         and span <= baseline.LIMITS["span_mev_atom"]),
        "sampled_frames": len(visible),
        "phase_visible_frames": int(visible.sum()),
        "unresolved_ps": phase[~visible, 0].tolist(),
        "extended_energy_span_meV_atom": span,
        "pressure_within_limit": bool(pressure_ok),
        "first_window": stats,
        "release_temperature_K": thermal[0, 1],
        "release_solid_fraction": phase[0, 1],
        "checkpoint_solid_fraction": phase[-1, 1],
        "release_geometry": release_geometry(edges, cells[0, 0, 0], height),
        "reference_release_geometry": release["thin"],
        "pinned_fraction": pins(root) / ATOMS,
        "reference_pinned_fraction": pins(thin) / BASELINE_ATOMS,
        "kinetic_max_error_K": kinetic_error,
        "restart_sha256": sha(case / "final.restart"),
        "analysis_s": time.monotonic() - start,
        "limits": baseline.LIMITS,
    }
    baseline.write_tables(case, thermal, phase)
    write_json(root / "checkpoint-50ps.json", result)
    print(json.dumps(result, indent=2), flush=True)


def thickness_table(root, label, time_ps, heights, interface):
    """Record the thickness of each phase between the tracked crossings."""
    count = interface["valid_frames"]
    edges = np.asarray(interface["interface_fractional"]).reshape(-1, 2)
    fraction = np.mod(edges[:, 1] - edges[:, 0], 1)
    solid = heights[:count] * fraction
    liquid = heights[:count] - solid
    np.savetxt(root / f"thickness_{label}.dat",
               np.c_[time_ps[:count], heights[:count], fraction, solid, liquid],
               header="time_ps Lz_A solid_layer_fraction solid_layer_A liquid_layer_A")
    windows = []
    for low, high in baseline.WINDOWS:
        use = (time_ps[:count] > low) & (time_ps[:count] <= high)
        windows.append(dict(
            window_ps=[low, high], frames=int(use.sum()),
            mean_solid_A=float(solid[use].mean()) if use.any() else None,
            mean_liquid_A=float(liquid[use].mean()) if use.any() else None,
        ))
    return windows


def archived_heights(thin):
    """Read the thin reference cell heights at the archived dump cadence."""
    result = {}
    for segment in ("0-50ps", "50-100ps"):
        for line in (thin / segment / "nph.log").read_text().splitlines():
            row = line.split()
            if len(row) == 11 and row[0].isdigit() and int(row[0]) % 100 == 0:
                step, height = int(row[0]), float(row[9])
                assert step not in result or height == result[step]
                result[step] = height
    assert list(result) == list(range(0, 50001, 100))
    return np.array(list(result.values()))


def compare(root, thin):
    """Apply the archived velocity analysis to the thicker slab."""
    start = time.monotonic()
    with patch.object(baseline, "ATOMS", ATOMS):
        first = baseline.read_segment(root / "0-50ps", 0, 25000)
        second = baseline.read_segment(root / "50-100ps", 25000, 50000)
        trajectory, seam = baseline.join_segments(first, second)
    del first, second
    thermal, steps, cells, frames = trajectory
    np.testing.assert_array_equal(steps, np.arange(0, 50001, 100))
    labels = compute_crystallinity(frames[:, :, :3], cells, baseline.CUTOFF)
    np.testing.assert_array_equal(labels["solid_bonds"], frames[:, :, 6])
    with patch.object(baseline, "ATOMS", ATOMS):
        thick, _ = baseline.describe(trajectory, labels["solid_like"], root,
                                     sha(root / "parent.data"))

    thin_info = json.loads((thin / "summary.json").read_text())["new_930K"]
    assert thin_info["preparation_id"] == sha(thin / "parent.data")
    thin_fit = json.loads((thin / "interfaces.json").read_text())
    thick_fit = json.loads((root / "interfaces.json").read_text())
    time_ps = steps * .002
    np.testing.assert_allclose(thin_fit["time_ps"], time_ps, atol=1e-10, rtol=0)
    heights = archived_heights(thin)
    thin_windows = thickness_table(root, "thin", time_ps, heights, thin_fit)
    thick_windows = thickness_table(root, "thick", time_ps, cells[:, 2, 2], thick_fit)

    # Diagnose the changed physical bin width with the same cached q6 labels.
    with patch("canvas.coexistence.analysis.compute_crystallinity",
               return_value=labels):
        matched_width = measure_velocity(
            steps * 2., frames[:, :, :3], cells, baseline.CUTOFF,
            [0, 100], BINS_MATCHED_WIDTH, baseline.LEVEL,
        )
    write_json(root / "interfaces_72_bins.json", matched_width)

    error = baseline.check_temperature(frames[:, :, 3:6] / 1000, thermal[::2, 1])
    differences = np.asarray(thick["blocks_K"]) - thin_info["blocks_K"]
    write_json(root / "summary.json", dict(
        thick_930K=thick, reference_thin_930K=thin_info,
        thickness_windows=dict(thin=thin_windows, thick=thick_windows),
        window_temperature_differences_K=differences.tolist(),
        reference=str(thin),
        restart_position_max_difference_A=seam,
        kinetic_temperature_max_error_K=error,
        checked_local_order_counts=labels["solid_bonds"].size,
        bin_width_diagnostic_status=matched_width["stationarity_status"],
        new_md_steps=dict(preparation=4500, production=50000),
        analysis_s=time.monotonic() - start,
    ))
    print(f"All {labels['solid_bonds'].size} ordered-bond counts agree.", flush=True)
    print(f"Thick minus thin window temperatures: {differences} K", flush=True)
    print(f"Stationarity at 48 and 72 bins: {thick['stationarity_status']}, "
          f"{matched_width['stationarity_status']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("thin_reference", type=Path)
    parser.add_argument("stage", choices=("release", "gate", "compare"))
    args = parser.parse_args()
    run = {"release": check_release, "gate": checkpoint,
           "compare": compare}[args.stage]
    run(args.output.resolve(), args.thin_reference.resolve())
