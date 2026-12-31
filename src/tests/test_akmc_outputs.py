"""AKMC exact residence weights, labeled exports and artist-based replay."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from canvas.akmc import AKMCPlotter, AKMCResult
from canvas.akmc.transport import analyze_transport
from canvas.core.structure import Structure
from canvas.io.extxyz import read_frames
from canvas.io.plot_data import read_plot_archive
from canvas.io.replot import render_request


def _result(count=3):
    structure = Structure(
        [[3, 0, 0], [1, 4, 0], [0, 0, 20]], ["Li", "Li", "N"],
        [[0, 0, 0], [0.5, 0, 0], [0.1, 0.2, 0.5]], pbc=[True, True, False],
        fixed_atoms=[False, False, True], backend="native",
    )
    jumps = np.array([
        [[1.5, 0, 0], [-1.5, 0, 0], [0, 0, 0]],
        [[3, 0, 0], [1, 4, 0], [0, 0, 0]],
        [[0, 0, 0], [-3, 0, 0], [0, 0, 0]],
    ])
    times = 1e-13 * np.array([0., 1., 4., 6.])
    states = ["s0", "s1", "s1", "s1"]
    events = [
        dict(
            step=i, source=states[i - 1], target=states[i], channel=f"c{i}",
            time_s=times[i], waiting_time_s=times[i] - times[i - 1],
            catalog_version=i, displacement=jumps[i - 1].tolist(),
            vacancy_displacement=(-jumps[i - 1].sum(axis=0)).tolist(),
            barrier_ev=.1 * i, reverse_barrier_ev=.1 * i - (.02 if i == 1 else 0.),
            rate=1.e12 / i, total_rate=1.e12, prefactor_hz=2.e13,
        )
        for i in range(1, count + 1)
    ]
    report = dict(
        time_s=1.e-12 if count else 0., status="max_time" if count else "paused",
        atom_ids=[42, 7, 99], initial_state="s0", temperature_k=500.,
        active=structure.selective_mask.tolist(), lags_s=[1.e-13, 3.e-13, 4.e-13],
    )
    history = [dict(attempt=1, unique=1, total_rate=1.e12)] if count else []
    catalog = dict(
        version=count, channels={e["channel"]: e for e in events},
        states=dict(s0=dict(energy_eV=-1., history=history),
                    s1=dict(energy_eV=-.98, history=[])),
    )
    final = structure.copy()
    final.cartesian_coords = structure.cartesian_coords + jumps[:count].sum(axis=0)
    return AKMCResult(structure, final, catalog, events, report)


def _overlap(tau):
    """Independent origin integral via every pair of piecewise-constant dwells."""
    bounds = [0., 1., 4., 6., 10.]
    offsets = np.array([
        [[0, 0, 0], [0, 0, 0]],
        [[1.5, 0, 0], [-1.5, 0, 0]],
        [[4.5, 0, 0], [-.5, 4, 0]],
        [[4.5, 0, 0], [-3.5, 4, 0]],
    ])
    out = np.zeros((3, 3, 3))
    for i, x in enumerate(offsets):
        for j, y in enumerate(offsets):
            start = max(bounds[i], bounds[j] - tau)
            stop = min(bounds[i + 1], bounds[j + 1] - tau)
            dx = y - x
            collective = np.outer(dx.sum(axis=0), dx.sum(axis=0))
            reference = np.array([dx.T @ dx / 2, collective / 2, collective])
            out += max(0., stop - start) / (10 - tau) * reference
    return out


class AKMCOutputTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(folder.name)
        self.tmp_path = Path(folder.name)
        home = patch.dict(os.environ, HOME=folder.name)
        home.start()
        self.addCleanup(home.stop)

    def test_collective_transport_includes_censored_residence(self):
        result = _result()
        data = result.transport
        assert data["status"] == "insufficient_sampling"
        assert data["diffusivity_m2_s"] == {}
        assert data["active_atoms"] == 2
        for i, tau in enumerate((1., 3., 4.)):
            actual = [
                data["moments_A2"][k][i] for k in ("tracer", "collective", "vacancy")
            ]
            np.testing.assert_allclose(actual, _overlap(tau), atol=1e-10, rtol=1e-10)
        for event in result.events:
            del event["vacancy_displacement"]
        without = analyze_transport(result.initial_structure, result.events, 1e-12)
        assert "vacancy" not in without["moments_A2"]
        result.events[-1]["time_s"] = result.events[-2]["time_s"]
        with self.assertRaisesRegex(ValueError, "increasing event times"):
            analyze_transport(result.initial_structure, result.events, 1e-12)

    def test_censored_exports_keep_ids_and_unwrapped_images(self):
        result = _result()
        paths = result.save(self.tmp_path)
        arrays = list(read_frames(paths["trajectory"]))
        assert len(arrays) == result.steps + 1 == 4
        assert [f["info"]["state"] for f in arrays] == ["s0", "s1", "s1", "s1"]
        np.testing.assert_allclose(
            [float(f["info"]["time_s"]) for f in arrays], [0, 1e-13, 4e-13, 6e-13],
            atol=1e-30, rtol=1e-13,
        )
        for i, frame in enumerate(arrays):
            assert frame["properties"]["id"].tolist() == [42, 7, 99]
            assert frame["pbc"] == (True, True, False)
            np.testing.assert_array_equal(
                frame["properties"]["selective_mask"], result.active
            )
            np.testing.assert_allclose(
                frame["positions"] - result.initial_structure.cartesian_coords,
                result.displacements[i], atol=1e-10,
            )
            np.testing.assert_allclose(
                frame["properties"]["akmc_displacement"],
                result.displacements[i], atol=1e-10,
            )
        np.testing.assert_allclose(
            arrays[-1]["positions"], [[4.5, 0, 0], [-2, 4, 0], [.5, .8, 10]], atol=1e-10
        )
        report = json.loads(Path(paths["report"]).read_text())
        assert report["transport"]["status"] == "insufficient_sampling"
        np.testing.assert_allclose(
            list(report["state_residence_s"].values()), [1e-13, 9e-13],
            rtol=1e-13, atol=1e-30,
        )
        assert json.loads(Path(paths["catalog"]).read_text())["version"] == 3
        rows = Path(paths["events"]).read_text().splitlines()[1:]
        assert [r.split()[4] for r in rows] == ["1", "2", "3"]

    def test_paused_and_short_histories(self):
        empty = _result(0)
        assert len(list(read_frames(empty.save()["trajectory"]))) == 1
        plots = empty.plot()
        assert not plots["saved"] and len(plots["skipped"]) == 14
        short = _result()
        beyond = analyze_transport(
            short.initial_structure, short.events, short.time_s,
            lags_s=[1.e-13, 2.e-13, 1.e-12],
        )
        assert not beyond["moments_A2"] and not beyond["diffusivity_m2_s"]
        assert beyond["status"] == "insufficient_sampling"

    def test_project_plot_settings(self):
        Path(".vaspkit").write_text("line_widths = [1.0]")
        assert AKMCPlotter(_result()).plot_config["line_widths"] == [1.]
        for filename, text in [
            ("plot.in", "line_widths = [2.0]"), ("PLOT.in", "line_widths = [2.0]"),
            ("plot.json", '{"line_widths":[2.0]}'),
        ]:
            with self.subTest(filename=filename):
                Path(filename).write_text(text)
                assert AKMCPlotter(_result()).plot_config["line_widths"] == [2.]
                Path(filename).unlink()

    def test_plot_archives_and_replay_do_not_mutate_inputs(self):
        result = _result()
        checkpoint = self.tmp_path / "checkpoint.json"
        checkpoint.write_bytes(b'{"committed_step":3}')
        paths = result.save()
        before = {p: Path(p).read_bytes() for p in [*paths.values(), checkpoint]}
        custom = self.tmp_path / "explicit.in"
        custom.write_text("figure_format = svg\nline_widths = [4]\n")
        (self.tmp_path / "plot.json").write_text('{"figure_format":"pdf"}')
        records = result.plot_all(
            plot_config_file=custom, line_widths=[3.25], export_plot_data=True,
        )
        assert len(records["saved"]) == 13
        assert list(records["skipped"]) == ["diffusion_tensor"]
        for key, path in records["saved"].items():
            assert path.endswith(".svg") and Path(path).stat().st_size > 1000
            scene, _ = read_plot_archive(f"{path}.plot.json")
            assert len(scene["axes"]) == 1
            assert scene["axes"][0]["property"] == key
        original = Path(records["saved"]["energy_time"] + ".plot.json")
        scene, payload = read_plot_archive(original)
        axis = scene["axes"][0]
        line = axis["artists"][0]
        assert line["linewidth"] == 3.25 and line["drawstyle"] == "steps-post"
        assert axis["xlabel"] == "Physical time (s)" and axis["ylabel"] == "Energy (eV)"
        with np.load(payload, allow_pickle=False) as archive:
            x, y = (archive[k] for k in line["coordinates"])
            np.testing.assert_allclose(x, [0, 1e-13, 4e-13, 6e-13, 1e-12], atol=1e-30)
            np.testing.assert_allclose(y, [-1, -.98, -.98, -.98, -.98], atol=1e-10)
        before.update({p: p.read_bytes() for p in (original, payload)})
        render_request({
            "plot_request_version": 1, "plot_data": str(original),
            "plot_output": "replay.pdf",
        })
        assert Path("replay.pdf").read_bytes().startswith(b"%PDF")
        result.save(self.tmp_path / "after")
        for name in paths.values():
            assert (self.tmp_path / "after" / name).read_bytes() == before[name]
        assert all(Path(p).read_bytes() == old for p, old in before.items())

if __name__ == "__main__":
    unittest.main()
