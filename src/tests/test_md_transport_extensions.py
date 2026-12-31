"""Exact controls for shear integration, constrained bins and jump statistics."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from canvas.cli.requests import execute
from canvas.core.structure import Structure
from canvas.diffusion import decompose_channels, run_diffusion
from canvas.diffusion.transport import transport
from canvas.md import MDResult, TrajectoryAnalyzer
from canvas.md.green_kubo import shear_viscosity


class TransportExtensions(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "source.xyz"

    def test_concat_check(self):
        first = self.root / "first.xyz"
        header = "1\nProperties=species:S:1:pos:R:3:id:I:1 Time={}\nLi 0 0 0 1\n"
        first.write_text(header.format(0) + header.format(1))
        self.path.write_text(header.format(1) + header.format(2))
        doc = dict(md_concat_version=1, trajectories=[first.name, self.path.name],
                   output="test.xyz")
        data = execute(doc, self.root, check=True)["data"]
        self.assertEqual(data["frames"], 3)
        self.assertFalse((self.root / "test.xyz").exists())
        self.path.write_text(header.format(1) + header.format(3))
        with self.assertRaisesRegex(ValueError, "interval"):
            execute(doc, self.root, check=True)

    def test_pressure_roundtrip_and_routes(self):
        n = 36
        p = np.zeros((n, 3, 3))
        p[:, 0, 1] = p[:, 1, 0] = 2.
        kwargs = {key: np.ones(n) for key in (
            "potential_energies", "kinetic_energies", "temperatures", "pressures",
            "volumes", "conserved_quantities")}
        run = MDResult(ensemble="nve", time_points_fs=np.arange(n)*2.,
                       trajectory_coords=np.zeros((n, 2, 3)),
                       trajectory_cells=np.tile(10*np.eye(3), (n, 1, 1)),
                       trajectory_velocities=np.ones((n, 2, 3))*.001,
                       elements=["Ar"]*2, pressure_tensors_gpa=p, **kwargs)
        run.export_extxyz(self.path)
        reread = MDResult.from_extxyz(self.path, stride=2)
        np.testing.assert_array_equal(reread.pressure_tensors_gpa, p[::2])
        for name, params in (("trajectory_quality", {}), ("local_temperature", {"bins": 1}),
                             ("shear_viscosity", {"temperature_k": 100.})):
            doc = dict(md_analysis_version=1, analysis=name, trajectories=[self.path.name],
                       analysis_output=name+".json", analysis_params=params)
            execute(doc, self.root, check=True)
            execute(doc, self.root)
            data = json.loads((self.root / (name+".json")).read_text())["result"]
            if name == "shear_viscosity":
                self.assertIsNone(data["viscosity_pa_s"])
                self.assertAlmostEqual(data["cumulative_pa_s"][1][0],
                                       4e18*2e-15*1e-27/(1.380649e-23*100), places=15)
            if name == "local_temperature":
                self.assertAlmostEqual(data["temperature_k"][0], 0)

    def test_pressure_direct(self):
        rng = np.random.default_rng(1)
        p = rng.normal(size=(180, 3, 3))
        p += p.transpose(0, 2, 1)
        data = shear_viscosity(p, .005, 800., 90., max_lag=12, block_frames=40)
        v = p[:, [0, 0, 1], [1, 2, 2]]
        direct = [(v[:180-k]*v[k:]).mean(axis=0) for k in range(13)]
        np.testing.assert_allclose(data["acf_gpa2"], direct, atol=1e-13)
        self.assertEqual(data["block_uncertainty"]["n_blocks"], 4)
        with self.assertRaises(ValueError):
            shear_viscosity(None, 1, 1, 100)

    def test_temperature(self):
        xyz = np.array([[[0., 0., .1], [0., 0., .2], [0., 0., .8]]])
        v = np.array([[[.001, .002, 0], [-.001, 0, 0], [0, 0, 0]]])
        run = TrajectoryAnalyzer(xyz, ["Ar"]*3, np.eye(3), velocities=v)
        run.mobile = np.tile([True, False, False], (3, 1))
        data = run.calculate_local_temperature(bins=2)
        np.testing.assert_array_equal(data["degrees_of_freedom"], [[1, 0]])
        self.assertTrue(np.isnan(data["temperature_k"][1]))
        from canvas.constants import AMU_TO_EV_FS2_PER_ANG2, BOLTZMANN_CONSTANT_EV_K
        from canvas.core.structure import ATOMIC_MASS_MAP
        expected = 2*ATOMIC_MASS_MAP["Ar"]*AMU_TO_EV_FS2_PER_ANG2*1e-6/BOLTZMANN_CONSTANT_EV_K
        self.assertAlmostEqual(data["temperature_k"][0], expected)
        run.velocities = v + .3
        self.assertAlmostEqual(run.calculate_local_temperature(bins=2)["temperature_k"][0],
                               expected)

    def test_exchange_and_censoring(self):
        sites = np.array([[.1, .1, .1], [.5, .1, .1]])
        labels = np.array([[0, 1], [1, 0], [0, 1], [0, 1], [1, 0]])
        run = TrajectoryAnalyzer(sites[labels]*10, ["Li", "Li"], np.eye(3)*10)
        data = run.calculate_migration_network("all", sites, min_dwell_frames=1)
        self.assertEqual(len(data["hop_groups"]), 3)
        self.assertTrue(all(g["coincident"] for g in data["hop_groups"]))
        self.assertEqual((data["eligible_hops"], data["short_returns"]), (4, 2))
        self.assertEqual(data["short_return_probability"], .5)
        self.assertEqual(sum(v["left_censored"] for v in data["site_visits"]), 2)
        self.assertEqual(sum(v["right_censored"] for v in data["site_visits"]), 2)

    def test_dilute_solution(self):
        host = Structure(np.eye(3)*2, ["Li"]*2, [[0., 0, 0], [.25, 0, 0]], pbc=[True]*3)
        p = dict(output_prefix=str(self.root/"out"), master_equation=True,
                 hops=[[1, 2, 0, 0, 0, 0., 0., 3.], [2, 1, 1, 0, 0, 0., 0., 3.]])
        data = run_diffusion(host, p)["master_equation"]
        np.testing.assert_allclose(data["stationary_probabilities"], [.5, .5])
        # Two equal-rate bonds per period, spacing a/2 after the cell correction.
        np.testing.assert_allclose(data["tensor_m2_s"], np.diag([3e-20, 0, 0]), rtol=1e-13)
        bounded = run_diffusion(host, dict(p, hops=p["hops"][:1]))["master_equation"]
        np.testing.assert_allclose(bounded["tensor_m2_s"], 0, atol=1e-45)
        with self.assertRaises(ValueError):
            run_diffusion(host, dict(p, occupied=[1, 2]))

    def test_channel_tensor(self):
        events = [[1, 1, 2, 1, 0, 0], [1.1, 2, 1, -1, 0, 0], [1.2, 1, 1, -1, 0, 0],
                  [2.1, 2, 2, 1, 1, 0], [4., 1, 2, 2, 0, 0]]
        lags = [.3, .6, .9]
        data = decompose_channels(events, 2, lags, ["a", "b", "b", "b", "a"])
        complete = transport(events, 2, lags, 300.)
        for key in ("tracer_m2_s", "collective_m2_s"):
            np.testing.assert_allclose(data[key].sum(axis=(0, 1)), complete[key], atol=1e-34)
        self.assertGreater(np.linalg.norm(data["distinct_m2_s"]), 1e-23)

    def test_argon_config(self):
        from shutil import copyfile

        folder = Path(__file__).resolve().parents[2]/"examples/md_Ar"
        copyfile(folder/"initial.POSCAR", self.root/"initial.POSCAR")
        manifest = json.loads((folder/"task.json").read_text())
        params = manifest["md"]
        reference = Structure.from_poscar(self.root/"initial.POSCAR")
        options = {
            "trajectory_quality": {},
            "shear_viscosity": {"temperature_k": 30.},
            "local_temperature": {"bins": 2},
            "current_spectrum": {"q_vectors": [[1,0,0]],"q_coordinate": "reciprocal"},
            "reactive_analysis": {"thresholds": {"Ar-Ar": [2.,2.5]}, "min_frames": 2},
            "cascade_damage": {"reference_sites_a": reference.cartesian_coords.tolist()},
            "four_point_structure": {"q_vectors": [[0,0,0],[1,0,0]],"radial_edges_a":[0,4],
                                      "lags":[1,3],"overlap_cutoff":.01},
        }
        params.update(total_steps=40, auto_plot=False, output_prefix="control",
                      checkpoint_file="control_checkpoint.json",analysis_options_file="params.json")
        params.update({"calculate_"+name: True for name in options})
        (self.root/"params.json").write_text(json.dumps(options))
        source = self.root/"task.json"
        source.write_text(json.dumps(manifest))
        execute(manifest,self.root,source=source,check=True)
        execute(manifest,self.root,source=source)
        for name, args in options.items():
            native = json.loads((self.root/f"control_{name}.json").read_text())["result"]
            if name == "reactive_analysis":
                self.assertEqual(native["events"], [])
                continue
            request = dict(md_analysis_version=1,analysis=name,trajectories=["control_trajectory.extxyz"],
                           analysis_params=args,analysis_output=name+".json")
            execute(request,self.root)
            saved = json.loads((self.root/(name+".json")).read_text())["result"]
            if name == "trajectory_quality":
                self.assertEqual(native["audit"]["intervals_fs"],saved["audit"]["intervals_fs"])
                self.assertEqual(native["audit"]["source_ensemble"], "nve")
                self.assertEqual(saved["audit"]["source_ensemble"], "nve")
            elif name == "current_spectrum":
                np.testing.assert_allclose(native["longitudinal"]["spectrum"],
                                           saved["longitudinal"]["spectrum"],rtol=1e-6,atol=1e-15)
            else:
                key = {"shear_viscosity":"acf_gpa2","local_temperature":"temperature_k",
                       "four_point_structure":"s4","cascade_damage":"vacancies"}[name]
                np.testing.assert_allclose(native[key],saved[key],rtol=1e-6,atol=1e-15)
