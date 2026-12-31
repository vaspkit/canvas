"""Round-trip numerical plot archives and the shared command-line entrance."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import matplotlib
import numpy as np

from canvas.cli import main
from canvas.io.plot_config import load_plot_config
from canvas.io.plot_data import record_outputs
from canvas.io.plot_export import property_axes
from canvas.io.plot_runtime import save_plot


matplotlib.use('Agg')


class SavedPlotTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.preset = self.root / 'plot.in'
        self.preset.write_text('marker_scale = 1.0\n', encoding='utf-8')
        self.config = load_plot_config({'plot_config_file': self.preset},
                                       launch_dir=self.root, home=self.root)
        stdout = redirect_stdout(StringIO())
        stdout.__enter__()
        self.addCleanup(stdout.__exit__, None, None, None)

    def test_md_analysis_refuses_hard_linked_input(self):
        from canvas.md.__main__ import _run_cli
        from canvas.md.request import arguments

        inputs = self.root / "thermo.dat"
        output = self.root / "result.json"
        np.savetxt(inputs, [[300, 1e-6], [400, 2e-6], [500, 3e-6]])
        output.hardlink_to(inputs)
        before = inputs.read_bytes()
        with self.assertRaises(SystemExit) as exc:
            _run_cli([
                "--analysis", "arrhenius", "--analysis-params",
                json.dumps({"filename": str(inputs)}), "--analysis-out", str(output),
            ])
        self.assertEqual(exc.exception.code, 2)
        self.assertEqual(inputs.read_bytes(), before)
        with self.assertRaisesRegex(ValueError, "replace an input"):
            arguments({
                "md_analysis_version": 1, "analysis": "atomic_msd",
                "trajectories": ["XDATCAR"], "analysis_output": output.name,
                "trajectory_options": {"velocity_file": inputs.name},
            }, self.root)

    def test_receipt_preserves_previous_arrays_when_publish_fails(self):
        from canvas.io.plot_data import write_receipt

        path = self.root / "receipt.json"
        records = {"plots": [], "tasks": [], "_arrays": {"value": np.array([11])}}
        write_receipt(path, records)
        before = path.read_bytes()
        records["_arrays"]["value"] = np.array([22])
        with patch("canvas.io.json_files.atomic_write", side_effect=OSError("disk")):
            with self.assertRaises(OSError):
                write_receipt(path, records)
        self.assertEqual(before, path.read_bytes())
        with np.load(self.root / json.loads(before)["array_file"]) as arrays:
            np.testing.assert_array_equal(arrays["value"], [11])
        write_receipt(path, records)
        after = json.loads(path.read_bytes())
        self.assertNotEqual(after["array_file"], json.loads(before)["array_file"])
        with np.load(self.root / after["array_file"]) as arrays:
            np.testing.assert_array_equal(arrays["value"], [22])

    def test_scatter3d_and_unavailable_plot_generation(self):
        from matplotlib import pyplot as plt
        from matplotlib.patches import Circle

        from canvas.io.plot_data import _draw, replot_data, save_plot_data

        figure = plt.figure()
        replay = plt.figure()
        self.addCleanup(plt.close, figure)
        self.addCleanup(plt.close, replay)
        axis = figure.add_subplot(projection="3d")
        axis.scatter([1, 2], [3, 4], [9, 17], s=[4, 9], c=[11, 22])
        axis.view_init(elev=12, azim=50)
        figure.canvas.draw()
        pdf = self.root / "scene.pdf"
        archive = pdf.with_suffix(".pdf.plot.json")
        save_plot_data(figure, pdf, enabled=True)
        scene = json.loads(archive.read_text())
        replay_axis = replay.add_subplot(projection="3d")
        replay_axis.view_init(elev=55, azim=-20)
        with np.load(self.root / scene["arrays"]) as data:
            artist = scene["axes"][0]["artists"][0]
            _draw(replay_axis, artist, data.__getitem__, self.config)
            points = replay_axis.collections[0]
            np.testing.assert_array_equal(points._offsets3d, [[1, 2], [3, 4], [9, 17]])
            np.testing.assert_array_equal(points.get_sizes(), [4, 9])
            np.testing.assert_array_equal(points.get_array(), [11, 22])
        self.assertTrue(replot_data(archive, pdf, self.config))
        figure.clear()
        figure.add_subplot().add_patch(Circle((0, 0), .1))
        with self.assertWarnsRegex(UserWarning, "Unsupported"):
            save_plot_data(figure, pdf, enabled=True)
        self.assertTrue((self.root / scene["arrays"]).exists())
        with self.assertRaisesRegex(ValueError, "Plot data unavailable"):
            replot_data(archive, pdf, self.config)
        figure.clear()
        figure.add_subplot().plot([0, 1], [2, 3])
        save_plot_data(figure, pdf, enabled=True)
        self.assertTrue(replot_data(archive, pdf, self.config))

    def test_split_properties_cli_and_relocatable_json(self):
        from matplotlib import pyplot as plt

        fig, (band, surface) = plt.subplots(1, 2)
        self.addCleanup(plt.close, fig)
        property_axes('dispersion', band)
        property_axes('surface', surface)
        band.plot([0., 1., 2.], [0., -1., 3.], label='mode')
        band.set_xticks([0., 2.], ['Γ', 'X'])
        band.scatter([1.], [-1.], s=[4.])
        band.fill_between([0., 2.], [0., 1.], alpha=.2)
        band.axvspan(.5, .75, alpha=.2)
        x, y = np.meshgrid(np.arange(4.), np.arange(4.))
        z = x + 2*y
        mesh = surface.pcolormesh(x, y, z, shading='nearest')
        surface.contour(x, y, z, levels=[2., 4.], colors='black')
        fig.colorbar(mesh, ax=surface, label='Energy')
        with record_outputs() as records:
            save_plot(fig, self.root / 'result.pdf', plot_config=self.config)
        self.assertEqual(len(records['plots']), 2)
        with patch('canvas.io.config.from_config') as initialize:
            for index, entry in enumerate(records['plots']):
                archive = Path(entry['data'])
                before = archive.read_bytes()
                scene = json.loads(before)
                if index == 0:
                    self.assertEqual(scene['axes'][0]['xlabels'], ['Γ', 'X'])
                arrays = self.root / scene['arrays']
                with np.load(arrays, allow_pickle=False) as npz:
                    if index == 0:
                        line = scene['axes'][0]['artists'][0]
                        np.testing.assert_array_equal(npz[line['coordinates'][1]], [0, -1, 3])
                    else:
                        mesh_data = scene['axes'][0]['artists'][0]
                        np.testing.assert_array_equal(npz[mesh_data['mapped']['array']], z)
                main(['--plot-only', '--plot-data', str(archive), '--plot-config-file',
                      str(self.preset), '--output', str(self.root / f'replay{index}.png')])
                self.assertTrue((self.root / f'replay{index}.png').is_file())
                self.assertEqual(archive.read_bytes(), before)
            request = self.root / 'request.json'
            self.assertEqual(main(['--template', 'replot', '--output', str(request)]), 0)
            values = json.loads(request.read_text())
            values.update(plot_data=archive.name, plot_config_file=self.preset.name,
                          plot_output='image.svg')
            request.write_text(json.dumps(values), encoding='utf-8')
            self.assertEqual(main(['--run', str(request)]), 0)
            self.assertTrue((self.root / 'image.svg').is_file())
            initialize.assert_not_called()

    def test_result_receipt_after_native_lj_run(self):
        from canvas.core.structure import Structure

        structure = Structure(np.eye(3)*15., [[.1, .1, .1], [.35, .1, .1]], ['Ar', 'Ar'])
        structure.to_file(str(self.root / 'POSCAR'))
        deck = self.root / 'task.json'
        deck.write_text(json.dumps({
            'schema_version': '1.0',
            'system': {'task_type': 'eos', 'input_structure': 'POSCAR',
                       'output_prefix': 'run', 'result_json_file': 'receipt.json'},
            'potential': {'potential_type': 'lj'},
            'plot': {'plot_config_file': 'plot.in'},
        }), encoding='utf-8')
        self.assertEqual(main(['--run', str(deck)]), 0)
        receipt = json.loads((self.root / 'receipt.json').read_text())
        self.assertEqual(receipt['status'], 'succeeded')
        receipt = receipt['data']
        self.assertEqual(receipt['tasks'][0]['task'], 'eos')
        self.assertIn('v0_ang3', receipt['tasks'][0]['scalars'])
        with np.load(self.root / receipt['array_file'], allow_pickle=False) as arrays:
            volumes = receipt['tasks'][0]['arrays']['raw_volumes']
            self.assertEqual(list(arrays[volumes['key']].shape), volumes['shape'])
        self.assertTrue(receipt['plots'])
        self.assertTrue(all('data' in entry for entry in receipt['plots']))

    def test_single_point_cli_receipt_has_analytic_energy_forces_and_units(self):
        from canvas.core.structure import Structure

        structure = Structure(np.eye(3)*15., [[.1, .1, .1], [.35, .1, .1]], ['Ar', 'Ar'])
        structure.to_file(str(self.root / 'POSCAR'))
        task = self.root / 'point.json'
        receipt = self.root / 'result.json'
        self.assertEqual(main(['--template', 'single_point', '--output', str(task)]), 0)
        deck = json.loads(task.read_text())
        deck['potential']['potential_type'] = 'lj'
        task.write_text(json.dumps(deck), encoding='utf-8')
        self.assertEqual(main(['--run', str(task), '--result-file', str(receipt)]), 0)
        result = json.loads(receipt.read_text())
        result = result['data']
        row = result['tasks'][0]
        self.assertEqual(row['units']['forces'], 'eV/angstrom')
        epsilon, sigma, cutoff = [deck['potential'][key] for key in (
            'lj_epsilon', 'lj_sigma', 'lj_cutoff',
        )]

        def lj(distance):
            ratio = (sigma/distance)**6
            return 4*epsilon*(ratio**2-ratio)

        self.assertAlmostEqual(row['scalars']['energy'], lj(3.75)-lj(cutoff), places=13)
        with np.load(self.root / result['array_file'], allow_pickle=False) as arrays:
            forces = arrays[row['arrays']['forces']['key']]
        np.testing.assert_allclose(forces[0], -forces[1], atol=1e-14)
        self.assertGreater(abs(forces[0, 0]), 0.)

    def test_offline_md_json_produces_self_describing_data(self):
        path = self.root / 'trajectory.extxyz'
        with path.open('w', encoding='utf-8') as stream:
            for time, x in enumerate((1., 2., 4.)):
                stream.write('2\nLattice="12 0 0 0 12 0 0 0 12" '
                             'Properties=species:S:1:pos:R:3 pbc="T T T" '
                             f'Unwrapped=T Time={time}\nAr {x} 0 0\nAr 6 0 0\n')
        deck = self.root / 'analysis.json'
        self.assertEqual(main(['--template', 'md.atomic_msd', '--output', str(deck)]), 0)
        request = json.loads(deck.read_text())
        request.update(plot=False, plot_config_file=self.preset.name)
        deck.write_text(json.dumps(request), encoding='utf-8')
        self.assertEqual(main(['--run', str(deck)]), 0)
        data = self.root / 'atomic_msd.json'
        result = json.loads(data.read_text())
        self.assertEqual(result['property'], 'atomic_msd')
        np.testing.assert_allclose(result['result']['msd_a2'], [[0, 0], [2.5, 0], [9, 0]])
        self.assertEqual(main(['--plot-only', '--plot-data', str(data),
                               '--plot-config-file', str(self.preset)]), 0)
        self.assertTrue((self.root / 'atomic_msd_msd.pdf').is_file())

    def test_active_learning_templates_are_inline_and_dispatch(self):
        from canvas.active_learning.request import commands, template

        for name in commands():
            with self.subTest(command=name):
                document = template(name)
                self.assertEqual(document["active_learning_version"], 2)
                self.assertNotIn("configuration", document["parameters"])
        deck = self.root / "active.json"
        self.assertEqual(main(["--template", "active_learning.measure-feedback",
                               "--output", str(deck)]), 0)
        for name in ("selection", "dataset"):
            directory = self.root / name
            directory.mkdir()
            (directory / f"{name}.json").write_text("{}", encoding="utf-8")
        document = json.loads(deck.read_text())
        document["parameters"]["force_error_threshold"] = .15
        deck.write_text(json.dumps(document), encoding="utf-8")
        with patch("canvas.active_learning.feedback.measure_feedback",
                   return_value=self.root / "feedback.json") as run:
            self.assertEqual(main(["--run", str(deck)]), 0)
            run.assert_called_once_with(self.root / "selection", self.root / "dataset",
                                        self.root / "feedback.json", property_limits={},
                                        force_error_threshold=.15)

    def test_active_learning_saved_uncertainty_replots_without_a_model(self):
        report = self.root / 'selection.json'
        report.write_text(json.dumps({
            'uncertainty': 'maximum force disagreement', 'force_unit': 'eV/Angstrom',
            'parameters': {'trajectories': ['pool.extxyz'], 'lower_threshold': .1,
                           'upper_threshold': .4},
            'frames': [{'frame_index': index, 'trajectory': 'pool.extxyz',
                        'u_max_ev_per_angstrom': value}
                       for index, value in enumerate([.1, .2, .3])],
        }), encoding='utf-8')
        with patch('canvas.active_learning.engine.ActiveLearningEngine') as engine:
            self.assertEqual(main(['--plot-only', '--plot-data', str(report),
                                   '--plot-config-file', str(self.preset)]), 0)
            engine.assert_not_called()
        self.assertTrue((self.root / 'selection_replot.pdf').is_file())

    def test_structure_view_replays_saved_cartesian_geometry(self):
        from types import SimpleNamespace
        from canvas.core.structure import Structure
        from canvas.relax.plotter import RelaxPlotter

        structure = Structure(np.eye(3)*8., [[.1, .1, .1], [.4, .1, .1]], ['Al', 'Al'])
        with record_outputs() as records:
            RelaxPlotter(SimpleNamespace(structure=structure)).plot_structure(
                self.root / 'geometry.pdf', sphere_quality=8,
            )
        archive = Path(records['plots'][0]['data'])
        figure = self.root / 'geometry_replay.pdf'
        self.assertEqual(main(['--plot-only', '--plot-data', str(archive),
                               '--output', str(figure)]), 0)
        self.assertTrue(figure.read_bytes().startswith(b'%PDF-'))

    def test_workflow_receipt_indexes_plot_archives_and_artifacts(self):
        from canvas.core.structure import Structure

        Structure(np.eye(3)*15., [[.1, .1, .1], [.35, .1, .1]], ['Ar', 'Ar']).to_file(
            str(self.root / 'POSCAR'),
        )
        workflow = self.root / 'workflow.json'
        workflow.write_text(json.dumps({
            'workflow_version': '1.0', 'output_directory': 'workflow_output',
            'inputs': {'structure': {'file': 'POSCAR', 'pbc_dimension': 3}},
            'defaults': {'potential': {'potential_type': 'lj'},
                         'plot': {'export_plot_data': True,
                                  'plot_config_file': self.preset.name}},
            'nodes': [{'id': 'eos', 'node_type': 'calculation', 'task_type': 'eos',
                       'inputs': {'structure': '@inputs.structure'}}],
            'outputs': {'equation_of_state': '@eos.eos_result'},
        }), encoding='utf-8')
        structure = self.root / 'POSCAR'
        alias = self.root / 'input-alias.json'
        alias.hardlink_to(structure)
        original = structure.read_bytes()
        with patch('canvas.workflow.WorkflowEngine.run') as execution:
            for target in (structure, alias, self.root / 'workflow_output' / 'workflow_state.json'):
                self.assertEqual(main(['--run', str(workflow), '--result-file', str(target)]), 2)
            execution.assert_not_called()
        self.assertEqual(structure.read_bytes(), original)
        receipt = self.root / 'receipt.json'
        self.assertEqual(main(['--run', str(workflow), '--result-file', str(receipt)]), 0)
        record = json.loads(receipt.read_text())
        self.assertEqual(record['status'], 'succeeded')
        record = record['data']
        self.assertTrue(Path(record['workflow_state']).is_file())
        node = record['nodes']['eos']
        self.assertTrue(Path(node['artifact_file']).is_file())
        self.assertEqual(len(node['plot_data']), 2)
