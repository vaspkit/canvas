"""Check rank budgets, data transport, and collective error recovery."""

import os
import pickle
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from canvas.core import execution, mpi


class MPIControls(unittest.TestCase):
    def test_proc_identity_uses_start_tick_not_process_name(self):
        # Field 2 can itself contain spaces and closing parentheses.
        row = b"10 (task) worker) S " + b"0 " * 18 + b"7123 0"
        with patch.object(mpi.Path, "read_bytes", return_value=row):
            self.assertEqual(mpi._process_stamp(10), (b"S", 7123))

    def test_peer_guard_distinguishes_loss_from_restricted_procfs(self):
        from unittest.mock import Mock

        for case, dead in ((FileNotFoundError(), True), ((b"Z", 12), True),
                           ((b"S", 13), True), ((b"T", 12), False),
                           (PermissionError(), False)):
            done = Mock()
            done.wait.side_effect = [False, True]
            done.is_set.return_value = False
            with self.subTest(case=case), patch.object(
                mpi, "_process_stamp", side_effect=[case]
            ), patch.object(mpi.os, "write"), patch.object(mpi.os, "_exit") as exit_:
                mpi._watch_peer(done, 1, 22, 12)
                self.assertEqual(exit_.call_count, int(dead))
                if dead:
                    exit_.assert_called_once_with(70)

    def test_mace_partial_wave_preserves_limits_and_order(self):
        cases = [(8, 8, 2, [4, 4]), (11, 3, 4, [3, 3, 3, 2]),
                 (14, 3, 4, [3, 3, 3, 3, 1, 1]), (0, 3, 4, [])]
        for n, limit, ranks, widths in cases:
            stream = iter(range(n))
            chunks = list(execution._mpi_inference_batches(stream, limit, ranks))
            self.assertEqual([len(row) for row in chunks], widths)
            self.assertEqual([x for row in chunks for x in row], list(range(n)))
        stream = iter(range(100))
        batches = execution._mpi_inference_batches(stream, 3, 2)
        self.assertEqual(next(batches), [0, 1, 2])
        self.assertEqual(next(stream), 6)

    def test_ordinary_execution_needs_no_mpi(self):
        with patch.dict(os.environ, {}, clear=True), patch.dict(
            "sys.modules", {"mpi4py": None, "mpi4py.MPI": None}
        ):
            self.assertEqual(mpi.run(sum, [2, 3]), 5)
            with self.assertRaisesRegex(ValueError, "mpi4py"):
                execution.resolve_execution_params({"parallel_backend": "mpi"})
            with patch.dict(os.environ, PMI_SIZE="2", PMI_RANK="0"):
                with self.assertRaisesRegex(ValueError, "mpi4py"):
                    mpi.run(self.fail)

    def test_distributed_kernel_requests_do_not_silently_run_locally(self):
        for name in ("CANVAS_MPI_FFT", "CANVAS_MPI_MATRIX"):
            with patch.dict(os.environ, {name: "1"}):
                with self.assertRaisesRegex(ValueError, name):
                    execution.resolve_execution_params()

    def test_conflicting_launch(self):
        with patch.dict(os.environ, {"PMI_SIZE": "2", "PMI_RANK": "1"}, clear=True):
            self.assertIn("PMI_SIZE", mpi._launcher_error(0, 1))
            self.assertIn("PMI_RANK", mpi._launcher_error(0, 2))
            self.assertIsNone(mpi._launcher_error(1, 2))

    def test_affinity(self):
        wide = dict(host="a", cpus=[0, 1, 2, 3], available=4)
        narrow = dict(host="a", cpus=[0, 1], available=2)
        mpi._check_budget([wide, narrow], 2)
        mpi._check_budget([narrow, dict(narrow, host="b")], 2)
        with self.assertRaisesRegex(ValueError, "rank 1"):
            mpi._check_budget([narrow, narrow], 2)

    def test_only_array_data_travels(self):
        cell = SimpleNamespace(
            elements=["Ar"], lattice=np.eye(3), cartesian_coords=np.zeros((1, 3)),
            pbc=[True, False, True], masses=[39.95], calculate=lambda: None,
        )
        arrays = mpi._snapshot(cell)
        deck = mpi._structure_id(arrays), b"deck"
        mpi._check_deck(deck, pickle.loads(pickle.dumps(arrays)))
        for field, value in (("masses", [40.]), ("pbc", [True] * 3)):
            with patch.object(cell, field, value):
                with self.assertRaisesRegex(ValueError, "structure"):
                    mpi._check_deck(deck, mpi._snapshot(cell))

    def test_rank_budget_and_q_workers(self):
        session = SimpleNamespace(
            busy=False, comm=SimpleNamespace(size=2), reserve=lambda threads: None,
        )
        with patch.object(mpi, "_STATE") as state:
            state.get.return_value = session
            with patch.object(execution, "available_cpus", return_value=4):
                for bad in (dict(num_workers=2), dict(parallel_backend="serial"),
                            dict(cpu_threads=1, q_workers=2)):
                    with self.assertRaises(ValueError):
                        execution.resolve_execution_params(bad)
                with patch.dict(os.environ, CANVAS_Q_WORKERS="2"):
                    args = execution.resolve_execution_params(dict(cpu_threads=2))
                    self.assertEqual(args["q_workers"], 2)
                    args["q_workers"] = 1
                    self.assertEqual(execution.resolve_execution_params(args), args)
                self.assertEqual(mpi.workflow_threads(5), 2)
                with self.assertRaises(ValueError):
                    mpi.workflow_threads(1)


def _fail_on_worker(index):
    if index == 1:
        raise ArithmeticError("deliberate failure")
    return index


@unittest.skipUnless(mpi._launched(), "run with mpiexec -n 2 or more")
class MPICollectives(unittest.TestCase):
    def test_small_shards_keep_submission_ids(self):
        from canvas.core.structure import Structure
        from canvas.potentials.empirical.lennard_jones import LennardJonesPotential

        def coordinator():
            n = mpi.size()
            if n < 2:
                return
            model = LennardJonesPotential(.2, 1., 2.5)
            cells = [
                Structure(8*np.eye(3), ["Ar"]*2, [[0, 0, 0], [1.1+i*.001, 0, 0]],
                          True, pbc=[False]*3) for i in range(10*n+1)
            ]
            ownership = []
            session = mpi.current()
            with patch.object(session, "_gather", wraps=session._gather) as gather:
                with execution.observe_execution(ownership.append):
                    with execution.force_evaluator(model) as evaluate:
                        rows = list(evaluate(cells))
                self.assertEqual(gather.call_count, 3)
            np.testing.assert_array_equal(rows, [model.compute(x)[1] for x in cells])
            self.assertEqual([(row["index"], row["rank"]) for row in ownership],
                             [(i, i % n) for i in range(len(cells))])

        mpi.run(coordinator)

    def test_same_world_after_error(self):
        def coordinator():
            if mpi.size() == 1:
                return
            with self.assertRaisesRegex(
                RuntimeError, "rank 1.*stage 1, task 1.*deliberate failure"
            ):
                list(execution.ordered_map(_fail_on_worker, range(2)))
            self.assertEqual(list(execution.ordered_map(abs, [-3, -2, -1])), [3, 2, 1])
            self.assertEqual(list(execution.ordered_map(abs, [])), [])

        mpi.run(coordinator)


if __name__ == "__main__":
    unittest.main()
