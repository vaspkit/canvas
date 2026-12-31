"""Invariant checks for explicit images, search budgets and detailed balance."""

from types import SimpleNamespace

import numpy as np
import unittest

from canvas.akmc.catalog import exits, new_catalog, record_attempt, search_status
from canvas.akmc.rates import draw, paired_rates, total_rate
from canvas.akmc.schema import resolve_akmc_params


def _basin(xyz, energy=0.):
    return dict(xyz=xyz.tolist(), status="minimum", energy_eV=energy,
                frequencies_hz=[1.e12, 2.e12])


CELL = SimpleNamespace(lattice=np.array([[3., 0, 0], [2., 2., 0], [0, 0, 8.]]),
                       pbc=[True, True, False])
A = np.array([[0., 0., 1.], [.5, .6, 1.], [1., .2, 2.]])
ACTIVE = np.array([[1, 1, 1], [1, 1, 1], [0, 0, 0]], bool)
P = resolve_akmc_params(dict(min_searches=2, repeat_window=1, max_searches=4))


def _hit(xyz, move, n, apex=None, energy=0.):
    return dict(
        status="connected", attempt=n, center=n % 2,
        saddle=dict(status="first_order", energy_eV=.25, frequencies_hz=[1e12]),
        target=_basin(xyz + move, energy), displacement_A=move,
        saddle_displacement_A=move/2 if apex is None else apex,
    )


class CatalogTests(unittest.TestCase):
    def test_winding_duplicates_and_distinct_saddles(self):
        cat = new_catalog(_basin(A))
        state = cat["states"]["s0"]
        move = np.zeros_like(A)
        move[0] = CELL.lattice[1] - CELL.lattice[0]
        def commit(hit):
            return record_attempt(cat, "s0", hit, CELL, ACTIVE, P)

        commit(_hit(A, move, 0))
        a, b = exits(cat, "s0")
        assert a["target"] == b["target"] == "s0"
        assert a["image_shift"][0] == [-1, 1, 0]
        np.testing.assert_allclose(b["displacement"], -move, atol=1e-8)
        total = total_rate([a, b])
        assert commit(_hit(A, -move, 1))["total_rate"] == total
        assert cat["version"] == 1 and state["stop"] == "repeat_window_met"
        different = move * .3
        row = commit(_hit(A, move, 2, different))
        assert row["added_rate_fraction"] == .5
        assert state["repeats"] == 0 and cat["version"] == 2
        assert len(cat["channels"]) == 4
        assert all(x["hits"] <= 1 for x in cat["channels"].values())


    def test_multi_atom_exchange_reverse_and_partial_pbc(self):
        cat = new_catalog(_basin(A))
        move = A[[1, 0, 2]] - A
        record_attempt(cat, "s0", _hit(A, move, 0), CELL, ACTIVE, P)
        forward, = exits(cat, "s0")
        reverse, = exits(cat, "s1")
        assert forward["participants"] == [0, 1]
        assert reverse["hits"] == 0 and reverse["target"] == "s0"
        assert search_status(cat["states"]["s1"], ACTIVE, P) == "searching"
        record_attempt(cat, "s1", _hit(A + move, -move, 0), CELL, ACTIVE, P)
        assert reverse["hits"] == 1 and len(cat["channels"]) == 2
        move[0] += CELL.lattice[2]
        record_attempt(cat, "s0", _hit(A, move, 1), CELL, ACTIVE, P,
                       [dict(step=1, source="s0")])
        assert len(cat["states"]) == 3
        assert cat["revisions"][0]["affected_steps"] == [1]


    def test_failed_trials_and_center_coverage(self):
        cat = new_catalog(_basin(A))
        move = np.zeros_like(A)
        move[0, 0] = .4
        for i in range(4):
            hit = _hit(A, move, i)
            if i % 2:
                hit.update(status="disconnected", center=0)
            row = record_attempt(cat, "s0", hit, CELL, ACTIVE, P)
        assert row["valid_hits"] == 2
        assert cat["states"]["s0"]["stop"] == "search_incomplete"
        cat = new_catalog(_basin(A))
        record_attempt(cat, "s0", _hit(A, move, 0, energy=.26), CELL, ACTIVE, P)
        assert cat["states"]["s0"]["stop"] == "rate_invalid" and not cat["channels"]


    def test_invalid_prefactor_or_unrepresentable_clock(self):
        for spectrum in ([], [0], [-1], [np.nan]):
            with self.assertRaises(ValueError):
                paired_rates(_basin(A), _basin(A),
                             dict(energy_eV=.3, frequencies_hz=spectrum),
                             dict(P, prefactor_mode="vineyard"))
        for rates in ([], [dict(rate=0., log_rate=-900)]):
            with self.assertRaises(FloatingPointError):
                draw(rates, np.random.default_rng(12))


if __name__ == "__main__":
    unittest.main()
