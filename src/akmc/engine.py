"""Fixed-cell adaptive kinetic Monte Carlo on a growing directed graph."""

from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import math
import multiprocessing
from pathlib import Path

import numpy as np

from canvas.core import execution
from canvas.neb.kinetics import vibration_mask
from canvas.potentials.workers import _potential_recipe

from .branches import periodic_starts
from .catalog import (
    exits, new_catalog, record_attempt, search_diagnostics, search_status,
)
from .checkpoint import Journal, _coverage_identity, identity, previous_identity
from .rates import draw, total_rate
from .result import AKMCResult
from .schema import resolve_akmc_params
from .search import search_attempt, validate_initial


def _worker(args):
    return search_attempt(args[0], execution._WORKER_POTENTIAL, *args[1:])


def _at(structure, xyz):
    image = structure.copy()
    image.cartesian_coords = np.asarray(xyz, dtype=float)
    return image


def _selections(structure, params):
    if (not len(structure) or not np.isfinite(structure.cartesian_coords).all()
            or not np.isfinite(structure.lattice).all()
            or np.linalg.matrix_rank(structure.lattice) != 3):
        raise ValueError("AKMC needs a finite structure and nonsingular cell")
    if not np.isfinite(structure.masses).all() or (structure.masses <= 0).any():
        raise ValueError("Expected positive finite masses")
    select = params["select_atoms"]
    active = vibration_mask([structure], None if select.lower() == "all" else select, 0)
    if not active.any():
        raise ValueError("No movable coordinates")
    ids = np.asarray(structure.site_properties.get("id", np.arange(len(structure)) + 1))
    if (ids.size != len(structure) or ids.dtype.kind not in "iu"
            or len(np.unique(ids)) != len(structure)):
        raise ValueError("AKMC needs one distinct integer ID per atom")
    return active, ids.ravel().tolist()


class AKMCEngine:
    """Search for an event table from one minimum, then advance physical time.

    A search is identified by (master seed, 0, basin number, attempt number).
    The independent clock stream (master seed, 1) is serialized after a draw.
    Ordered consumption makes process completion order irrelevant.
    """

    def __init__(self, structure, potential, params=None):
        self.structure = structure.copy()
        self.params = resolve_akmc_params(params)
        self.potential = potential
        self.active, self.atom_ids = _selections(self.structure, self.params)
        self._seeds = (periodic_starts(self.structure, self.active)
                       if self.params["periodic_seeds"] else [])
        if len(self._seeds) > self.params["max_searches"] - self.params["repeat_window"]:
            raise ValueError("Increase max_searches for periodic seeds and repeats")
        self.final_structure = self.result = None

    def _search(self, key, pool):
        p = self.params
        state = self.catalog["states"][key]
        image = _at(self.structure, state["xyz"])
        controls = dict(p, source_energy_eV=state["energy_eV"])
        while search_status(state, self.active, p) == "searching":
            start = len(state["history"])
            stop = min(p["max_searches"], start + p["num_workers"])
            batch = []
            for number in range(start, stop):
                # Deterministic midpoint probes leave the random stream intact.
                trial = max(0, number - len(self._seeds))
                seq = np.random.SeedSequence([p["random_seed"], 0, int(key[1:]), trial])
                seed = int(seq.generate_state(1)[0])
                folder = self.journal.folder / "searches" / key / str(number)
                batch.append((image, self.active, controls, number, seed, folder))
            if pool is None:
                hits = [search_attempt(image, self.potential, *batch[0][1:])]
            else:
                hits = list(pool.map(_worker, batch))
            for hit in hits:
                if search_status(state, self.active, p) != "searching":
                    self.state["extra_calls"] += hit["force_calls"]
                    continue
                record_attempt(self.catalog, key, hit, self.structure, self.active,
                               p, self.events)
                self.journal.commit(self.state, self.rng, catalog=self.catalog)
        return search_status(state, self.active, p)

    def _advance(self):
        """Save the chosen event before checking a right-censored horizon."""
        s, params = self.state, self.params
        if s["pending"] is None:
            try:
                edge, dt, total = draw(exits(self.catalog, s["current"]), self.rng)
            except (FloatingPointError, OverflowError):
                return "rate_invalid"
            time = s["time_s"] + dt
            if not math.isfinite(time) or time <= s["time_s"]:
                return "clock_unresolved"
            event = {k: edge[k] for k in (
                "source", "target", "displacement", "image_shift", "barrier_ev",
                "reverse_barrier_ev", "prefactor_hz", "rate", "log_rate",
            )}
            event.update(step=s["step"] + 1, channel=edge["id"],
                         catalog_version=self.catalog["version"],
                         waiting_time_s=dt, total_rate=total, time_s=time)
            if params["single_vacancy"]:
                # A site-conserving single vacancy moves opposite the sum of
                # the atomic jumps. This is a proxy, not a defect classifier.
                event["vacancy_displacement"] = (
                    -np.sum(edge["displacement"], axis=0)
                ).tolist()
            s["pending"] = event
            self.journal.commit(s, self.rng)
        event = s["pending"]
        limit = params["max_time_s"]
        if limit is not None and event["time_s"] > limit:
            return "time_limit"
        s.update(pending=None, step=event["step"], current=event["target"],
                 time_s=event["time_s"])
        self.journal.commit(s, self.rng, event=event)
        self.events.append(event)
        return None

    def run(self):
        """Return the verified prefix, with a separate physical stop reason."""
        p = self.params
        fingerprint = identity(self.structure, self.potential, p, self.active,
                               self.atom_ids)
        self.journal = Journal(p, fingerprint)
        if p["resume_calc"]:
            self.journal.previous_identity = previous_identity(
                self.structure, self.potential, p, self.active, self.atom_ids
            )
            self.journal.coverage_identity = _coverage_identity(
                self.structure, self.potential, p, self.active, self.atom_ids
            )
        self.rng = np.random.default_rng(np.random.SeedSequence([p["random_seed"], 1]))
        self.state, self.catalog, self.events = self.journal.open(
            p["resume_calc"], self.rng
        )
        with ExitStack() as stack:
            stack.enter_context(execution.execution_context(p))
            if self.catalog is None:
                initial = validate_initial(
                    self.structure, self.potential, self.active,
                    dict(p, workdir=self.journal.folder),
                )
                self.catalog = new_catalog(initial)
                self.journal.commit(self.state, self.rng, catalog=self.catalog)
            if self.catalog["states"]["s0"]["status"] != "minimum":
                return self._finish("initial_invalid")
            pool = None
            if p["num_workers"] > 1:
                pool = stack.enter_context(ProcessPoolExecutor(
                    max_workers=p["num_workers"],
                    mp_context=multiprocessing.get_context("spawn"),
                    initializer=execution._initialize_force_worker,
                    initargs=(_potential_recipe(self.potential), p["cpu_threads"] or 1),
                ))
            status = "completed"
            while self.state["step"] < p["kmc_steps"]:
                if (p["max_time_s"] is not None
                        and self.state["time_s"] >= p["max_time_s"]):
                    status = "time_limit"
                    break
                stop = self._search(self.state["current"], pool)
                if stop != "repeat_window_met":
                    status = stop
                    break
                reason = self._advance()
                if reason:
                    status = reason
                    break
        return self._finish(status)

    def _finish(self, status):
        p = self.params
        self.state["status"] = status
        self.journal.commit(self.state, self.rng)
        initial = self.catalog["states"]["s0"]
        start = _at(self.structure, initial["xyz"])
        delta = np.zeros_like(start.cartesian_coords)
        for event in self.events:
            delta += event["displacement"]
        self.final_structure = _at(start, start.cartesian_coords + delta)
        stats, failures, excluded = {}, [], []
        calls = initial["force_calls"]
        for key, basin in self.catalog["states"].items():
            history = basin["history"]
            stats[key] = dict(
                attempts=len(history), valid_hits=basin["valid_hits"],
                repeats=basin["repeats"], unique=len(basin["outgoing"]),
                unresolved=basin["unresolved"], stop=basin["stop"],
                total_rate=total_rate(exits(self.catalog, key)),
                **search_diagnostics(basin, self.active),
            )
            calls += sum(hit["force_calls"] for hit in history)
            for hit in history:
                if hit["status"] == "outside_barrier_window":
                    excluded.append(dict(state=key, **hit))
                elif hit["status"] != "connected":
                    failures.append(dict(state=key, **hit))
        if status == "initial_invalid":
            failures.append(dict(state="s0", reason=initial["reason"]))
        time = p["max_time_s"] if status == "time_limit" else self.state["time_s"]
        report = dict(
            status=status, time_s=time, temperature_k=p["temperature_k"],
            initial_state="s0", current_state=self.state["current"],
            active=self.active.tolist(), atom_ids=self.atom_ids, lags_s=p["lags_s"],
            model_identity=self.journal.identity, model=type(self.potential).__name__,
            force_calls=calls, speculative_force_calls=self.state["extra_calls"],
            search_statistics=stats, failures=failures, budgets=self.state["budgets"],
            excluded_attempts=excluded,
            search_rule=("repeat score and post-discovery repeats at every center"
                         if p["search_confidence"] is not None else
                         "empirical repeat window, not a completeness estimate"),
            revisions=self.catalog["revisions"], settings=p,
            vacancy_proxy=p["single_vacancy"], prefactor_mode=p["prefactor_mode"],
        )
        self.result = AKMCResult(start, self.final_structure, self.catalog,
                                 self.events, report)
        self.result.files = self.result.save(p["output_dir"], p["output_prefix"])
        if p["auto_plot"]:
            self.result.plots = self.result.plot_all(p["output_dir"], p["output_prefix"])
        return self.result
