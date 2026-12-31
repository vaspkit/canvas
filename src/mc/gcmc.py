"""Classical grand-canonical sampling of atomic and whole rigid guests."""

from collections import Counter
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy.special import logsumexp
from scipy.spatial.transform import Rotation

from canvas.constants import (
    AMU_TO_EV_FS2_PER_ANG2, KB_EV_PER_KELVIN, get_atomic_mass,
)
from canvas.core.structure import Structure
from canvas.io.checkpoint import atomic_dump_json, calculation_identity

from .gcmc_result import GCMCResult
from .reservoir import pressure_states, wavelength
from .schema import resolve_mc_params


# Exact signatures of the immediately preceding, unextended sampling kernels.
_LEGACY_ENGINE = "6fe9179676f7f0f6795e424679e9775f7329743e60b66eede2c8dabbde62ebe3"
_LEGACY = {
    (False, False): "cc8bafec8b081dd5865da223de750cffe8ae6e01b6716ed3a030ec6eaabdf549",
    (False, True): "b6c95df1d7a6072b89abad1e89c517b2d46fb206e2fb25d76308ee08549ca449",
    (True, False): "d44225023bea78dd41316b2b2c46c02804bc52663a9c3feb31fbc5aaf03acaad",
    (True, True): "5e4d083b76582879d43bb798e134992adc33823908e2fa7232df3b1564a7b53e",
}


_PREVIOUS_ALGORITHM = {
    (False, False): "b0abd61dd3353aeaa99dc05290879f35db66906198163bf58c8fddee9d4c88ab",
    (False, True): "df3db7a1e5470f4fbc5eecff1510ccbc6e42ef0a6f7f2cc66ee5c8d54c16a425",
    (True, False): "4d82735237c105d652ade0bd40b74d4eb0420c9828ee5d238a151edd263b84bc",
    (True, True): "e50580b6bf7574c9b890dadcd7f2a03f5a7724d837fa5abeaac8f8db128c8ae5",
}


def validate(p):
    """Keep SGCMC's relative chemical potentials out of the reservoir."""
    if not np.isfinite(p["temperature_k"]) or p["temperature_k"] <= 0:
        raise ValueError("Positive temperature required")
    gas = pressure_states(p)
    if p["dissociative_adsorption"] and p["widom_trials"]:
        raise ValueError("Atomic Widom insertion cannot infer a dissociative Henry law")
    if p["widom_trials"] < 0:
        raise ValueError("widom_trials must be nonnegative")
    if p["calculate_isotherm"] and not (gas or p["activity_factors"]):
        raise ValueError("Specify pressures or activity_factors")
    if p["calculate_isosteric_heat"] and (
        p["dissociative_adsorption"] or p["reservoir_model"] == "fugacity"
    ):
        raise ValueError("Ideal-gas Qst requires a nonreactive ideal feed")
    if p["replica_exchange"]:
        ladder = p["tempering_temperatures"] or []
        if (len(ladder) < 2 or min(ladder) != p["temperature_k"]
                or len(set(ladder)) != len(ladder) or not np.isfinite(ladder).all()
                or not 0 < p["tempering_swap_interval"] <= p["total_steps"]):
            raise ValueError("Check temperature ladder, target and swap interval")
        if gas or p["activity_factors"] or p["trace_moves"]:
            raise ValueError("Replica exchange needs one z or mu and no trace_moves")
    if not gas and bool(p["activity_a3_inv"]) == bool(p["reservoir_mu_ev"]):
        raise ValueError("Specify exactly one of activity_a3_inv or reservoir_mu_ev")
    if p["chemical_potentials"] is not None or p["enable_vacancy_hopping"]:
        raise ValueError("GCMC does not use SGCMC delta_mu or vacancy hopping")
    if p["relax_substeps"]:
        raise ValueError("Optimization after insertion violates GCMC balance")
    if not 0 < p["sample_interval"]:
        raise ValueError("Require a positive sample_interval")
    if not 0 <= p["equilibration_steps"] < p["total_steps"]:
        raise ValueError("Require 0 <= equilibration_steps < total_steps")
    if p["total_steps"] // p["sample_interval"] <= (
        p["equilibration_steps"] // p["sample_interval"]
    ):
        raise ValueError("No production sample at the requested sample_interval")
    for key in ("temperature_k", "translation_step", "md_timestep_fs",
                "print_interval", "traj_interval", "md_interval", "trial_count"):
        if not np.isfinite(p[key]) or p[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")
    if p["md_steps"] < 0 or (p["mobile_host"] and not p["md_steps"]):
        raise ValueError("mobile_host requires positive md_steps")
    if p["md_steps"] and p["rigid_guests"]:
        raise ValueError("Hybrid MD supports atomic guests only")
    spec = gas[0]["logz"] if gas else p["activity_a3_inv"] or p["reservoir_mu_ev"]
    refs = p["guest_reference_ev"] or {}
    if not set(refs) <= set(spec) or not all(np.isfinite(v) for v in refs.values()):
        raise ValueError("Require finite reference energies keyed by guest")
    for name, value in spec.items():
        if not isinstance(name, str) or not name.isidentifier():
            raise ValueError("Invalid guest identifier")
        if not isinstance(value, (float, int)) or not np.isfinite(value):
            raise ValueError("Reservoir values must be finite numbers")
        if p["activity_a3_inv"] and value <= 0:
            raise ValueError("Activities must be positive")
    if p["rigid_guests"]:
        if p["reservoir_mu_ev"] or not set(p["rigid_guests"]) <= spec.keys():
            raise ValueError("Provide molecular activities including internal states")
    weights = p["move_weights"]
    if weights is not None:
        if set(weights) - {"insert", "delete", "translate", "rotate"}:
            raise ValueError("Unknown move")
        if (any(not np.isfinite(v) or v < 0 for v in weights.values())
                or min(weights.get(k, 0) for k in ("insert", "delete")) <= 0):
            raise ValueError("Need positive insertion and deletion weights")
        if weights.get("rotate") and not p["rigid_guests"]:
            raise ValueError("Only molecules can rotate")
    factors = p["activity_factors"]
    if p["scan_restart"] and not (factors or gas):
        raise ValueError("scan_restart requires pressures or activity_factors")
    if factors is not None and (not factors or not np.all(np.isfinite(factors))
                                or min(factors) <= 0):
        raise ValueError("Scan factors must be finite and positive")


class GCMCEngine:
    """Fixed-volume GCMC with independent reservoir choices at each attempt."""

    def __init__(self, struct, potential, params):
        if isinstance(params, dict):
            params = dict(params, mc_mode="gcmc")
        self.resources = params if isinstance(params, dict) else {}
        self.p = p = resolve_mc_params(params)
        validate(p.to_dict())
        if p.mc_mode != "gcmc":
            raise ValueError("GCMCEngine requires mc_mode=gcmc")
        self.original = s = Structure.coerce(struct)
        self.atom_ids = list(map(str, s.site_properties.get(
            "workflow_atom_id", [f"atom_{i+1}" for i in range(s.num_atoms)]
        )))
        if "Vac" in s.elements:
            raise ValueError("Use physical host sites, not vacancy placeholders")
        self.potential = potential
        self.cell = np.asarray(s.lattice)
        self.inv = np.linalg.inv(self.cell)
        self.pbc = np.asarray(s.pbc, bool)
        bounds = np.asarray(p.exchange_region if p.exchange_region is not None
                            else [0, 1]*3, float).reshape(3, 2)
        self.lo, self.hi = bounds.T
        if not np.all((0 <= self.lo) & (self.lo < self.hi) & (self.hi <= 1)):
            raise ValueError("Require three fractional intervals in [0,1]")
        self.volume = abs(np.linalg.det(self.cell))*np.prod(self.hi-self.lo)
        self.kt = KB_EV_PER_KELVIN*p.temperature_k
        self.rng = np.random.default_rng(p.random_seed)
        self.grid = pressure_states(p.to_dict())
        self.gas = self.grid[0] if self.grid else {}
        self.names = sorted(self.gas.get("logz") or p.activity_a3_inv or p.reservoir_mu_ev)
        self.logz = {}
        self.templates = {}
        for name in self.names:
            rigid = (p.rigid_guests or {}).get(name)
            if rigid is None:
                species, offsets = [name], np.zeros((1, 3))
            else:
                species = list(rigid["symbols"])
                offsets = np.array(rigid["positions"], dtype=float)
                if (offsets.shape != (len(species), 3) or len(species) < 2
                        or not np.isfinite(offsets).all()
                        or len(np.unique(offsets, axis=0)) != len(species)):
                    raise ValueError("Need distinct Cartesian molecular coordinates")
            mass = np.array([get_atomic_mass(x) for x in species])
            self.templates[name] = (species, offsets-np.average(
                offsets, weights=mass, axis=0), mass)
            if self.gas:
                self.logz[name] = self.gas["logz"][name]
            elif p.activity_a3_inv:
                self.logz[name] = np.log(p.activity_a3_inv[name])
            else:
                wave = wavelength(name, self.kt)
                self.logz[name] = p.reservoir_mu_ev[name]/self.kt - 3*np.log(wave)
        self.moves = ["insert", "delete", "translate", "rotate"]
        w = p.move_weights or dict(insert=4, delete=4, translate=2,
                                  rotate=int(bool(p.rigid_guests)))
        weights = np.array([w.get(m, 0) for m in self.moves], float)
        self.prob = weights / weights.sum()
        self.logratio = np.log(self.prob[1])-np.log(self.prob[0])
        ids = p.guest_indices or []
        if (len(set(ids)) != len(ids) or any(int(i) != i or not
                1 <= i <= s.num_atoms for i in ids)):
            raise ValueError("guest_indices must be distinct one-based atom IDs")
        self.host_ids = [i for i in range(s.num_atoms) if i+1 not in ids]
        self.host = s.cartesian_coords[self.host_ids].copy()
        self.symbols = [s.elements[i] for i in self.host_ids]
        self.free = np.asarray(s.selective_mask)[self.host_ids].copy()
        if not p.mobile_host:
            self.free[:] = False
        self.guests = []
        for idx in ids:
            i = int(idx)-1
            name = s.elements[i]
            if name not in self.names or name in (p.rigid_guests or {}):
                raise ValueError("Initial guests must be atomic reservoir species")
            f = self._bound(s.cartesian_coords[i])
            if f is None:
                raise ValueError("Initial guest outside exchange region")
            self.guests.append((i+1, name, (f@self.cell)[None]))
        self.next_id = s.num_atoms+1
        self.id_stride = 1
        self.calls = 0
        self.events = Counter()
        self.trace = []
        self.cavity = None
        if p.insertion_cavity is not None:
            bounds = np.asarray(p.insertion_cavity, float)
            if bounds.shape not in ((6,), (7,)) or not np.isfinite(bounds).all():
                raise ValueError("Expected six cavity bounds and optional weight")
            lo, hi = bounds[:6:2], bounds[1:6:2]
            mix = bounds[6] if bounds.size == 7 else 0.5
            if (np.any(lo < self.lo) or np.any(hi > self.hi)
                    or np.any(lo >= hi) or not 0 < mix < 1):
                raise ValueError("Cavity must be inside exchange region, 0 < weight < 1")
            self.cavity = lo, hi, mix

    def _bound(self, center):
        f = center @ self.inv
        f[self.pbc] %= 1.
        return f if np.all((f >= self.lo) & (f < self.hi)) else None

    def _draw(self, name):
        center = self.rng.uniform(self.lo, self.hi) @ self.cell
        offsets = self.templates[name][1]
        if len(offsets) > 1:
            offsets = Rotation.random(random_state=self.rng).apply(offsets)
        return center + offsets

    def _trial(self, name):
        if self.cavity is None:
            return self._draw(name)
        lo, hi, mix = self.cavity
        xyz = self._draw(name)
        if self.rng.random() < mix:
            xyz += self.rng.uniform(lo, hi) @ self.cell - np.average(xyz, axis=0, weights=self.templates[name][2])
        return xyz

    def _log_proposal(self, name, xyz):
        # Relative to the uniform proposal. The reverse set includes the
        # actual deleted center with precisely the same mixture density.
        lo, hi, mix = self.cavity
        center = self._bound(np.average(xyz, axis=0, weights=self.templates[name][2]))
        inside = center is not None and np.all((lo <= center) & (center < hi))
        return np.log(1-mix+inside*mix*np.prod((self.hi-self.lo)/(hi-lo)))

    def structure(self, guests, host=None):
        """Keep guest molecules contiguous with a stable parent ID per atom."""
        symbols = self.symbols.copy()
        coords = [self.host if host is None else host]
        for _, name, xyz in guests:
            symbols.extend(self.templates[name][0])
            coords.append(xyz)
        if not symbols:
            return None
        mask = np.vstack([self.free, np.ones((len(symbols)-len(self.free), 3), bool)])
        return Structure(self.cell, symbols, np.vstack(coords), pbc=self.pbc,
                         coords_are_cartesian=True, selective_mask=mask,
                         backend="native")

    def evaluate(self, guests, host=None, forces=False):
        s = self.structure(guests, host)
        if s is None:
            return (0., np.empty((0, 3))) if forces else 0.
        self.calls += 1
        out = self.potential.compute(s)
        e = float(out[0])
        if not np.isfinite(e):
            raise FloatingPointError("Nonfinite total energy")
        if not forces:
            return e
        f = np.asarray(out[1], float)
        if f.shape != (s.num_atoms, 3) or not np.isfinite(f).all():
            raise FloatingPointError("Invalid hybrid forces")
        return e, f

    def _exchange(self, name, indices, insert):
        """Whole-particle configurational bias, including reverse retracing.

        For K iid uniform positions and Haar orientations, w=exp(-dU/kT).
        Insertion uses zV/(N+1) times mean(w) times p_del/p_ins.
        Deletion rebuilds the same candidate set law including the actual
        molecule, and uses the reciprocal. K=1 is standard Metropolis.
        """
        base = self.guests.copy()
        if insert:
            energy = self.energy
            xyz = self._trial(name)
        else:
            xyz = base.pop(self.rng.choice(indices))[2]
            energy = self.evaluate(base)
        options = [xyz]+[self._trial(name) for _ in range(self.p.trial_count-1)]
        candidates = (base+[(self.next_id, name, x)] for x in options[int(not insert):])
        if getattr(self, "_energy_map", None):
            energies = list(self._energy_map(self.structure(g) for g in candidates))
            self.calls += len(energies)
            if not np.isfinite(energies).all():
                raise FloatingPointError("Nonfinite trial energy")
        else:
            energies = [self.evaluate(g) for g in candidates]
        if not insert:
            energies.insert(0, self.energy)
        weights = (energy-np.asarray(energies))/self.kt
        if self.cavity is not None:
            weights -= [self._log_proposal(name, x) for x in options]
        if np.all(np.isneginf(weights)) and insert:
            return None
        total = logsumexp(weights) if len(weights) > 1 else weights[0]
        if not np.isfinite(total):
            raise FloatingPointError("Invalid Rosenbluth weight")
        count = len(indices)+int(insert)
        ratio = (self.logz[name]+np.log(self.volume)-np.log(count)
                 + self.logratio + total-np.log(len(weights)))
        if insert:
            j = 0
            if len(weights) > 1:
                relative = np.exp(weights-weights.max())
                j = self.rng.choice(len(weights), p=relative/relative.sum())
            return base+[(self.next_id, name, options[j])], energies[j], ratio
        return base, energy, -ratio

    def _motion(self, indices, move):
        if not indices:
            return None
        i = self.rng.choice(indices)
        uid, name, xyz = self.guests[i]
        if move == "rotate" and len(xyz) == 1:
            return None
        center = np.average(xyz, axis=0, weights=self.templates[name][2])
        if move == "translate":
            scale = self.p.translation_step
            f = self._bound(center+self.rng.uniform(-scale, scale, 3))
            if f is None:
                return None
            trial = xyz + (f@self.cell-center)
        else:
            trial = center + Rotation.random(random_state=self.rng).apply(xyz-center)
        guests = self.guests.copy()
        guests[i] = (uid, name, trial)
        e = self.evaluate(guests)
        return guests, e, (self.energy-e)/self.kt

    def attempt(self):
        """Advance one attempt, retaining self-loops in the observation clock."""
        name = self.names[self.rng.integers(len(self.names))]
        move = self.moves[self.rng.choice(4, p=self.prob)]
        key = name+"."+move
        self.events[key+".trials"] += 1
        if self.p.trace_moves:
            self.trace.append([key, None, "null"])
        ids = [i for i, g in enumerate(self.guests) if g[1] == name]
        if move in ("translate", "rotate"):
            proposal = self._motion(ids, move)
        elif move == "delete" and not ids:
            proposal = None
        else:
            proposal = self._exchange(name, ids, move == "insert")
        if proposal is None:
            self.events[key+".null"] += 1
            return
        guests, energy, ratio = proposal
        if not np.isfinite(ratio):
            raise FloatingPointError("Nonfinite GCMC acceptance ratio")
        accepted = np.log1p(-self.rng.random()) < min(0., ratio)
        if self.p.trace_moves:
            self.trace[-1] = [key, float(ratio), "accept" if accepted else "reject"]
        if accepted:
            self.guests, self.energy = guests, energy
            self.next_id += self.id_stride*int(move == "insert")
            self.events[key+".accepted"] += 1

    def hybrid(self):
        """Refresh momenta, then Metropolize a reversible NVE trajectory.

        Conditional on N, p(v) is Maxwellian on active Cartesian axes.
        Mass has units eV fs²/Å². Refresh after each exchange block, with
        no COM projection. Reject the whole path at hard region walls.
        """
        self.events["md.trials"] += 1
        s = self.structure(self.guests)
        if s is None or not s.selective_mask.any():
            self.events["md.null"] += 1
            return
        dt = self.p.md_timestep_fs
        mass = np.asarray(s.masses)[:, None]*AMU_TO_EV_FS2_PER_ANG2
        mask = np.asarray(s.selective_mask)
        v = self.rng.normal(size=mask.shape)*np.sqrt(self.kt/mass)*mask
        coords = s.cartesian_coords.copy()
        initial = self.energy + .5*np.sum(mass*v*v)
        _, force = self.evaluate(self.guests, forces=True)
        n = len(self.host)
        for _ in range(self.p.md_steps):
            v += .5*dt*force*mask/mass
            coords += dt*v
            for r in coords[n:]:
                f = self._bound(r)
                if f is None:
                    self.events["md.wall"] += 1
                    return
                r[:] = f@self.cell
            guests = [(uid, name, row[None].copy())
                      for (uid, name, _), row in zip(self.guests, coords[n:])]
            energy, force = self.evaluate(guests, coords[:n], forces=True)
            v += .5*dt*force*mask/mass
        change = energy+.5*np.sum(mass*v*v)-initial
        if not np.isfinite(change):
            raise FloatingPointError("Nonfinite hybrid Hamiltonian")
        if np.log1p(-self.rng.random()) < min(0., -change/self.kt):
            self.host, self.guests, self.energy = coords[:n].copy(), guests, energy
            self.events["md.accepted"] += 1

    def _frame(self, step):
        atoms = [(i+1, 0, s, r) for i, s, r in
                 zip(self.host_ids, self.symbols, self.host)]
        for uid, name, xyz in self.guests:
            atoms.extend((uid, j, s, r) for j, (s, r) in enumerate(
                zip(self.templates[name][0], xyz)))
        lattice = " ".join(map(str, self.cell.ravel()))
        pbc = " ".join("T" if flag else "F" for flag in self.pbc)
        yield (f'{len(atoms)}\nLattice="{lattice}" pbc="{pbc}" step={step} '
               'Properties=species:S:1:pos:R:3:parent_id:I:1:site:I:1:guest:I:1\n')
        for uid, site, species, r in atoms:
            guest = int(uid-1 not in self.host_ids)
            yield f'{species} {r[0]} {r[1]} {r[2]} {uid} {site} {guest}\n'

    def run(self, *, resume=False):
        """Keep the worker pool alive across all attempts of this chain."""
        from canvas.core.execution import energy_evaluator, resolve_execution_params

        resources = resolve_execution_params(self.resources)
        if resources["num_workers"] == resources["inference_batch"] == 1:
            return self._run(resume)
        if self.p.trial_count < 2 or self.p.replica_exchange:
            raise ValueError("Parallel GCMC requires independent candidate sets")
        with energy_evaluator(self.potential, resources) as evaluate:
            self._energy_map = evaluate
            try:
                return self._run(resume)
            finally:
                self._energy_map = None

    def _run(self, resume):
        p = self.p
        if (self.grid or p.activity_factors) and not hasattr(self, "scan_context"):
            results = []
            previous = None
            for i, point in enumerate(self.grid or p.activity_factors):
                seed = None if p.random_seed is None else p.random_seed+i
                settings = replace(p, random_seed=seed,
                                   output_prefix=f"{p.output_prefix}_{i:03d}")
                if self.grid:
                    settings.pressures = [p.pressures[i]]
                    if p.fugacity_coefficients:
                        settings.fugacity_coefficients = {
                            k: v[i] if isinstance(v, list) else v
                            for k, v in p.fugacity_coefficients.items()
                        }
                else:
                    settings.scan_restart = settings.calculate_isotherm = False
                    settings.activity_factors = None
                    if p.reservoir_mu_ev:
                        # A common multiplier f shifts every mu by kBT ln(f).
                        settings.reservoir_mu_ev = {
                            k: v+self.kt*np.log(point)
                            for k, v in p.reservoir_mu_ev.items()
                        }
                    else:
                        settings.activity_a3_inv = {
                            k: z*point for k, z in p.activity_a3_inv.items()
                        }
                engine = type(self)(self.original, self.potential, settings)
                engine.scan_context = (self.grid or p.activity_factors, i, p.scan_restart)
                # Independent reservoirs can be extended separately. Changing
                # a warm-start endpoint invalidates every downstream identity.
                if p.extend_steps and p.scan_restart and len(self.grid or p.activity_factors) > 1:
                    raise ValueError("Cannot extend dependent warm-start scans")
                if p.extend_steps and (not resume or not engine.checkpoint.exists()):
                    raise ValueError("Missing checkpoint for reservoir extension")
                if p.scan_restart and previous is not None:
                    engine.host = previous.host.copy()
                    engine.guests = previous.guests.copy()
                    engine.next_id = previous.next_id
                    engine.scan_context += (engine.host.tolist(), engine.next_id,
                                            [(u, k, x.tolist())
                                             for u, k, x in engine.guests])
                previous = engine
                engine._energy_map = getattr(self, "_energy_map", None)
                results.append(engine._run(resume and engine.checkpoint.exists()))
            return GCMCResult.isotherm(results, p)
        prefix = Path(p.output_prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        modules = ["gcmc.py", "reservoir.py"]
        if p.replica_exchange:
            modules.append("tempering.py")
        if p.widom_trials:
            modules.append("widom.py")
        from .checkpoint import budget, scientific_settings

        params = dict(
            scientific_settings(p), atom_ids=self.atom_ids, scan_context=getattr(self, "scan_context", None),
            algorithm=hashlib.sha256(b"".join(
                Path(__file__).with_name(f).read_bytes() for f in modules
            )).hexdigest(),
        )
        identity = calculation_identity([self.original], self.potential, params, "mc")
        movie = Path(f"{prefix}_trajectory.extxyz")
        start, rows, offset = 0, [], 0
        digest = hashlib.sha256()
        print(f"GCMC host={len(self.host)} guests={self.names} "
              f"V={self.volume:.8g} A^3 T={p.temperature_k} K "
              f"potential={type(self.potential).__name__} identity={identity}")
        exchange = None
        if p.replica_exchange:
            from .tempering import GrandCanonicalExchange

            exchange = GrandCanonicalExchange(self)
        widom = {}
        from .checkpoint import checksum

        old = json.loads(self.checkpoint.read_text()) if resume else {}
        if resume and "extensions" in old and old.pop("digest", None) != checksum(old):
            raise ValueError("Damaged GCMC checkpoint")
        target, extensions = budget(p, old, resume)
        if resume:
            if old["identity"] != identity:
                from canvas.io.checkpoint import _calculation_identity

                from .checkpoint import _PREVIOUS_ENGINE

                previous = dict(params, algorithm=_PREVIOUS_ALGORITHM[
                    bool(p.replica_exchange), bool(p.widom_trials)
                ])
                valid_previous = old["identity"] == _calculation_identity(
                    [self.original], self.potential, previous, "mc", _PREVIOUS_ENGINE
                )
                legacy = dict(params)
                for key in ['measure_step', 'scale_axes', 'vc_target', 'vc_kappa_ev', 'mc_pressure_gpa', 'surface_pressure_nm', 'log_volume_step', 'box_fraction', 'cell_move_probability', 'transfer_probability', 'atom_ids']:
                    legacy.pop(key)
                legacy["algorithm"] = _LEGACY[bool(p.replica_exchange), bool(p.widom_trials)]
                if legacy.pop("insertion_cavity") is not None and not valid_previous:
                    raise ValueError("Incompatible GCMC checkpoint")
                if not valid_previous and (old["identity"] != _calculation_identity(
                        [self.original], self.potential, legacy, "mc", _LEGACY_ENGINE)
                        or "workflow_atom_id" in self.original.site_properties):
                    raise ValueError("Incompatible GCMC checkpoint")
            start, rows, offset = old["step"], old["rows"], old["offset"]
            if (start > target or len(rows) != start//p.sample_interval
                    or any(r[0] != k*p.sample_interval
                           for k, r in enumerate(rows, 1))):
                raise ValueError("Inconsistent GCMC sample history")
            self.rng.bit_generator.state = old["rng"]
            if exchange:
                exchange.restore(old["exchange"])
            widom = old.get("widom", {})
            self.trace = old["trace"]
            self.host = np.asarray(old["host"]).reshape(-1, 3)
            self.guests = [(i, name, np.array(x)) for i, name, x in old["guests"]]
            self.next_id = old["next_id"]
            self.events = Counter(old["events"])
            self.calls = old["calls"]
            self.energy = old["energy"]
            if not movie.exists() or movie.stat().st_size < offset:
                raise ValueError("Incomplete GCMC trajectory")
            with movie.open("rb") as stream:
                remaining = offset
                while remaining:
                    data = stream.read(min(remaining, 1024**2))
                    if not data:
                        raise ValueError("Truncated GCMC trajectory")
                    digest.update(data)
                    remaining -= len(data)
            if digest.hexdigest() != old["movie_hash"]:
                raise ValueError("GCMC trajectory does not match checkpoint")
        else:
            self.energy = self.evaluate(self.guests)
            if exchange:
                for replica in exchange.slots[1:]:
                    replica.energy = self.energy
            if p.widom_trials:
                from .widom import insertions

                widom = insertions(self)
        with movie.open("r+b" if resume else "w+b") as stream:
            stream.seek(offset)
            stream.truncate()
            for step in range(start+1, target+1):
                self.attempt()
                if p.md_steps and step % p.md_interval == 0:
                    self.hybrid()
                if exchange:
                    exchange.advance(step)
                if step % p.sample_interval == 0:
                    counts = Counter(g[1] for g in self.guests)
                    rows.append([step, self.energy]+[counts[k] for k in self.names])
                if step % p.traj_interval == 0 or step == target:
                    data = "".join(self._frame(step)).encode()
                    stream.write(data)
                    digest.update(data)
                if step % p.print_interval == 0:
                    print(f"GCMC {step} N={len(self.guests)} U={self.energy:.9g} eV")
                if step % 1000 == 0 or step == target:
                    stream.flush()
                    os.fsync(stream.fileno())
                    snapshot = dict(
                        extensions=extensions, target=target,
                        identity=identity, step=step, rng=self.rng.bit_generator.state,
                        next_id=self.next_id, host=self.host.tolist(), rows=rows,
                        trace=self.trace, widom=widom,
                        exchange=exchange.state() if exchange else None,
                        events=dict(self.events), calls=self.calls, energy=self.energy,
                        offset=stream.tell(), movie_hash=digest.hexdigest(),
                        guests=[(i, n, x.tolist()) for i, n, x in self.guests],
                    )
                    atomic_dump_json(dict(snapshot, digest=checksum(snapshot)),
                                     self.checkpoint)
        # Controller handoff may replace the input geometry. Carry atom IDs
        # explicitly even for exchanges that leave composition unchanged.
        final = self.structure(self.guests)
        if final is not None:
            ids = [self.atom_ids[i] for i in self.host_ids]
            reserved = set(self.atom_ids)
            for uid, _, xyz in self.guests:
                for site in range(len(xyz)):
                    label = f"gcmc_{uid}_{site}"
                    while label in reserved:
                        label = "_" + label
                    ids.append(self.atom_ids[uid-1] if uid <= len(self.atom_ids)
                               else label)
            final.add_site_property("workflow_atom_id", np.asarray(ids))
        result = GCMCResult(final, self.names, self.volume,
                            np.asarray(rows), dict(self.events), self.calls, replace(p, total_steps=target))
        from canvas import __version__

        result.provenance = dict(
            version=__version__, identity=identity, host_count=len(self.host),
            backend=type(self.potential).__name__,
            model=getattr(self.potential, "_loaded_model_file_identity", None),
            log_activity_a3_inv=self.logz,
        )
        if p.trace_moves:
            with open(f"{prefix}_trace.dat", "w") as log:
                print("# attempt operation log_ratio outcome", file=log)
                for step, (key, ratio, outcome) in enumerate(self.trace, 1):
                    print(step, key, ratio, outcome, file=log)
        result.provenance.update(
            gas=self.gas, dry_mass_amu=sum(get_atomic_mass(k) for k in self.symbols),
            guest_mass_amu={k: float(t[2].sum()) for k, t in self.templates.items()},
        )
        result.widom = widom
        if exchange:
            result.evaluations = sum(r.calls for r in exchange.slots)
            result.exchange = exchange.history
            result.provenance["replica_diagnostics"] = exchange.diagnostics()
        result.export()
        return result

    @property
    def checkpoint(self):
        return Path(str(self.p.output_prefix)+"_checkpoint.json")
