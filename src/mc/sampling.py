"""Fixed-site VC-SGC, pressure moves and two-box Gibbs sampling."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from canvas.constants import KB_EV_PER_KELVIN
from canvas.core.structure import Structure
from canvas.io.checkpoint import atomic_dump_json

from .cell_moves import Centers, shape_move
from .checkpoint import Journal
from .ensembles import bias, measure_ratio, transfer_ratio
from .sgcmc import SGCMCEngine
from .statistics import chain_stats


def _row_stretches(current, initial, step):
    """Form A A0+ = diag(s) from rows A_i = s_i A0_i of the periodic cell.

    The largest reference component avoids dividing by a small projection.
    Each component has at most step products. Allow their roundoff plus the
    ratio and multiplication, rejecting states with actual shear.
    """
    ids = np.arange(len(current))
    axis = np.argmax(abs(initial), axis=1)
    base = initial[ids, axis]
    if not np.all(abs(base) > 0):
        raise ValueError("Degenerate reference row")
    scale = current[ids, axis] / base
    bound = (2*step+4)*np.finfo(float).eps*np.max(abs(current), axis=1)
    residual = np.max(abs(current-scale[:, None]*initial), axis=1)
    if (not np.all(np.isfinite(scale) & (scale > 0))
            or not np.all(residual <= bound)):
        raise ValueError("Shear in independent cell state")
    return np.diag(scale)


@dataclass
class EnsembleResult:
    mode: str
    samples: np.ndarray
    columns: list
    final_structure: object
    second_structure: object
    diagnostics: dict

    def plot(self, prefix):
        """Save independent traces using the shared CANVAS plot runtime."""
        from .gcmc_result import GCMCResult

        return [GCMCResult._plot(self.samples[:, [0, j]], "Attempt", key, [key],
                                 f"{prefix}_{key}.pdf")
                for j, key in enumerate(self.columns) if j]

    def summary(self):
        return self.diagnostics


def measure(cell, pbc):
    """Area in Å² or volume in Å³ from periodic row vectors."""
    rows = cell[pbc]
    return (abs(np.linalg.det(rows)) if len(rows) == 3
            else np.linalg.norm(np.cross(*rows)))


def run_ensemble(struct, potential, p, resume=False):
    """Use Cartesian translations and fixed fractional centers on scaling."""
    mode = p.mc_mode
    vc = mode == "vcsgc"
    two = mode == "gibbs"
    n = struct.num_atoms
    periodic = np.asarray(struct.pbc, bool)
    dim = int(periodic.sum())
    kt = KB_EV_PER_KELVIN*p.temperature_k
    if not n or not np.isfinite(kt) or kt <= 0 or "Vac" in struct.elements:
        raise ValueError("Require occupied sites and positive temperature")
    if not struct.selective_mask.all() or p.enable_vacancy_hopping:
        raise ValueError("Constrained and vacancy moves require a separate measure")
    if not 0 <= p.equilibration_steps < p.total_steps:
        raise ValueError("Require production after equilibration")
    if (p.total_steps//p.sample_interval <= p.equilibration_steps//p.sample_interval):
        raise ValueError("No production samples, decrease sample_interval")
    journal = Journal([struct], potential, p, resume, "mc-ensemble-v1")
    old = journal.state
    rng = np.random.default_rng(p.random_seed)
    if old:
        rng.bit_generator.state = old["rng"]
    attempts = old.get("attempts", {})
    accepted = old.get("accepted", {})
    rows = old.get("rows", [])
    elements = list(struct.elements)
    cols = ["step", "energy_ev"]
    if p.record_boxes and not two:
        raise ValueError("record_boxes requires Gibbs sampling")
    frames = old.get("frames", [])
    rigid = None
    variable = p.cell_shape != "fixed"
    if variable and (mode != "npt" or p.cell_shape not in ("independent", "shear")
                     or p.measure_step is not None or not 0 < p.strain_bound <= 2):
        raise ValueError("Variable shape requires NPT, log proposals and 0 < bound <= 2")
    if p.rigid_group_ids is not None:
        if vc:
            raise ValueError("Rigid groups require pressure sampling")
        rigid = Centers(struct, p.rigid_group_ids)
        if old:
            rigid.offsets = np.array(old["offsets"])
    if vc:
        if p.measure_bounds is not None:
            raise ValueError("VC-SGC uses fixed sites, not measure_bounds")
        mu = p.chemical_potentials or {}
        names = sorted(mu)
        if len(names) < 2 or not set(elements) <= set(names) or "Vac" in names:
            raise ValueError("Supply all mobile species chemical potentials")
        if set(p.vc_target or {}) != set(names[1:]):
            raise ValueError("vc_target must omit only the alphabetically first species")
        target = np.array([p.vc_target[x] for x in names[1:]], float)
        size = len(target)
        matrix = np.asarray(p.vc_kappa_ev, float).reshape(size, size)
        if (not np.isfinite([*target, *matrix.flat, *mu.values()]).all()
                or min(target) < 0 or target.sum() > 1
                or not np.array_equal(matrix, matrix.T)
                or np.linalg.eigvalsh(matrix).min() < 0):
            raise ValueError("Invalid fractions or non-PSD VC stiffness")
        start = struct.copy()
        start.elements = old.get("elements", elements)
        sg = SGCMCEngine(start, potential, temperature_k=p.temperature_k,
                         chemical_potentials=mu, species=names, seed=p.random_seed)
        sg.rng = rng
        if old:
            sg.current_energy = old["current_energy"]

        def composition(s):
            return np.array([list(s.elements).count(x)/n for x in names[1:]])

        c = composition(start)
        penalty = bias(c, target, matrix, n)
        cols += ["bias_ev"] + ["fraction_"+x for x in names[1:]]
    else:
        if dim not in (2, 3) or struct.volume <= 0:
            raise ValueError("Require nonsingular 2D or 3D cell")
        if two and (dim != 3 or not 0 < p.box_fraction < 1):
            raise ValueError("Gibbs requires 3D and 0 < box_fraction < 1")
        if (two and p.mc_pressure_gpa or dim == 2 and p.mc_pressure_gpa
                or dim == 3 and p.surface_pressure_nm):
            raise ValueError("Pressure incompatible with ensemble or dimension")
        # 1 GPa Å³ = 1e-21 J, 1 N/m Å² = 1e-20 J.
        pressure = (p.mc_pressure_gpa if dim == 3 else 10*p.surface_pressure_nm)
        pressure /= 160.2176634
        axes = periodic.copy()
        if p.scale_axes != "periodic":
            if (two or not p.scale_axes or not set(p.scale_axes) <= set("xyz")
                    or len(set(p.scale_axes)) != len(p.scale_axes)):
                raise ValueError("Invalid NPT cell axes")
            axes = np.array([axis in p.scale_axes for axis in "xyz"])
            if (axes & ~periodic).any():
                raise ValueError("Cannot scale an open lattice direction")
        logarithmic = p.measure_step is None
        if not logarithmic and (not np.isfinite(p.measure_step) or p.measure_step <= 0):
            raise ValueError("Linear measure step must be positive")
        cp = p.cell_move_probability
        tp = p.transfer_probability if two else 0.
        if (not np.isfinite([pressure, cp, tp, p.log_volume_step,
                             p.translation_step]).all() or min(cp, tp) < 0
                or cp+tp > 1 or not 0 < p.log_volume_step <= 5
                or p.translation_step < 0):
            raise ValueError("Invalid cell or translation proposal settings")
        parts = [p.box_fraction, 1-p.box_fraction] if two else [1.]
        cells = [struct.lattice*f**(1/3) for f in parts]
        # Slice the initial box along fractional axis 0 and remap each
        # slab into a similar cell at the corresponding fraction of V.
        ids, xyz = [], []
        x = struct.frac_coords.copy() if rigid is None else rigid.centers.copy()
        x[:, periodic] %= 1.
        if two:
            first = x[:, 0] < parts[0]
            for i, mask in enumerate((first, ~first)):
                ids.append(np.flatnonzero(mask).tolist())
                a = x[mask].copy()
                a[:, 0] = (a[:, 0] - (parts[0] if i else 0))/parts[i]
                xyz.append(a)
        else:
            ids, xyz = [list(range(len(x)))], [x]
        if old:
            cells = [np.array(a) for a in old["cells"]]
            ids = old["ids"]
            xyz = [np.array(a).reshape(-1, 3) for a in old["xyz"]]

        lower, upper = 0., np.inf
        if p.measure_bounds is not None:
            lower, upper = map(float, p.measure_bounds)
            if (not 0 <= lower < upper or not np.isfinite(upper)
                    or any(not lower <= measure(c, periodic) <= upper for c in cells)):
                raise ValueError("Invalid bounds or initial box outside measure_bounds")

        def build(i, lattice, coords, indices):
            if not indices:
                return None
            if rigid is not None:
                atoms = np.concatenate([rigid.members[j] for j in indices])
                points = np.vstack([center @ lattice + rigid.offsets[rigid.members[j]]
                                    for center, j in zip(coords, indices)])
                if not two:
                    points = points[np.argsort(atoms)]
                else:
                    indices = atoms
                    coords = points @ np.linalg.inv(lattice)
            if not two:
                s = struct.copy()
                s.lattice_vectors = lattice.copy()
                if rigid is not None:
                    s.cart_coords = points
                else:
                    s.frac_coords = coords.copy()
                return s
            s = Structure(lattice, [elements[j] for j in indices], coords,
                          coords_are_cartesian=False, pbc=periodic, backend="native")
            labels = struct.site_properties.get("workflow_atom_id", np.arange(n))
            s.add_site_property("workflow_atom_id", np.asarray(labels)[indices])
            return s

        def energy(i, lattice, coords, indices):
            s = build(i, lattice, coords, indices)
            if s is None:
                return 0.
            value = float(potential.compute(s)[0])
            if not np.isfinite(value):
                raise FloatingPointError("Nonfinite MC energy")
            return value

        energies = [energy(i, *args) for i, args in enumerate(zip(cells, xyz, ids))]
        unit = "volume_a3" if dim == 3 else "area_a2"
        cols += ([unit+"_1", unit+"_2", "count_1", "count_2", "density_1",
                  "density_2"] if two else [unit, "enthalpy_ev", "a", "b", "c"])

        if variable:
            cols.extend(f"L_{i+1}{j+1}" for i in range(dim) for j in range(i+1))

    for step in range(old.get("step", 0)+1, journal.target+1):
        if vc:
            move = "transmute"
            valid, trial, de, delta = sg._propose_transmutation()
            if not valid:
                raise ValueError("No reversible transmutation")
            new_c = composition(trial)
            new_bias = bias(new_c, target, matrix, n)
            ratio = -(delta + new_bias - penalty)/kt
        else:
            u = rng.random()
            move = "translate"
            trial_cells = [a.copy() for a in cells]
            trial_xyz = [a.copy() for a in xyz]
            trial_ids = [a.copy() for a in ids]
            volumes = [measure(a, periodic) for a in cells]
            ratio = 0.
            changed = []
            offsets = rigid.offsets.copy() if rigid is not None else None
            if u < cp and variable:
                move = "shape"
                if shape_move(trial_cells[0], periodic, struct.lattice, axes,
                              p.cell_shape, p.strain_bound, p.log_volume_step, rng):
                    b = measure(trial_cells[0], periodic)
                    if lower <= b <= upper:
                        # Flat log-stretch measure, no additional dV Jacobian.
                        ratio = measure_ratio(volumes[0], b, len(ids[0]),
                                              pressure*(b-volumes[0]), kt, False)
                        changed = [0]
            elif u < cp:
                move = "cell"
                # Symmetric in log V or log(V1/V2). The latter contributes
                # the product V1*V2 to the Jacobian at fixed total volume.
                delta = rng.uniform(-1, 1)
                v = (volumes[0]*np.exp(delta*p.log_volume_step) if logarithmic
                     else volumes[0]+delta*p.measure_step)
                if two and logarithmic:
                    v *= sum(volumes)/(v+volumes[1])
                for i, a in enumerate(volumes):
                    b = v if i == 0 else sum(volumes)-v
                    # Reject out-of-support proposals without resampling.
                    # Truncating the proposal itself would change its reverse ratio.
                    if b <= 0 or b < lower or b > upper:
                        changed.clear()
                        break
                    if not np.isfinite(b):
                        raise FloatingPointError("Nonfinite measure")
                    trial_cells[i][axes] *= (b/a)**(1/axes.sum())
                    ratio += measure_ratio(a, b, len(ids[i]), pressure*(b-a), kt,
                                           logarithmic)
                    changed.append(i)
            elif u < cp+tp:
                move = "transfer"
                i = int(rng.integers(2))
                j = 1-i
                if ids[i]:
                    k = int(rng.integers(len(ids[i])))
                    trial_ids[j].append(trial_ids[i].pop(k))
                    if rigid is not None:
                        rigid.rotate(trial_ids[j][-1], rng)
                    trial_xyz[i] = np.delete(xyz[i], k, axis=0)
                    trial_xyz[j] = np.vstack((xyz[j], rng.random(3)))
                    ratio = transfer_ratio(volumes[i], volumes[j], len(ids[i]),
                                           len(ids[j]), 0., kt)
                    changed = [i, j]
            else:
                i = int(rng.integers(len(ids))) if two else 0
                if ids[i]:
                    k = int(rng.integers(len(ids[i])))
                    if rigid is not None:
                        rigid.rotate(ids[i][k], rng)
                    dr = rng.uniform(-1, 1, 3)*p.translation_step
                    trial_xyz[i][k] += dr @ np.linalg.inv(cells[i])
                    trial_xyz[i][k, periodic] %= 1
                    changed = [i]
            trial_energy = energies.copy()
            for i in changed:
                trial_energy[i] = energy(i, trial_cells[i], trial_xyz[i], trial_ids[i])
            ratio = ratio-(sum(trial_energy)-sum(energies))/kt if changed else -np.inf
        attempts[move] = attempts.get(move, 0)+1
        if np.isnan(ratio):
            raise FloatingPointError("NaN acceptance ratio")
        if rng.random() < np.exp(min(0., ratio)):
            accepted[move] = accepted.get(move, 0)+1
            if vc:
                c, penalty = new_c, new_bias
                sg.current_structure = trial
                sg.current_energy += de
            else:
                cells, xyz, ids, energies = trial_cells, trial_xyz, trial_ids, trial_energy
        elif rigid is not None:
            rigid.offsets = offsets
        if step % p.sample_interval == 0 and step > p.equilibration_steps:
            if vc:
                rows.append([step, sg.current_energy, penalty, *c])
            else:
                volumes = [measure(a, periodic) for a in cells]
                row = [step, sum(energies), *volumes]
                if two:
                    if p.record_boxes:
                        boxes = []
                        for i in range(2):
                            box = build(i, cells[i], xyz[i], ids[i])
                            boxes.append(dict(
                                cell=cells[i].tolist(), centers=len(ids[i]),
                                center_ids=ids[i].copy(),
                                elements=list(box.elements) if box is not None else [],
                                fractional=(box.frac_coords.tolist()
                                            if box is not None else []),
                                atom_ids=(box.site_properties["workflow_atom_id"].tolist()
                                          if box is not None else []),
                            ))
                        frames.append(boxes)
                    row.extend([len(a) for a in ids])
                    row.extend([len(a)/v for a, v in zip(ids, volumes)])
                else:
                    row.extend([sum(energies)+pressure*volumes[0],
                                *np.linalg.norm(cells[0], axis=1)])
                if variable:
                    current = cells[0][periodic]
                    initial = struct.lattice[periodic]
                    if p.cell_shape == "independent":
                        transform = _row_stretches(current, initial, step)
                    else:
                        transform = current @ np.linalg.pinv(initial)
                    row.extend(transform[np.tril_indices(dim)])
                rows.append(row)
        if step % 1000 == 0 or step == journal.target:
            state = (dict(elements=list(sg.current_structure.elements),
                          current_energy=sg.current_energy) if vc else
                     dict(cells=[a.tolist() for a in cells], ids=ids,
                          xyz=[a.tolist() for a in xyz]))
            if rigid is not None:
                state["offsets"] = rigid.offsets.tolist()
            if p.record_boxes:
                state["frames"] = frames
            journal.commit(step=step, rng=rng.bit_generator.state, rows=rows,
                           attempts=attempts, accepted=accepted, **state)

    data = np.array(rows)
    stats = {name: chain_stats(values) for name, values in zip(cols[1:], data.T[1:])}
    report = dict(mode=mode, attempts=attempts, accepted=accepted, statistics=stats)
    if vc:
        report["covariance"] = np.atleast_2d(
            np.cov(data[:, 3:], rowvar=False, ddof=0)
        ).tolist() if len(rows) > 1 else None
    elif two:
        rho = data[:, 6:8]
        report["density_ordered_a3_inv"] = {
            "low": chain_stats(rho.min(axis=1)),
            "high": chain_stats(rho.max(axis=1)),
        }
        report["box_label_crossings"] = int(np.count_nonzero(
            np.diff(np.sign(rho[:, 0]-rho[:, 1]))))
    elif dim == 3:
        v, h = data[:, 2:4].T
        report["compressibility_gpa_inv"] = v.var()*160.2176634/(kt*v.mean())
        report["alpha_v_per_k"] = ((v-v.mean()) @ (h-h.mean()) /
                                   (len(v)*kt*p.temperature_k*v.mean()))
    final = sg.current_structure if vc else build(0, cells[0], xyz[0], ids[0])
    second = build(1, cells[1], xyz[1], ids[1]) if two else None
    np.savetxt(Path(f"{p.output_prefix}_samples.dat"), data, header=" ".join(cols))
    if p.record_boxes:
        atomic_dump_json(dict(temperature_k=p.temperature_k,
                              attempts=data[:, 0].astype(int).tolist(), frames=frames),
                         f"{p.output_prefix}_boxes.json")
    atomic_dump_json(report, f"{p.output_prefix}_summary.json")
    result = EnsembleResult(mode, data, cols, final, second, report)
    if p.auto_plot:
        result.plot(p.output_prefix)
    return result
