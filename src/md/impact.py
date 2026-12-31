"""Fixed-cell impact dynamics. Cartesian distances in Å, times in fs."""

import numpy as np

from canvas.constants import AMU_TO_EV_FS2_PER_ANG2
from canvas.core.response_fit import finite_array
from canvas.core.structure import Structure
from canvas.potentials.empirical.lennard_jones import LennardJonesPotential

from ._geometry import min_image
from .base import copy_md_structure
from .events import cascade_damage, displacement_bounds
from .nve import VelocityVerlet


def _initial(structure, potential, velocities_m_s, timestep_fs, *, com=False):
    v = finite_array(velocities_m_s, 2)
    if v.shape != (structure.num_atoms, 3) or not 0 < timestep_fs < np.inf:
        raise ValueError("Expected Cartesian velocities (N,3) and positive timestep")
    md = VelocityVerlet(copy_md_structure(structure, structure.pbc), potential, timestep_fs, fix_com=com)
    if md._motion is not None:
        raise ValueError("Impact protocols require unconstrained particles")
    md.velocities[:] = v * 1e-5
    md.run(0)
    return md


def adaptive_md(structure, potential, velocities_m_s, duration_fs, *,
                max_step_fs=1., min_step_fs=1e-5, displacement_a=0.03,
                position_tol_a=1e-5, velocity_tol_m_s=1., energy_tol_ev=1e-5):
    """Step-double Verlet on a conservative PES. Never interpolate a collision.

    Accept the two half steps only when full vs half-step differences, drift
    per atom of total energy and maximum excursion obey all four bounds.
    The displacement bound is measured from the last accepted frame.
    """
    limits = finite_array([duration_fs, min_step_fs, max_step_fs, displacement_a,
                           position_tol_a, velocity_tol_m_s, energy_tol_ev], 1)
    if min(limits) <= 0 or min_step_fs > max_step_fs:
        raise ValueError("Require positive ordered step sizes and error bounds")
    md = _initial(structure, potential, velocities_m_s, max_step_fs)
    time, xyz, vel = [0.], [md.positions.copy()], [md.velocities.copy()]
    energy, errors = [md.get_conserved_quantity()], []
    rejected = 0
    h = max_step_fs
    while time[-1] < duration_fs:
        h = min(h, duration_fs - time[-1])
        forces = md.forces.copy()
        md.dt = h
        md.step()
        full, speed = md.positions.copy(), md.velocities.copy()
        md.positions[:], md.velocities[:], md.forces[:] = xyz[-1], vel[-1], forces
        md.dt = h / 2
        md.step()
        mid = md.positions.copy()
        md.step()
        total = md.get_conserved_quantity()
        err = np.array([
            np.linalg.norm(np.array([mid, md.positions])-xyz[-1], axis=-1).max(),
            np.linalg.norm(full-md.positions, axis=1).max(),
            np.linalg.norm(speed-md.velocities, axis=1).max()*1e5,
            abs(total-energy[-1])/len(full),
        ])
        ratio = np.max(err / limits[3:])
        if not np.isfinite(ratio) or time[-1] + h == time[-1]:
            raise ValueError("Nonfinite trial or timestep underflow")
        if ratio > 1:
            if h <= min_step_fs:
                raise ValueError("Collision unresolved at minimum timestep")
            md.positions[:], md.velocities[:], md.forces[:] = xyz[-1], vel[-1], forces
            rejected += 1
            h = max(min_step_fs, h/2)
            continue
        time.append(time[-1]+h)
        errors.append(err)
        xyz.append(md.positions.copy())
        vel.append(md.velocities.copy())
        energy.append(total)
        if ratio < 0.1:
            h = min(max_step_fs, 2*h)
    return dict(time_fs=time, positions_a=np.array(xyz),
                velocities_m_s=np.array(vel)*1e5, energy_ev=energy,
                trials_rejected=rejected, evaluations=1+3*(rejected+len(errors)),
                max_errors=np.max(errors, axis=0))


def irradiation_scan(structure, potential, atom, directions, energies_ev,
                     duration_fs, core_radius_a, *, max_step_fs=1.):
    """Kick a stationary LJ lattice and bracket surviving Frenkel pairs.

    The monotonic shifted repulsive core check is a numerical prerequisite
    only. It does not make a 12-6 potential a calibrated radiation model.
    """
    if not isinstance(potential, LennardJonesPotential):
        raise ValueError("Only a screened LJ test fixture is supported")
    r = core_radius_a
    if not 0 < r < potential.sigma < potential.cutoff:
        raise ValueError("Require a repulsive core below sigma and the cutoff")
    # U(r) - U(rc); dU/dr < 0 on the screened interval r <= sigma.
    x, c = (potential.sigma/r)**6, (potential.sigma/potential.cutoff)**6
    barrier = 4*potential.epsilon*(x*(x-1)-c*(c-1))
    e = finite_array(energies_ev, 1)
    if (type(atom) is not int or not 0 <= atom < structure.num_atoms
            or len(e) < 2 or e[0] <= 0 or np.any(np.diff(e) <= 0)
            or e[-1] >= barrier or not 0 < duration_fs < np.inf):
        raise ValueError("Check PKA index, duration and core coverage for ordered energies")
    sites = np.asarray(structure.cartesian_coords)
    mass = structure.masses[atom]*AMU_TO_EV_FS2_PER_ANG2
    cell, pbc = np.asarray(structure.lattice), structure.pbc
    rows = []
    for d in finite_array(directions, 2):
        if d.shape != (3,) or not np.linalg.norm(d):
            raise ValueError("Use nonzero Cartesian directions")
        runs = []
        for energy in e:
            v = np.zeros_like(sites, float)
            v[atom] = 1e5*np.sqrt(2*energy/mass)*d/np.linalg.norm(d)
            out = adaptive_md(structure, potential, v, duration_fs,
                              max_step_fs=max_step_fs)
            xyz = out["positions_a"]
            i, j = np.triu_indices(len(sites), 1)
            if len(i):
                delta = min_image((xyz[:, i]-xyz[:, j]).reshape(-1, 3), cell, pbc)
                if np.min(np.linalg.norm(delta, axis=1)) < r:
                    raise ValueError("Encounter inside the screened core radius")
            damage = cascade_damage(xyz, cell, pbc, sites, 1.)
            damage.update(time_fs=out["time_fs"], observation_fs=duration_fs,
                          energy_ev=energy, peak=max(damage["vacancies"]),
                          evaluations=out["evaluations"])
            runs.append(damage)
        row = displacement_bounds(d, e, [x["residual_pairs"] for x in runs], duration_fs)
        rows.append(dict(**row, runs=runs))
    return dict(core_barrier_ev=barrier, directions=rows, calibrated=False)


def deposit(structure, potential, velocities_m_s, injections, steps, timestep_fs):
    """Inject particles at integer steps before the kick, preserving atom IDs.

    Track unwrapped lateral MSD at equal age since arrival. The incident
    flux counts all insertions, including subsequent desorption.
    """
    if (list(structure.pbc) != [True, True, False] or not injections
            or type(steps) is not int or steps < 1):
        raise ValueError("Require a slab periodic in a,b and scheduled injections")
    cell = np.asarray(structure.lattice)
    normal = np.cross(*cell[:2])
    area = np.linalg.norm(normal)
    normal /= area
    schedule = {}
    for row in injections:
        step = row["step"]
        data = finite_array([row["position_a"], row["velocity_m_s"]], 2)
        if (type(step) is not int or not 0 <= step < steps or data.shape != (2, 3)
                or data[1] @ normal >= 0):
            raise ValueError("Require incidence toward the negative slab normal")
        schedule.setdefault(step, []).append(row)
    md = _initial(structure, potential, velocities_m_s, timestep_fs)
    traces = []
    for step in range(steps):
        if step in schedule:
            rows = schedule[step]
            for k, row in enumerate(rows):
                traces.append(dict(atom=len(md.positions)+k, step=step,
                                   origin_a=row["position_a"], lateral_msd_a2=[0.],
                                   unwrapped_a=[row["position_a"]]))
            pos = np.vstack([md.positions, *[r["position_a"] for r in rows]])
            v = np.vstack([md.velocities*1e5, *[r["velocity_m_s"] for r in rows]])
            new = Structure._from_native(
                lattice=cell, elements=list(md.structure.elements)+
                [r["element"] for r in rows], frac_coords=pos @ np.linalg.inv(cell),
                pbc=structure.pbc,
            )
            md = _initial(new, potential, v, timestep_fs)
        md.step()
        for trace in traces:
            dr = md.positions[trace["atom"]]-trace["origin_a"]
            trace["unwrapped_a"].append(md.positions[trace["atom"]].copy())
            lateral = dr - (dr @ normal)*normal
            trace["lateral_msd_a2"].append(float(lateral @ lateral))
    ages = np.arange(max(len(x["lateral_msd_a2"]) for x in traces))
    by_age = [[x["lateral_msd_a2"][i] for x in traces
               if i < len(x["lateral_msd_a2"])] for i in ages]
    return dict(incident_m2_s=len(traces)*1e35/(area*steps*timestep_fs),
                age_fs=ages*timestep_fs, counts=list(map(len, by_age)),
                lateral_msd_a2=list(map(np.mean, by_age)), tracks=traces,
                positions_a=md.positions, elements=md.structure.elements)
