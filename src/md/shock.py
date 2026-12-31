"""Uniaxial compressed endpoints and a separate planar shock diagnostic."""

import numpy as np

from canvas.constants import AMU_TO_KG, EV_PER_ANGSTROM_CUBED_TO_GPA, EV_TO_JOULE
from canvas.core.response_fit import finite_array

from .events import hugoniot
from .impact import _initial


def hugoniostat(structure, potential, reference, velocities_m_s, normal,
                steps, timestep_fs, tolerance_ev=1e-7):
    """Project thermal velocities onto the Hugoniot at imposed compression.

    For a unit Cartesian normal n, Pnn = Pc + s² Pk (compression positive).
    With dV = V0 - V per atom, solve
    s² (K - Pk dV/2) = E0 - U + (P0 + Pc) dV/2
    in eV, Å³ and eV/Å³. No projection is made onto a negative kinetic
    energy or a singular denominator. This constraint cannot certify a wave.
    """
    ref = finite_array(reference, 1)
    n = finite_array(normal, 1).copy()
    if (ref.shape != (3,) or n.shape != (3,) or not np.linalg.norm(n)
            or type(steps) is not int or steps < 1 or not all(structure.pbc)):
        raise ValueError("Supply [GPa, Å³/atom, eV/atom], normal, steps and 3D PBC")
    n /= np.linalg.norm(n)
    md = _initial(structure, potential, velocities_m_s, timestep_fs, com=True)
    count = len(md.positions)
    volume = md.get_volume()/count
    delta = ref[1]-volume
    if delta <= 0:
        raise ValueError("Supply a precompressed cell")
    rows, scales = [], []
    for _ in range(steps):
        md.step()
        pc = -n @ md.stress_tensor_ev_per_ang3 @ n
        pk = n @ md.get_pressure_tensor_ev_ang3() @ n - pc
        denom = md.get_kinetic_energy()/count - pk*delta/2
        target = (ref[2]-md.potential_energy/count
                  + (ref[0]/EV_PER_ANGSTROM_CUBED_TO_GPA+pc)*delta/2)
        if denom <= 0 or target <= 0:
            raise ValueError("No positive thermal projection at this compression")
        scales.append(np.sqrt(target/denom))
        md.velocities *= scales[-1]
        p = n @ md.get_pressure_tensor_ev_ang3() @ n
        rows.append([p*EV_PER_ANGSTROM_CUBED_TO_GPA, volume,
                     md.get_conserved_quantity()/count])
    check = hugoniot(ref, rows, np.mean(md.masses_amu), tolerance_ev)
    return dict(states=rows, scales=scales, residual_ev=check["residual_ev"],
                compressed_on_locus=check["accepted"], positions_a=md.positions,
                velocities_m_s=md.velocities*1e5, explicit_wave=False)


def shock_balance(time_ps, depth_a, speed_m_s, threshold_m_s, reference,
                  downstream, mass_amu, relative_tol, tolerance_ev=1e-7, *,
                  storage_w_m2=None):
    """Track a single right-moving front on an unwrapped lab grid.

    Rows downstream are [Pnn GPa, volume Å³/atom, internal eV/atom, u m/s].
    Reference is at rest. In the front frame w=Us-u, mass flux is rho*w,
    momentum flux is P+rho*w², energy flux is j*(e/m+w²/2)+P*w.
    Storage is dE/(A dt) in the same moving control volume. Without
    conductive flux data the balance describes adiabatic end states only.
    """
    t = finite_array(time_ps, 1)
    grid = np.asarray(depth_a, float)
    velocity = finite_array(speed_m_s, 2)
    states = finite_array(downstream, 2)
    if grid.ndim == 1:
        grid = np.broadcast_to(grid, velocity.shape)
    if (len(t) < 6 or len(velocity) != len(t) or velocity.shape != grid.shape
            or not np.isfinite(grid).all()
            or states.shape != (len(t), 4) or np.any(np.diff(grid) <= 0)
            or np.any(np.diff(t) <= 0) or not 0 < relative_tol < 1
            or not 0 < threshold_m_s < np.inf):
        raise ValueError("Supply matched ordered space-time profiles and positive bounds")
    front = []
    for x, v in zip(grid, velocity):
        hit = np.flatnonzero(np.diff((v >= threshold_m_s).astype(int)))
        if len(hit) != 1 or v[0] < threshold_m_s:
            raise ValueError("No unique descending front in the selected region")
        i = hit[0]
        front.append(x[i]+(x[i+1]-x[i])*(v[i]-threshold_m_s)/(v[i]-v[i+1]))
    audit = hugoniot(reference, states[:, :3], mass_amu, tolerance_ev,
                     front_time_ps=t, front_a=front)
    speed = audit["front_m_s"]
    if speed <= 0:
        raise ValueError("A right-moving shock must have positive speed")
    storage = (np.zeros_like(t) if storage_w_m2 is None
               else finite_array(storage_w_m2, 1))
    if storage.shape != t.shape:
        raise ValueError("Supply moving-volume storage per frame")
    mass = mass_amu * AMU_TO_KG

    def flux(p, v, energy, u):
        w = speed-u
        j = mass*w/(v*1e-30)
        return j, p*1e9+j*w, j*(energy*EV_TO_JOULE/mass+w*w/2)+p*1e9*w

    upstream = flux(*reference, 0.)
    downstream_flux = flux(*states.T)
    residual = np.asarray(upstream) - np.column_stack(downstream_flux)
    residual[:, 2] -= storage
    # Normalize using incoming mechanical scales, independent of the
    # arbitrary energy origin. Subtract the upstream internal-energy flux.
    residual[:, 2] -= residual[:, 0]*reference[2]*EV_TO_JOULE/mass
    relative = residual / (upstream[0]*np.array([1, speed, speed**2]))
    mean = states[:, :3].mean(axis=0, keepdims=True)
    mean_check = hugoniot(reference, mean, mass_amu, tolerance_ev)
    blocks = []
    for ids in np.array_split(np.arange(len(t)), 2):
        blocks.append(dict(speed_m_s=np.polyfit(t[ids], np.array(front)[ids], 1)[0]*100,
                           state=states[ids].mean(axis=0),
                           residual_ev=audit["residual_ev"][ids].mean(),
                           relative_flux=relative[ids].mean(axis=0)))
    stable = all(abs(b["speed_m_s"]/speed-1) <= relative_tol and
                 max(abs(b["relative_flux"])) <= relative_tol for b in blocks)
    return dict(front_a=front, speed_m_s=speed, blocks=blocks, flux_residual=residual,
                storage_measured=storage_w_m2 is not None,
                residual_ev=audit["residual_ev"], accepted=audit["accepted"],
                mean_state=mean[0], mean_state_residual_ev=mean_check["residual_ev"][0],
                mean_state_accepted=mean_check["accepted"][0],
                candidate=stable and bool(mean_check["accepted"][0]) and
                bool(audit["accepted"].all()) and
                bool(np.all((states[:, 3] > 0) & (states[:, 3] < speed))))


def piston_drive(structure, potential, velocities_m_s, piston_ids, speed_m_s,
                 timestep_fs, steps):
    """Drive a rigid lower slab along a×b, retaining free atoms' Verlet kicks.

    Work on the sample is -∫ F_piston · dr by trapezoidal quadrature.
    Track E(t)-E(0)-W(t) separately from a downstream Hugoniot residual.
    """
    ids = np.asarray(piston_ids)
    if (list(structure.pbc) != [True, True, False] or ids.dtype.kind not in "iu"
            or ids.ndim != 1 or not 0 < len(ids) < structure.num_atoms
            or len(np.unique(ids)) != len(ids) or ids.min() < 0
            or ids.max() >= structure.num_atoms or not 0 < speed_m_s < np.inf
            or type(steps) is not int or steps < 1):
        raise ValueError("Use a nonempty piston subset in an a,b periodic slab")
    md = _initial(structure, potential, velocities_m_s, timestep_fs)
    n = np.cross(*md.cell[:2])
    n /= np.linalg.norm(n)
    return _drive(md, ids, n*speed_m_s*1e-5, steps)


def shear_drive(structure, potential, velocities_m_s, lower, upper, speed_m_s,
                timestep_fs, steps):
    """Unthermostatted transient Couette flow between rigid counter-moving walls.

    Positive speed moves the upper plate along a. Project wall reactions
    onto a/|a| and divide their difference by twice the physical face area.
    This signed traction is not an equilibrated viscosity.
    """
    lo, hi = np.asarray(lower), np.asarray(upper)
    if (list(structure.pbc) != [True, True, False] or
            any(i.ndim != 1 or not i.size or i.dtype.kind not in "iu"
                or i.min() < 0 or i.max() >= structure.num_atoms for i in (lo, hi))
            or type(steps) is not int or steps < 1 or not np.isfinite(speed_m_s)
            or not speed_m_s):
        raise ValueError("Specify two moving layers and a finite nonzero speed")
    ids = np.concatenate([lo, hi])
    if len(np.unique(ids)) != len(ids) or len(ids) >= structure.num_atoms:
        raise ValueError("Use disjoint wall atoms with a free interior")
    md = _initial(structure, potential, velocities_m_s, timestep_fs)
    t = md.cell[0]/np.linalg.norm(md.cell[0])
    area = np.cross(*md.cell[:2])
    if np.max(md.positions[lo] @ area) >= np.min(md.positions[hi] @ area):
        raise ValueError("Lower wall must precede the upper wall along a cross b")
    sign = np.where(np.arange(len(ids)) < len(lo), -1., 1.)
    data = _drive(md, ids, sign[:, None]*t*speed_m_s*1e-5, steps)
    forces = data.pop("reaction_ev_a")
    data["traction_gpa"] = ((forces @ t) @ sign)*EV_PER_ANGSTROM_CUBED_TO_GPA/(
        2*np.linalg.norm(area))
    return data


def _drive(md, ids, v, steps):
    """Apply a prescribed drift and integrate the external work in eV."""
    md.velocities[ids] = v
    reactions = [-md.forces[ids]]
    xyz, speeds = [md.positions.copy()], [md.velocities.copy()]
    work, energy = [0.], [md.get_conserved_quantity()]
    for _ in range(steps):
        md.forces[ids] = 0.
        md.step()
        md.velocities[ids] = v
        reactions.append(-md.forces[ids])
        work.append(work[-1]+.5*np.sum((reactions[-2]+reactions[-1])*v)*md.dt)
        energy.append(md.get_conserved_quantity())
        xyz.append(md.positions.copy())
        speeds.append(md.velocities.copy())
    return dict(time_fs=np.arange(steps+1)*md.dt, positions_a=np.array(xyz),
                velocities_m_s=np.array(speeds)*1e5, work_ev=work, energy_ev=energy,
                reaction_ev_a=np.asarray(reactions),
                energy_error_ev=np.array(energy)-energy[0]-work)
