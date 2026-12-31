"""Bounded in-memory inputs for trajectory analysis and short LJ protocols."""

from canvas.free_energy.exchange import replica_sampling
from canvas.md.field_analysis import (
    cooperative_hops, defect_evolution, heat_size_scan, hysteresis,
    interface_windows, shear_response, spatial_fields, surface_diffusion,
)
from canvas.md.impact import adaptive_md, deposit, irradiation_scan
from canvas.md.shock import hugoniostat, piston_drive, shear_drive, shock_balance

from .geometry import _cell, _lj


def adaptive_lj(structure, lj, velocities_m_s, duration_fs, *,
                max_step_fs=1., min_step_fs=1e-5, displacement_a=0.03,
                position_tol_a=1e-5, velocity_tol_m_s=1., energy_tol_ev=1e-5):
    """Conservative step doubling with explicit error bounds."""
    return adaptive_md(_cell(**structure), _lj(**lj), velocities_m_s, duration_fs,
                       max_step_fs=max_step_fs, min_step_fs=min_step_fs,
                       displacement_a=displacement_a, position_tol_a=position_tol_a,
                       velocity_tol_m_s=velocity_tol_m_s, energy_tol_ev=energy_tol_ev)


def irradiation_lj(structure, lj, atom, directions, energies_ev, duration_fs,
                   core_radius_a, *, max_step_fs=1.):
    """Screen the LJ core, then evaluate every direction-energy pair."""
    return irradiation_scan(_cell(**structure), _lj(**lj), atom, directions,
                            energies_ev, duration_fs, core_radius_a,
                            max_step_fs=max_step_fs)


def deposit_lj(structure, lj, velocities_m_s, injections, steps, timestep_fs):
    """Schedule atom arrivals on a periodic slab."""
    return deposit(_cell(**structure), _lj(**lj), velocities_m_s, injections,
                   steps, timestep_fs)


def shear_lj(structure, lj, velocities_m_s, lower, upper, speed_m_s,
             timestep_fs, steps):
    """Impose planar Couette flow on a finite slab."""
    return shear_drive(_cell(**structure), _lj(**lj), velocities_m_s,
                       lower, upper, speed_m_s, timestep_fs, steps)


def piston_lj(structure, lj, velocities_m_s, piston_ids, speed_m_s, timestep_fs, steps):
    """Run the explicit piston protocol."""
    return piston_drive(_cell(**structure), _lj(**lj), velocities_m_s,
                        piston_ids, speed_m_s, timestep_fs, steps)


def hugoniostat_lj(structure, lj, reference, velocities_m_s, normal, steps,
                   timestep_fs, tolerance_ev=1e-7):
    """Project a compressed state, without assuming wave stationarity."""
    return hugoniostat(_cell(**structure), _lj(**lj), reference, velocities_m_s,
                       normal, steps, timestep_fs, tolerance_ev)


TOOLS = {func.__name__: func for func in (
    adaptive_lj, irradiation_lj, deposit_lj, piston_lj, hugoniostat_lj,
    shock_balance, interface_windows, heat_size_scan, hysteresis, shear_response,
    surface_diffusion, shear_lj,
    cooperative_hops, defect_evolution, spatial_fields, replica_sampling,
)}
