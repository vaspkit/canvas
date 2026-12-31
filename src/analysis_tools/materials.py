"""File-free materials analyses exported to the shared request handler."""

from canvas.battery.competition import chemical_expansion, insertion_orbits
from canvas.eos.pressure import fit_joint_bm3, pressure_sampling
from canvas.fracture.mixed import indentation
from canvas.gsfe.sliding import path_resistance
from canvas.hydrogen.separation import separation_work
from canvas.interface.tracking import grain_motion
from canvas.surface.reconstruction import conditional_shape
from canvas.hydrogen.desorption import thermal_desorption
from canvas.interface.matching import boundary_motion, shared_matches
from canvas.phase.competition import composition_equilibrium, precursor_routes
from canvas.phase.synthesis import reaction_chains
from canvas.potentials.dft.qe_audit import audit_scf
from canvas.segregation.occupancy import equilibrium
from canvas.soec.response import internal_relaxation, pressure_stability, texture_average
from canvas.soec.texture import orientation_texture
from canvas.surface.thermodynamics import adsorption_states, contact_angle, surface_envelope
from canvas.tensile.bending import bending_rigidity
from canvas.tensile.cyclic import defect_cycles, periodic_modulus, switching_history
from canvas.tensile.cyclic import master_curve
from canvas.tensile.events import event_windows
from canvas.toec.waves import acoustoelastic
from canvas.train.holdout import holdout_errors
from canvas.train.transfer import compare_field_runs


def joint_pressure(volumes, energies, pressure_gpa, *, energy_scale_ev,
                   pressure_scale_gpa, targets_gpa):
    """Expose fit diagnostics and stable-branch pressure suggestions in one record."""
    result = fit_joint_bm3(
        volumes, energies, pressure_gpa, energy_scale_ev=energy_scale_ev,
        pressure_scale_gpa=pressure_scale_gpa,
    )
    return dict(fit=result.fitted_params, residuals=result.all_models_summary["bm3"],
                targets=pressure_sampling(result, targets_gpa))


TOOLS = {
    "holdout_errors": holdout_errors,
    "joint_pressure": joint_pressure,
    "event_windows": event_windows,
    "internal_relaxation": internal_relaxation,
    "bending_rigidity": bending_rigidity,
    "pressure_stability": pressure_stability,
    "composition_equilibrium": composition_equilibrium,
    "shared_matches": shared_matches,
    "surface_envelope": surface_envelope,
    "adsorption_states": adsorption_states,
    "insertion_orbits": insertion_orbits,
    "path_resistance": path_resistance,
    "texture_average": texture_average,
    "contact_angle": contact_angle,
    "site_equilibrium": equilibrium,
    "switching_history": switching_history,
    "precursor_routes": precursor_routes,
    "boundary_motion": boundary_motion,
    "chemical_expansion": chemical_expansion,
    "acoustoelastic": acoustoelastic,
    "periodic_modulus": periodic_modulus,
    "indentation": indentation,
    "audit_scf": audit_scf,
    "thermal_desorption": thermal_desorption,
    "defect_cycles": defect_cycles,
    "compare_field_runs": compare_field_runs,
    "orientation_texture": orientation_texture,
    "reaction_chains": reaction_chains,
    "master_curve": master_curve,
    "conditional_shape": conditional_shape,
    "separation_work": separation_work,
    "grain_motion": grain_motion,
}
