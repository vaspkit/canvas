"""Registered in-memory thermal, mechanical and field-response analyses."""

from canvas.acoustics.layers import layered_sh
from canvas.anharmonic.event_transport import event_transport
from canvas.dislocation.core_motion import glide_mobility, relax_core
from canvas.ferroelectricity.wall_kinetics import wall_kinetics
from canvas.fracture.tip import crack_front
from canvas.hydrogen.stress import stressed_separation
from canvas.interface.continuum import relax_registry
from canvas.phonon.boundary_spectrum import locate_nodes, surface_spectrum
from canvas.piezoelectricity.boundaries import rotated_response
from canvas.polarization.nonlinear import nonlinear_dielectric
from canvas.qha.thermoelastic import thermoelastic_tensor
from canvas.sscha.stability import centroid_stability
from canvas.vibronic.mixing import thermal_emission

from .geometry import _cell, _lj


def relax_core_lj(structure, lj, mobile, *, force_tol=1e-6, max_iters=300):
    """Constrained LJ relaxation without file paths or executable inputs."""
    return relax_core(_cell(**structure), _lj(**lj), mobile,
                      force_tol=force_tol, max_iters=max_iters)


TOOLS = {func.__name__: func for func in (
    thermoelastic_tensor, centroid_stability, locate_nodes, surface_spectrum,
    event_transport, thermal_emission, relax_core_lj, glide_mobility,
    crack_front, stressed_separation, wall_kinetics, rotated_response,
    nonlinear_dielectric, layered_sh, relax_registry,
)}
