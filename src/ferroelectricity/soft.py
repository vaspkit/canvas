"""Select an unstable polar Gamma mode of the given reference structure."""

import numpy as np

from canvas.phonon.nac import WangNAC
from canvas.polarization.born import checked_nac
from canvas.polarization.lattice import gamma_response


def distortion(ref, potential, p, prefix):
    """Scale the eigenvector with the largest atomic shift as the amplitude."""
    if np.any(getattr(potential, "electric_field", 0)):
        raise ValueError("Polar soft-mode classification requires zero field")
    if hasattr(potential, "electric_response"):
        response = potential.electric_response(ref)
        nac = checked_nac(response["born_e"], response["dielectric"], [0, 0, 1])
    elif p.get("born_file"):
        nac = WangNAC.from_file(p["born_file"], [0, 0, 1])
    else:
        raise ValueError("Polar soft modes require mace_field or born_file")
    data, modes = gamma_response(ref, potential, nac, p["polar_displacement"], prefix)
    if data["fmax_ev_a"] > 1e-3:
        raise ValueError("Relax polar_reference before assigning soft modes")
    if not data["soft_modes"]:
        raise ValueError("No unstable polar mode at Gamma")
    index = p["soft_index"] or data["soft_modes"][0]
    if index not in data["soft_modes"]:
        raise ValueError(f"Select one of the polar instabilities {data['soft_modes']}")
    vector = modes[index - 1]
    # Fix the eigenvector sign without claiming a unique degenerate direction.
    sign = np.sign(vector.flat[np.abs(vector).argmax()])
    delta = sign * vector * p["soft_amplitude"] / np.linalg.norm(vector, axis=1).max()
    data.update(selected_mode=index, distortion_a=delta.tolist())
    return delta, data
