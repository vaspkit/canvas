"""Central-difference checks and phonon-compatible Born tensor output."""

from pathlib import Path

import numpy as np

from canvas.phonon.nac import WangNAC
from canvas.potentials.mlip.mace_field import EPSILON_0

COULOMB = 1.0 / (4 * np.pi * EPSILON_0)


def checked_nac(born, dielectric, direction, factor=COULOMB):
    """Project charge neutrality and retain the unprojected tensors separately."""
    eps = np.asarray(dielectric, dtype=float)
    if (
        not np.isfinite(eps).all()
        or not np.isfinite(born).all()
        or not np.allclose(eps, eps.T, atol=1e-6, rtol=1e-6)
        or np.min(np.linalg.eigvalsh(eps)) <= 0
    ):
        raise ValueError("NAC needs finite charges and symmetric positive permittivity")
    return WangNAC(
        factor,
        (eps + eps.T) / 2,
        born - born.mean(axis=0),
        np.asarray(direction, dtype=float),
    )


def write_born(path, nac):
    """Export one full Cartesian tensor per site, in input atom order."""
    with Path(path).open("w", encoding="ascii") as stream:
        stream.write(f"{nac.factor:.17g}\n")
        for tensor in (nac.dielectric, *nac.born):
            stream.write(" ".join(f"{x:.17g}" for x in tensor.flat) + "\n")


def verify_response(struct, potential, response, displacement, step):
    """Differentiate P(R), F(E), P(E) and electric enthalpy independently."""
    if not hasattr(potential, "at_field"):
        raise ValueError("Verification requires native MACE-Field")
    if getattr(potential, "dtype", None) == "float32":
        raise ValueError("Use tensor_dtype=float64 for finite-difference checks")
    z = np.empty_like(response["born_e"], dtype=float)
    force_z = np.empty_like(z)
    bulk = all(struct.pbc)
    key = "polarization_e_a2" if bulk else "dipole_e_a"
    volume = struct.volume if bulk else 1.0
    eps = np.eye(3) if bulk else np.zeros((3, 3))
    polarization = np.empty(3)
    field = np.array(potential.electric_field)
    for j, axis in enumerate(np.eye(3)):
        for atom in range(struct.num_atoms):
            values = []
            for sign in (-1, 1):
                image = struct.copy()
                xyz = image.cartesian_coords.copy()
                xyz[atom] += sign * displacement * axis
                image.cartesian_coords = xyz
                values.append(potential.electric_response(image, tensors=False)[key])
            z[atom, :, j] = volume * (values[1] - values[0]) / (2 * displacement)
        minus, plus = [field + sign * step * axis for sign in (-1, 1)]
        a, b = [potential.at_field(struct, f) for f in (minus, plus)]
        force_z[:, j, :] = (b["forces"] - a["forces"]) / (2 * step)
        polarization[j] = (a["energy_ev"] - b["energy_ev"]) / (2 * step * volume)
        p, q = [
            potential.at_field(struct, f, response=True)[key]
            for f in (minus, plus)
        ]
        eps[:, j] += (q - p) / (2 * step * (EPSILON_0 if bulk else 1.0))
    checks = {}
    for name, measured, key in (
        ("displacement_born_e", z, "born_e"),
        ("field_born_e", force_z, "born_e"),
        (
            "field_dielectric" if bulk else "field_polarizability_e_a2_v",
            eps,
            "dielectric" if bulk else "polarizability_e_a2_v",
        ),
        ("enthalpy_" + key, polarization, key),
    ):
        checks[name] = dict(
            values=measured.tolist(),
            max_abs_error=float(np.max(abs(measured - response[key]))),
        )
    return dict(displacement_a=displacement, field_step_v_a=step, checks=checks)
