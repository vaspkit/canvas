"""Evaluate independent models sharing energy zeros and force conventions."""

import numpy as np

from canvas.potentials.base import BasePotential


def force_disagreement(forces: np.ndarray) -> np.ndarray:
    r"""Return per-atom vector population disagreement in eV/Angstrom.

    Input has shape (M, N, 3), with M >= 2 and N >= 1. The result is
    :math:`u_i = \sqrt{M^{-1}\sum_m \|F_{mi} - \overline{F}_i\|_2^2}`.
    All models must evaluate the same ordered geometry and physical target.
    """
    values = np.asarray(forces, dtype=np.float64)
    if (values.ndim != 3 or values.shape[0] < 2 or values.shape[1] < 1
            or values.shape[2] != 3 or not np.isfinite(values).all()):
        raise ValueError("Expected finite forces of shape (M >= 2, N >= 1, 3)")
    with np.errstate(over="ignore", invalid="ignore"):
        deviations = values - values.mean(axis=0)
        uncertainty = np.sqrt(np.mean(np.sum(deviations ** 2, axis=2), axis=0))
    if not np.isfinite(uncertainty).all():
        raise ValueError("Force disagreement is nonfinite")
    return uncertainty


class EnsemblePotential(BasePotential):
    """Use committee means for dynamics and expose population disagreement."""

    def __init__(self, members):
        super().__init__()
        from canvas.io.checkpoint import calculation_identity

        self.members = tuple(members)
        self.member_identities = [
            calculation_identity([], m, {}, "ensemble_member") for m in self.members
        ]
        if len(set(map(id, self.members))) < 2 or len(
            set(map(id, self.members))
        ) != len(self.members):
            raise ValueError("Supply at least two distinct committee members")

    def predict(self, struct, compute_forces=True, compute_stress=True):
        """Return means, energy spread and vector disagreement per atom."""

        values = [
            m.compute(
                struct.copy(),
                compute_forces=compute_forces,
                compute_stress=compute_stress,
            )
            for m in self.members
        ]
        energy, forces, stress = zip(*values)
        if not np.isfinite(energy).all():
            raise ValueError("Invalid committee energies")
        spread = {"energy_std_eV_atom": float(np.std(energy) / len(struct))}
        force = None
        if compute_forces:
            spread["force_std_eV_A"] = force_disagreement(np.stack(forces)).tolist()
            force = np.mean(forces, axis=0)
        sigma = None
        if compute_stress and not all(s is None for s in stress):
            if any(s is None for s in stress) or not np.isfinite(stress).all():
                raise ValueError("Inconsistent committee stress support")
            sigma = np.mean(stress, axis=0)
            spread["stress_std_eV_A3"] = np.std(stress, axis=0).tolist()
        return (float(np.mean(energy)), force, sigma), spread

    def compute(self, struct, compute_forces=True, compute_stress=True):
        """Return committee means in native CANVAS units."""
        return self.predict(struct, compute_forces, compute_stress)[0]
