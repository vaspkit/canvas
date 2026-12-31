"""Finite monatomic crystal in the Einstein molecule convention."""

import numpy as np

from canvas.constants import AMU_TO_KG, EV_TO_JOULE, PLANCK_CONSTANT_SI


def release_anchor(params, data, kt):
    """Restore translations and the anchor momentum of an equivalent-site solid."""
    n = params["site_count"]
    volume = params["volume_a3"]
    mass = params["anchor_mass_amu"]
    if type(n) is not int or n < 2 or len(params["reference_thz"]) != 3 * (n - 1):
        raise ValueError("Need site_count >= 2 and 3(N-1) pinned frequencies.")
    if any(
        type(x) not in (float, int) or not np.isfinite(x) or x <= 0
        for x in (volume, mass)
    ):
        raise ValueError("Supply positive volume_a3 and anchor_mass_amu.")
    wavelength = (
        1e10
        * PLANCK_CONSTANT_SI
        / np.sqrt(2 * np.pi * mass * AMU_TO_KG * kt * EV_TO_JOULE)
    )
    correction = -kt * np.log(volume / (n * wavelength**3))
    total = data["pinned_free_energy_ev"] + correction
    data.update(
        site_count=n,
        volume_a3=volume,
        thermal_wavelength_a=wavelength,
        anchor_correction_ev=correction,
        absolute_free_energy_ev=total,
        free_energy_ev_atom=total / n,
    )
    if params["size_series"]:
        rows = np.asarray(params["size_series"])
        if (
            rows.ndim != 2
            or rows.shape[1] != 2
            or rows.dtype.kind not in "iuf"
            or not np.isfinite(rows).all()
        ):
            raise ValueError("Supply additional [N, absolute F/N in eV] pairs.")
        sizes, energies = np.vstack((rows, [n, total / n])).T
        if (
            len(set(sizes)) != len(sizes)
            or np.any(sizes < 2)
            or np.any(sizes != np.floor(sizes))
        ):
            raise ValueError(
                "Size extrapolation requires distinct integer site counts >= 2."
            )
        fit = np.polyfit(1 / sizes, energies, 1)
        data.update(
            infinite_size_ev_atom=fit[1],
            size_slope_ev=fit[0],
            size_residuals_ev_atom=(energies - np.polyval(fit, 1 / sizes)).tolist(),
        )


def ordered_crystal(elements, sublattices, masses_amu, anchor, volume_a3, spring_ev_a2,
                    kt_ev, pinned_delta_ev, site_history):
    """Release an anchor in a fully ordered crystal with labelled sites.

    Sublattices must index distinct translational orbits with equal populations.
    Pinned delta is the integrated target minus Einstein-reference free energy.
    Each history row gives the current site index for each atom.
    """
    from canvas.constants import AMU_TO_EV_FS2_PER_ANG2

    masses = np.asarray(masses_amu,float)
    sites = np.asarray(site_history)
    labels, counts = np.unique(sublattices,return_counts=True)
    n = len(elements)
    if (n < 2 or len(sublattices) != n or len(set(counts)) != 1 or masses.shape != (n,)
            or not np.isfinite(masses).all() or min(masses) <= 0 or not 0 <= anchor < n
            or not np.isfinite([volume_a3,spring_ev_a2,kt_ev,pinned_delta_ev]).all()
            or min(volume_a3,spring_ev_a2,kt_ev) <= 0):
        raise ValueError("Require equivalent translational copies, masses and physical reference inputs.")
    for label in labels:
        group = np.flatnonzero(np.asarray(sublattices) == label)
        if len({(elements[i], masses[i]) for i in group}) != 1:
            raise ValueError("Translation-equivalent sites must have matching identities.")
    if (sites.ndim != 2 or sites.shape[1] != n or not len(sites)
            or not np.all(sites == np.arange(n))):
        raise ValueError("Cross-site exchange or absent identity ends this pinned integration segment.")
    freq = np.sqrt(spring_ev_a2/(masses*AMU_TO_EV_FS2_PER_ANG2))*1e3/(2*np.pi)
    pinned = np.repeat(np.delete(freq,anchor),3)
    ref = kt_ev*np.log(PLANCK_CONSTANT_SI/EV_TO_JOULE*1e12*pinned/kt_ev).sum()
    wavelength = 1e10*PLANCK_CONSTANT_SI/np.sqrt(2*np.pi*masses[anchor]*AMU_TO_KG*kt_ev*EV_TO_JOULE)
    correction = -kt_ev*np.log(volume_a3/(counts[0]*wavelength**3))
    total = ref+pinned_delta_ev+correction
    return dict(reference_thz=pinned.tolist(), pinned_reference_ev=ref,
                anchor_correction_ev=correction, absolute_free_energy_ev=total,
                free_energy_ev_atom=total/n, translation_count=int(counts[0]))
