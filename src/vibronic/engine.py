"""Zero-temperature emission in the displaced parallel harmonic model."""

import numpy as np
from scipy.constants import atomic_mass, hbar, elementary_charge
from scipy.stats import poisson


def emission(data):
    """Project aligned displacements onto a shared orthonormal vibrational basis."""
    g, e = data["ground"], data["excited"]
    if "site_ids" in g or "site_ids" in e:
        if (g.get("site_ids") != e.get("site_ids")
                or len(set(g["site_ids"])) != len(g["elements"])
                or len(g["site_ids"]) != len(g["elements"])):
            raise ValueError("Use matching ordered, unique atom IDs.")
    if "excited_harmonic" in data:
        from .mixing import mixed_emission

        return mixed_emission(data)
    if (not g["source"] or not e["source"] or not g["energy_reference"]
            or g["energy_reference"] != e["energy_reference"]
            or g["elements"] != e["elements"] or g["charge"] != e["charge"]
            or any(row["spin"] is None for row in (g,e))
            or not data["common_harmonic_source"] or type(data["include_zpe"]) is not bool):
        raise ValueError("Supply matched states with charge, spin, common basis and energy reference.")
    masses, basis, freq, a, b = [np.asarray(x, float) for x in (
        data["masses_amu"], data["mass_weighted_modes"], data["frequencies_thz"],
        g["positions_a"], e["positions_a"])]
    n = len(g["elements"])
    if (masses.shape != (n,) or not n or (masses<=0).any() or freq.ndim != 1 or not len(freq)
            or (freq<=0).any() or basis.shape != (len(freq),n,3) or a.shape != (n,3)
            or b.shape != a.shape or not all(np.isfinite(x).all() for x in (masses,basis,freq,a,b))
            or not np.allclose(np.einsum("mij,nij->mn",basis,basis), np.eye(len(freq)),
                               atol=1e-8, rtol=0)):
        raise ValueError("Require positive common frequencies, masses and orthonormal modes.")
    delta = b-a
    delta -= np.average(delta, weights=masses, axis=0)
    y = np.sqrt(masses)[:, None]*delta
    q = np.einsum("mij,ij->m", basis, y)
    if not np.allclose(np.einsum("m,mij->ij",q,basis), y, atol=1e-8, rtol=0):
        raise ValueError("The modes do not span the mass-weighted displacement.")
    omega = 2*np.pi*freq*1e12
    quantum = hbar*omega/elementary_charge
    s = q*q*atomic_mass*1e-20*omega/(2*hbar)
    relaxation = s @ quantum
    zpl = e["minimum_ev"]-g["minimum_ev"]
    if not np.isfinite(zpl) or zpl <= 0:
        raise ValueError("Excited-state minimum must exceed the ground minimum.")
    # Each mode gives a Poisson progression. Keep omitted mass visible.
    losses, probability = np.zeros(1), np.ones(1)
    for strength, energy in zip(s, quantum):
        if strength == 0:
            continue
        count = 1 + int(poisson.ppf(1-1e-10/len(s), strength))
        if count*len(losses) > 500000:
            raise ValueError("Too many individual sidebands for the discrete small-mode solver.")
        k = np.arange(count)
        losses = np.add.outer(losses, k*energy).ravel()
        probability = np.multiply.outer(probability, poisson.pmf(k, strength)).ravel()
    mask = losses < zpl
    x = np.linspace(0.,1.,101)
    return dict(source=[g["source"],e["source"]], common_harmonic_source=data["common_harmonic_source"],
                charge=g["charge"], spin=[g["spin"], e["spin"]], energy_reference=g["energy_reference"],
                include_zpe=data["include_zpe"], zpe_difference_ev=0., zpl_ev=zpl,
                mode_displacement_sqrt_amu_a=q.tolist(), mode_huang_rhys=s.tolist(),
                frequencies_thz=freq.tolist(), huang_rhys=float(s.sum()),
                debye_waller=float(np.exp(-s.sum())), relaxation_ev=float(relaxation),
                stokes_ev=float(2*relaxation), vertical_emission_ev=float(zpl-relaxation),
                vertical_absorption_ev=float(zpl+relaxation),
                coordinate_fraction=x.tolist(), ground_ev=(relaxation*x**2).tolist(),
                excited_ev=(zpl+relaxation*(1-x)**2).tolist(),
                photon_ev=(zpl-losses[mask]).tolist(), weights=probability[mask].tolist(),
                nonpositive_weight=float(probability[~mask].sum()),
                omitted_tail=max(0.,float(1-probability.sum())))


def run_vibronic(params=None):
    """Read the offline input and publish JSON with its source checksum."""
    from canvas.io.config_paths import check_output_path, overwrite_enabled
    from canvas.io.json_files import atomic_write, digest_file, read_json
    from .schema import resolve_vibronic_params

    p = resolve_vibronic_params(params)
    file = p["vibronic_file"]
    path = check_output_path(str(p.get("output_prefix", "canvas"))+"_vibronic.json", [file])
    if path.exists() and not overwrite_enabled(p):
        raise FileExistsError(path)
    result = emission(read_json(file))
    result["source_sha256"] = digest_file(file)
    from canvas.io.plot_runtime import automatic_plot

    atomic_write(path, result)
    if automatic_plot(p):
        from .plotter import plot_vibronic

        plot_vibronic(result, **p)
    return result
