"""Dilute noninteracting defect statistics at fixed chemical potentials."""

from math import exp, isfinite

from canvas.constants import BOLTZMANN_CONSTANT_EV_K


def formation_free_energy(
    energy_ev, vibrational_ev=0.0, entropy_ev_k=0.0, temperature_k=0.0
):
    """Apply a vibrational free-energy difference and additional entropy once."""
    if temperature_k < 0:
        raise ValueError("Temperature must be nonnegative")
    return energy_ev + vibrational_ev - temperature_k * entropy_ev_k


def dilute_fraction(free_energy_ev, temperature_k):
    """Return a dilute estimate per available configuration."""
    if not isfinite(temperature_k) or temperature_k <= 0:
        raise ValueError("Temperature must be positive and finite")
    if not isfinite(free_energy_ev) or free_energy_ev <= 0:
        raise ValueError("Dilute estimate requires positive formation free energy")
    return exp(-free_energy_ev / (BOLTZMANN_CONSTANT_EV_K * temperature_k))


def defect_chemistry(defects, temperatures_k, pressures_relative, gap_ev, nc, nv):
    """Dilute charged defects and Boltzmann carriers per cm³, VBM at zero.

    Each external row provides a corrected formation intercept in eV, charge,
    available density including degeneracy, and coefficient of kT ln(p/p0).
    Nc and Nv are supplied at each temperature. No in-gap sign change
    withholds a Fermi level rather than continuing into a degenerate band.
    """
    import numpy as np
    from scipy.optimize import brentq
    from canvas.constants import KB_EV_PER_KELVIN

    temp, pressure = np.asarray(temperatures_k, float), np.asarray(pressures_relative, float)
    nc, nv = np.asarray(nc, float), np.asarray(nv, float)
    if (temp.ndim != 1 or pressure.ndim != 1 or nc.shape != temp.shape or nv.shape != temp.shape
            or not 0 < gap_ev < np.inf or not defects or any(not x.size or min(x) <= 0
            or not np.isfinite(x).all() for x in (temp,pressure,nc,nv))):
        raise ValueError("Require positive temperatures, pressures, gap and carrier densities.")
    for d in defects:
        if (not d.get("correction_source") or type(d.get("charge")) is not int
                or not 0 < d["density_cm3"] < np.inf
                or not np.isfinite([d["intercept_ev"], d["pressure_coeff"]]).all()):
            raise ValueError("Supply corrected defect intercepts with documented provenance.")
    charge = np.array([d["charge"] for d in defects])
    results = []
    for t, conduction, valence in zip(temp,nc,nv):
        kt = t*KB_EV_PER_KELVIN
        for p in pressure:
            offset = np.array([np.log(d["density_cm3"])-d["intercept_ev"]/kt
                               -d["pressure_coeff"]*np.log(p) for d in defects])
            def logs(ef):
                return np.r_[offset-charge*ef/kt, np.log(conduction)+(ef-gap_ev)/kt,
                             np.log(valence)-ef/kt]
            def neutrality(ef):
                values = logs(ef)
                return np.r_[charge,-1,1] @ np.exp(values-values.max())
            out = dict(temperature_k=float(t), pressure_relative=float(p), fermi_ev=None)
            if neutrality(0.) >= 0 >= neutrality(gap_ev):
                ef = brentq(neutrality, 0., gap_ev, xtol=1e-14)
                c = np.exp(logs(ef))
                fractions = c[:-2]/[d["density_cm3"] for d in defects]
                out.update(fermi_ev=ef, concentrations_cm3=c[:-2].tolist(),
                           electrons_cm3=c[-2], holes_cm3=c[-1], max_dilute_fraction=max(fractions),
                           signed_charges_cm3=(charge*c[:-2]).tolist(), scaled_residual=neutrality(ef))
            results.append(out)
    return results


def charged_levels(states, *, vbm_ev=None, cbm_ev=None, dielectric=None):
    """Form q-dependent lower envelopes from external electronic energies.

    base_ev includes the atom-reservoir terms. Image correction excludes
    the alignment contribution q*alignment_ev.
    """
    import numpy as np

    rows = [dict(row) for row in states]
    charges = [r["charge"] for r in rows]
    if (not rows or len(set(charges)) != len(rows)
            or any(type(q) is not int for q in charges)
            or not np.isfinite([r["base_ev"] for r in rows]).all()):
        raise ValueError("Provide one finite base energy per integer charge.")
    partial = dict(status="incomplete", supplied=rows, transition_ev=None)
    if (vbm_ev is None or cbm_ev is None or dielectric is None or
            any(r["charge"] and (not r.get("correction_source")
                or r.get("alignment_ev") is None or r.get("image_ev") is None) for r in rows)):
        return partial
    eps = np.asarray(dielectric, float)
    if (not np.isfinite([vbm_ev,cbm_ev]).all() or cbm_ev <= vbm_ev or eps.shape != (3,3)
            or not np.isfinite(eps).all() or not np.allclose(eps,eps.T)
            or min(np.linalg.eigvalsh(eps)) <= 0):
        raise ValueError("Require ordered band edges and positive symmetric dielectric tensor.")
    intercepts = [r["base_ev"]+(q*(vbm_ev+r["alignment_ev"])+r["image_ev"] if q else 0)
                  for r,q in zip(rows,charges)]
    if not np.isfinite(intercepts).all():
        raise ValueError("Nonfinite formation-energy intercept.")
    levels = []
    for i,q in enumerate(charges):
        for j in range(i):
            crossing = (intercepts[j]-intercepts[i])/(q-charges[j])
            energies = intercepts+crossing*np.asarray(charges)
            if 0 <= crossing <= cbm_ev-vbm_ev and energies[i] <= min(energies)+1e-10:
                levels.append(dict(charges=[charges[j],q], above_vbm_ev=crossing))
    return dict(status="complete", charges=charges, intercepts_ev=intercepts,
                transition_ev=sorted(levels,key=lambda r:r["above_vbm_ev"]))


def vacancy_series(records):
    """Compare matched vacancy branches across supplied supercell shapes."""
    import numpy as np

    if len(records) < 2:
        raise ValueError("Require multiple supercells.")
    reference = records[0]
    rows = []
    for item in records:
        cell = np.asarray(item["cell_a"], float)
        if (cell.shape != (3,3) or not np.isfinite(cell).all()
                or abs(np.linalg.det(cell)) < 1e-10 or not np.isfinite(item["formation_ev"])):
            raise ValueError("Supply cell and comparable formation energies.")
        if "barrier_ev" in item and not np.isfinite(item["barrier_ev"]):
            raise ValueError("Nonfinite vacancy barrier.")
        if "dipole_ev" in item:
            dipole = np.asarray(item["dipole_ev"], float)
            if dipole.shape != (3,3) or not np.isfinite(dipole).all():
                raise ValueError("Invalid vacancy dipole.")
        valid = (item["vacant_sites"] == [item["target_site"]] and not item["excess_sites"]
                 and item["channel"] == reference["channel"]
                 and item["environment"] == reference["environment"])
        out = dict(volume_a3=abs(np.linalg.det(cell)), shape_metric=cell @ cell.T/abs(np.linalg.det(cell))**(2/3),
                   comparable=valid)
        if valid:
            out["formation_delta_ev"] = item["formation_ev"]-reference["formation_ev"]
            if "barrier_ev" in item and "barrier_ev" in reference:
                out["barrier_delta_ev"] = item["barrier_ev"]-reference["barrier_ev"]
            if "dipole_ev" in item and "dipole_ev" in reference:
                out["dipole_delta_ev"] = dipole-reference["dipole_ev"]
        rows.append(out)
    if not rows[0]["comparable"]:
        raise ValueError("Reference vacancy reconstructed.")
    return rows
