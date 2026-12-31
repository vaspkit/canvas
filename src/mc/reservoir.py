"""Thermal reservoirs in Pa, eV per particle and inverse cubic angstroms."""
import numpy as np

from canvas.constants import (
    AMU_TO_KG, EV_TO_JOULE, KB_EV_PER_KELVIN, PLANCK_CONSTANT_SI,
    get_atomic_mass,
)

PRESSURE_PA = {"pa": 1., "kpa": 1e3, "mpa": 1e6, "bar": 1e5, "atm": 101325.}


def wavelength(symbol, kt):
    """Atomic de Broglie wavelength in angstroms for kBT in eV."""
    mass = get_atomic_mass(symbol)*AMU_TO_KG
    return PLANCK_CONSTANT_SI*1e10/np.sqrt(2*np.pi*mass*kt*EV_TO_JOULE)


def pressure_states(p):
    """Resolve one feed and scalar pressure grid without extrapolating an EOS."""
    grid = p["pressures"]
    if grid is None:
        if p["reservoir_model"] != "ideal_gas":
            raise ValueError("A fugacity model requires pressures")
        if any(p[k] is not None for k in (
            "feed_mole_fractions", "guest_species", "reservoir_species",
            "fugacity_coefficients", "standard_mu_ev",
        )) or p["dissociative_adsorption"]:
            raise ValueError("Gas reservoir options require pressures")
        return []
    if p["activity_a3_inv"] or p["reservoir_mu_ev"] or p["activity_factors"]:
        raise ValueError("Use only one reservoir specification")
    if not grid or not all(np.isfinite(v) and v > 0 for v in grid):
        raise ValueError("Positive pressures required")
    unit = PRESSURE_PA.get(str(p["pressure_unit"]).lower())
    if unit is None:
        raise ValueError("Use Pa, kPa, MPa, bar or atm")
    single = p["guest_species"] or p["reservoir_species"]
    feed = p["feed_mole_fractions"]
    if (single is None) == (feed is None):
        raise ValueError("Choose a single guest or feed_mole_fractions")
    if feed is None:
        feed = {single: 1.}
    if (not all(np.isfinite(v) and v > 0 for v in feed.values())
            or abs(sum(feed.values())-1) > 1e-12):
        raise ValueError("Positive feed fractions must sum to one")
    phi = p["fugacity_coefficients"]
    model = p["reservoir_model"]
    if model not in ("ideal_gas", "fugacity") or (
        (phi is not None) != (model == "fugacity")
    ):
        raise ValueError("fugacity requires explicit fugacity_coefficients")
    if phi is not None and set(phi) != set(feed):
        raise ValueError("Supply coefficients per guest")
    split = p["dissociative_adsorption"]
    if split:
        if (not single or p["reservoir_species"] != single+"2"
                or p["standard_mu_ev"] is None or p["rigid_guests"]):
            raise ValueError("Diatomic dissociation needs X2, X and standard_mu_ev")
    elif p["standard_mu_ev"] is not None or (
        single and p["reservoir_species"] not in (None, single)
    ):
        raise ValueError("Different gas and guest require diatomic dissociation")
    kt = KB_EV_PER_KELVIN*p["temperature_k"]
    refs = p["guest_reference_ev"] or {}
    if not set(refs) <= set(feed):
        raise ValueError("Unknown reference component")
    if split and refs:
        raise ValueError("standard_mu_ev already sets the gas reference")
    if not all(np.isfinite(v) for v in refs.values()):
        raise ValueError("Nonfinite guest reference")
    states = []
    for i, value in enumerate(grid):
        pressure = unit*value
        fugacity, logz, mu = {}, {}, {}
        for k, y in feed.items():
            factor = phi[k] if phi is not None else 1.
            if isinstance(factor, list):
                if len(factor) != len(grid):
                    raise ValueError("One fugacity coefficient per pressure")
                factor = factor[i]
            f = pressure*y*factor
            if not np.isfinite(f) or f <= 0:
                raise ValueError("Require positive finite fugacity")
            fugacity[k] = f
            if split:
                # X2(g) <-> 2X. The molecular reference includes internal
                # states and the potential's energy zero at 1 bar and T.
                mu[k] = .5*(p["standard_mu_ev"]+kt*np.log(f/1e5))
                logz[k] = mu[k]/kt-3*np.log(wavelength(k, kt))
            else:
                # f/(kBT) has units m^-3. Remove the isolated guest's
                # constant energy from every insertion via the activity.
                logz[k] = np.log(f/(kt*EV_TO_JOULE)*1e-30)+refs.get(k, 0.)/kt
                if k not in (p["rigid_guests"] or {}):
                    mu[k] = kt*(logz[k]+3*np.log(wavelength(k, kt)))
            if not np.isfinite(logz[k]):
                raise ValueError("Nonfinite reservoir log activity")
        states.append(dict(pressure_pa=pressure, mole_fractions=feed,
                           fugacity_pa=fugacity, logz=logz, atomic_mu_ev=mu))
    return states
