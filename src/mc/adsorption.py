"""Absolute loading and differential heat in a fixed-volume reservoir."""
import numpy as np

from canvas.constants import AVOGADRO_CONSTANT, EV_TO_JOULE, KB_EV_PER_KELVIN

KJ_PER_MOL = EV_TO_JOULE*AVOGADRO_CONSTANT/1000.


def properties(result, stats):
    """Use the full covariance matrix for partial derivatives at fixed other N."""
    p = result.params
    meta = result.provenance
    mass = meta["dry_mass_amu"]
    names = result.species
    means = np.array([stats[k]["mean"] for k in names])
    out = {"absolute_count": dict(zip(names, means))}
    if mass > 0:
        # Each mole of dry host cells weighs mass grams.
        out["mmol_g"] = dict(zip(names, 1000*means/mass))
        out["g_guest_per_g_host"] = {
            k: n*meta["guest_mass_amu"][k]/mass for k, n in zip(names, means)
        }
    feed = meta.get("gas", {}).get("mole_fractions")
    if feed:
        out["selectivity"] = {
            f"{a}/{b}": (means[i]*feed[b]/(means[j]*feed[a]) if means[j] else None)
            for i, a in enumerate(names) for j, b in enumerate(names) if i != j
        }
    if p.calculate_isosteric_heat:
        samples = result.production
        x = samples[:, 2:]-means
        covariance = x.T@x
        condition = np.linalg.cond(covariance)
        if not np.isfinite(condition) or condition > 1e12:
            out["heat_status"] = "singular_count_fluctuations"
        else:
            u = samples[:, 1]
            slope = np.linalg.solve(covariance, x.T@(u-u.mean()))
            # Positive for exothermic uptake from an ideal gas. Remove
            # constant intramolecular/isolated energy already present in U.
            refs = p.guest_reference_ev or {}
            out["qst_kj_mol"] = {
                k: (KB_EV_PER_KELVIN*p.temperature_k+refs.get(k, 0.)-du)*KJ_PER_MOL
                for k, du in zip(names, slope)
            }
            out["heat_status"] = ("estimate" if all(
                stats[k]["standard_error"] is not None for k in names
            ) else "insufficient_sampling")
    return out


def working_capacity(loadings, temperatures_k, *, bulk_density=None,
                     reference_volume=None):
    """Paired high-minus-low capacities from complete independent chains.

    loadings has shape (replica, temperature, endpoint, species), endpoint
    order low then high, in molecules per cell. Identically indexed replicas
    carry all within-run correlations. Optional bulk densities in Å^-3 must
    broadcast to this shape. Reference volume is in Å^3.
    """
    from scipy.stats import t

    values = np.asarray(loadings, float)
    temp = np.asarray(temperatures_k, float)
    if (values.ndim != 4 or values.shape[0] < 2 or values.shape[2] != 2
            or not values.size or temp.shape != (values.shape[1],)
            or not np.isfinite(values).all() or np.any(values < 0)
            or not np.isfinite(temp).all() or np.any(temp <= 0)):
        raise ValueError("Require matched replicas at positive temperatures")
    if (bulk_density is None) != (reference_volume is None):
        raise ValueError("Supply both bulk density and reference volume")
    if bulk_density is not None:
        rho = np.broadcast_to(bulk_density, values.shape)
        volume = np.broadcast_to(reference_volume, values.shape)
        if (not np.isfinite(rho).all() or np.any(rho < 0)
                or not np.isfinite(volume).all() or np.any(volume <= 0)):
            raise ValueError("Invalid excess reference")
        values = values-rho*volume
    delta = values[:, :, 1]-values[:, :, 0]
    se = delta.std(axis=0, ddof=1)/np.sqrt(len(values))
    return dict(temperatures_k=temp, mean_count=delta.mean(axis=0),
                replica_count=delta, standard_error=se,
                half_width_95=t.ppf(.975, len(values)-1)*se,
                excess=bulk_density is not None)
