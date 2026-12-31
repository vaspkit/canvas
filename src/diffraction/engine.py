"""Single-phase powder peaks for a fully occupied periodic crystal."""

from itertools import product

import numpy as np

from canvas.io.json_files import digest_file, read_json
from .schema import resolve_diffraction_params


def _factors(path, symbols):
    data = read_json(path)
    axis = np.asarray(data["s_inv_a"], float)
    if (not isinstance(data.get("source"), str) or not data["source"].strip()
            or axis.ndim != 1 or axis.size < 2 or not np.isfinite(axis).all()
            or axis[0] < 0 or np.any(np.diff(axis) <= 0)):
        raise ValueError("Provide a scattering source and increasing s_inv_a samples.")
    values = {}
    for element in set(symbols):
        if element not in data["factors"]:
            raise ValueError(f"Missing {element} factors. Omit the file for geometry only.")
        f = np.asarray(data["factors"][element], float)
        if f.shape != axis.shape or not np.isfinite(f).all():
            raise ValueError(f"Supply one finite real factor per s_inv_a for {element}.")
        values[element] = f
    license_name = data.get("license")
    if license_name is not None and (
            not isinstance(license_name, str) or not license_name.strip()):
        raise ValueError("Supply the scattering table license or omit it if unknown.")
    return data["source"], axis, values, license_name


def powder_peaks(struct, params):
    """Enumerate all signed hkl with 2 sin(theta) = wavelength / d.

    Real form factors are linearly interpolated at s=1/(2d). Intensity
    sums |F|² times an unpolarized powder Lorentz-polarization factor
    over the actual reciprocal points, including both Friedel partners.
    """
    p = resolve_diffraction_params(params)
    if not all(struct.pbc):
        raise ValueError("Powder diffraction requires three periodic lattice directions.")
    for key in ("occupancy", "occupancies"):
        if key in struct.site_properties and not np.all(
                np.asarray(struct.site_properties[key]) == 1):
            raise ValueError("Only full occupancy is supported.")
    wave = p["wavelength_a"]
    maximum = p["two_theta_max"]
    cutoff = 2 * np.sin(np.radians(maximum / 2)) / wave
    bounds = np.floor(cutoff * np.linalg.norm(struct.lattice, axis=1) + 1e-10).astype(int)
    reciprocal = np.linalg.inv(struct.lattice).T
    sites = np.asarray(struct.frac_coords)
    symbols = list(struct.elements)
    file = p["scattering_file"]
    source = license_name = None
    if file is not None:
        source, grid, factors, license_name = _factors(file, symbols)
    reflections = []
    for hkl in product(*(range(-n, n + 1) for n in bounds)):
        if not any(hkl):
            continue
        g = np.linalg.norm(hkl @ reciprocal)
        if g > cutoff + 1e-12:
            continue
        theta = np.arcsin(wave * g / 2)
        intensity = None
        if source:
            s = g / 2
            if not grid[0] <= s <= grid[-1]:
                raise ValueError(f"Extend scattering data to s={s:g} 1/angstrom.")
            weights = np.array([np.interp(s, grid, factors[e]) for e in symbols])
            amplitude = np.dot(weights, np.exp(2j * np.pi * (sites @ hkl)))
            if abs(amplitude) <= 1e-12 * abs(weights).sum():
                continue
            lp = (1 + np.cos(2 * theta)**2) / (np.sin(theta)**2 * np.cos(theta))
            intensity = float(abs(amplitude)**2 * lp)
        reflections.append((float(np.degrees(2 * theta)), hkl, float(1 / g), intensity))
    peaks = []
    for angle, hkl, d, intensity in sorted(reflections):
        if not peaks or angle - peaks[-1]["two_theta_deg"] > p["merge_tolerance_deg"]:
            peaks.append(dict(two_theta_deg=angle, d_a=d, hkl=[], intensity=None,
                              relative_intensity=None))
        peak = peaks[-1]
        peak["hkl"].append(list(hkl))
        if intensity is not None:
            peak["intensity"] = (peak["intensity"] or 0.) + intensity
    if source and peaks:
        largest = max(row["intensity"] for row in peaks)
        for row in peaks:
            row["relative_intensity"] = 100 * row["intensity"] / largest
    return dict(wavelength_a=wave, two_theta_max_deg=maximum,
                merge_tolerance_deg=p["merge_tolerance_deg"], scattering_source=source,
                scattering_license=license_name,
                scattering_sha256=digest_file(file) if source else None,
                peak_count=len(peaks), peaks=peaks, geometry_only=source is None)


def run_diffraction(struct, params=None):
    """Calculate the powder pattern and publish machine-readable peak data."""
    from .result import publish

    p = resolve_diffraction_params(params)
    result = powder_peaks(struct, p)
    publish(result, p)
    return result
