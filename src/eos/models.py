"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.eos.models
Author: CANVAS Core Development Team

File Capabilities & Features:
=============================
1. Comprehensive Analytical EOS Formulations:
   - Implements 8 theoretical foundations: Parabolic, Murnaghan, BM3 (Birch-Murnaghan 3rd),
     BM4 (4th order with B''), Vinet, Poirier-Tarantola, SJEOS (Stabilized Jellium),
     and Anton-Schmidt.
   - For all models, strictly analytical total energy E(V) and analytical cold pressure
     P(V) = -dE/dV are provided with exact unit conversions (eV, Å³, GPa).
2. SJEOS Exact Linear Solver with Analytical B' (fit_sjeos):
   - Solves 3rd-order inverse polynomial in t = V^(-1/3) via exact linear least-squares
     and evaluates analytical bulk modulus B0 and pressure derivative:
         B' = (10 * c3 * t0 + 3 * c2) / (3 * c3 * t0 + c2).
3. Singularity-Free Asymptotic Expansions:
   - Protects Murnaghan, Vinet (at B' -> 1), and Anton-Schmidt (at B' -> 2 / n -> -1)
     against removable division-by-zero singularities during Jacobian finite differencing.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np
from scipy.special import exprel

# Physical conversion factor: 1 eV / Å³ = 160.21766208 GPa
EV_PER_ANG3_TO_GPA: float = 160.21766208
GPA_TO_EV_PER_ANG3: float = 1.0 / EV_PER_ANG3_TO_GPA


# =============================================================================
# 1. Harmonic Parabolic EOS (quadratic Taylor expansion in volume)
# =============================================================================

def eos_parabolic_energy(v: np.ndarray, e0: float, b0: float, v0: float) -> np.ndarray:
    """
    Parabolic harmonic energy equation (its equilibrium B' is -1).
    E(V) = E0 + 0.5 * (B0 / V0) * (V - V0)^2
    """
    b0_ev = b0 * GPA_TO_EV_PER_ANG3
    return e0 + 0.5 * (b0_ev / v0) * (v - v0) ** 2


def eos_parabolic_pressure(v: np.ndarray, b0: float, v0: float) -> np.ndarray:
    """Analytical cold pressure for Parabolic EOS: P(V) = -dE/dV in GPa."""
    return -b0 * (v - v0) / v0


# =============================================================================
# 2. Murnaghan EOS (Linear Modulus Assumption)
# =============================================================================

def eos_murnaghan_energy(v: np.ndarray, e0: float, b0: float, bp: float, v0: float) -> np.ndarray:
    """
    Murnaghan EOS assuming K(P) = K0 + K0' * P.
    Ref: PRB 28, 5480 (1983).
    E(V) = E0 + (B0 * V / B') * [ (V0 / V)^B' / (B' - 1) + 1 ] - (B0 * V0) / (B' - 1)
    """
    b0_ev = b0 * GPA_TO_EV_PER_ANG3
    x = np.log(np.asarray(v, dtype=float) / v0)
    # Integral of (exp(t)-exp((1-bp)*t))/bp from 0 to x.
    # The power-series coefficients are geometric sums, including bp=0/1.
    # This also avoids subtracting nearly identical terms near equilibrium.
    def local_series(log_ratio):
        power = .5 * log_ratio**2
        value = power.copy()
        geometric = 1.0
        for n in range(2, 81):
            geometric = 1.0 + (1.0-bp)*geometric
            power = power * log_ratio / (n+1)
            value = value + geometric*power
        return value

    if abs(bp) < 1e-6:
        strain_energy = local_series(x)
    else:
        strain_energy = (np.expm1(x) - x*exprel((1.0-bp)*x)) / bp
        strain_energy = np.where(np.abs(x) < 1e-3, local_series(x), strain_energy)
    return e0 + b0_ev*v0*strain_energy


def eos_murnaghan_pressure(v: np.ndarray, b0: float, bp: float, v0: float) -> np.ndarray:
    """Analytical pressure for Murnaghan EOS: P(V) = (B0 / B') * [ (V0 / V)^B' - 1 ] in GPa."""
    log_ratio = np.log(np.asarray(v, dtype=float) / v0)
    return -b0 * log_ratio * exprel(-bp * log_ratio)


# =============================================================================
# 3. Third-Order Birch-Murnaghan EOS (BM3, Eulerian Finite Strain)
# =============================================================================

def eos_bm3_energy(v: np.ndarray, e0: float, b0: float, bp: float, v0: float) -> np.ndarray:
    """
    Standard Third-Order Birch-Murnaghan Equation of State.
    Ref: PRB 70, 224107 (2004).
    E(V) = E0 + (9*V0*B0/16) * { [(V0/V)^(2/3) - 1]^3 * B' + [(V0/V)^(2/3) - 1]^2 * [6 - 4*(V0/V)^(2/3)] }
    """
    b0_ev = b0 * GPA_TO_EV_PER_ANG3
    eta = (v0 / v) ** (2.0 / 3.0)
    term1 = (eta - 1.0) ** 3 * bp
    term2 = (eta - 1.0) ** 2 * (6.0 - 4.0 * eta)
    return e0 + (9.0 * v0 * b0_ev / 16.0) * (term1 + term2)


def eos_bm3_pressure(v: np.ndarray, b0: float, bp: float, v0: float) -> np.ndarray:
    """Analytical pressure for BM3 EOS in GPa."""
    eta = (v0 / v) ** (1.0 / 3.0)
    return (1.5 * b0) * (eta**7 - eta**5) * (1.0 + 0.75 * (bp - 4.0) * (eta**2 - 1.0))


# =============================================================================
# 4. Fourth-Order Birch-Murnaghan EOS (BM4)
# =============================================================================

def eos_bm4_energy(v: np.ndarray, e0: float, b0: float, bp: float, bpp: float, v0: float) -> np.ndarray:
    """
    Fourth-Order Birch-Murnaghan Equation of State incorporating B'' (bpp in 1/GPa).
    Expressed in terms of Eulerian strain f_E = 0.5 * [ (V0/V)^(2/3) - 1 ].
    E(V) = E0 + (9*V0*B0/2) * [ f^2 + (B' - 4)*f^3 + 0.75*gamma*f^4 ]
    """
    b0_ev = b0 * GPA_TO_EV_PER_ANG3
    f = 0.5 * ((v0 / v) ** (2.0 / 3.0) - 1.0)
    gamma = b0 * bpp + bp * (bp - 7.0) + 143.0 / 9.0
    return e0 + (9.0 * v0 * b0_ev / 2.0) * (
        (f**2) + (bp - 4.0) * (f**3) + 0.75 * gamma * (f**4)
    )


def eos_bm4_pressure(v: np.ndarray, b0: float, bp: float, bpp: float, v0: float) -> np.ndarray:
    """
    Analytical cold pressure for BM4 EOS in GPa:
    P(V) = 3*B0*f * (1 + 2f)^(5/2) * [ 1 + 1.5*(B' - 4)*f + 1.5*gamma*f^2 ]
    """
    eta = (v0 / v) ** (1.0 / 3.0)
    f = 0.5 * (eta**2 - 1.0)
    gamma = b0 * bpp + bp * (bp - 7.0) + 143.0 / 9.0
    return (3.0 * b0 * f) * (1.0 + 2.0 * f) ** 2.5 * (
        1.0 + 1.5 * (bp - 4.0) * f + 1.5 * gamma * (f**2)
    )


def _fit_bm4_polynomial(volumes, energies, bounds):
    """Recover the bounded BM4 parameters from a scaled quartic interior fit.

    Eulerian strain is affine in V**(-2/3). Therefore a full-rank quartic
    fit minimizes the same energy residual when its unique interior
    minimum yields parameters within the production bounds.
    """
    vol = np.asarray(volumes, dtype=float)
    eng = np.asarray(energies, dtype=float)
    if (vol.ndim != 1 or vol.shape != eng.shape or np.unique(vol).size < 5
            or np.any(vol <= 0) or not np.isfinite(vol).all()
            or not np.isfinite(eng).all()):
        raise ValueError("BM4 quartic requires five distinct positive volumes")
    reference = float(np.mean(vol))
    eta = (reference / vol) ** (2.0 / 3.0)
    center = 0.5 * (eta.max() + eta.min())
    scale = 0.5 * (eta.max() - eta.min())
    if scale == 0:
        raise ValueError("Unresolved BM4 volume span")
    x = (eta - center) / scale
    offset = float(eng.min())
    design = np.polynomial.polynomial.polyvander(x, 4)
    coefs, _, rank, _ = np.linalg.lstsq(design, eng - offset, rcond=None)
    if rank != 5:
        raise ValueError("BM4 quartic basis is rank deficient")

    polynomial = np.polynomial.Polynomial(coefs)
    derivative = polynomial.deriv()
    curvature = derivative.deriv()
    minima = [z.real for z in derivative.roots()
              if abs(z.imag) <= 32 * np.finfo(float).eps
              and x.min() < z.real < x.max() and curvature(z.real) > 0]
    if len(minima) != 1:
        raise ValueError("BM4 quartic has no unique stable interior minimum")

    x0 = minima[0]
    eta0 = center + scale * x0
    v0 = reference / eta0**1.5
    # eta = eta0 * (1 + 2*f), where f is Eulerian strain at V0.
    strain = polynomial(np.polynomial.Polynomial([x0, 2 * eta0 / scale]))
    c2, c3, c4 = np.pad(strain.coef, (0, 5 - len(strain.coef)))[2:5]
    b0 = 2 * c2 * EV_PER_ANG3_TO_GPA / (9 * v0)
    bp = 4 + c3 / c2
    bpp = ((4.0 / 3.0) * c4 / c2 - bp * (bp - 7) - 143.0 / 9.0) / b0
    params = np.asarray([offset + strain.coef[0], b0, bp, bpp, v0])
    lower, upper = bounds
    if (not np.isfinite(params).all() or np.any(params <= lower)
            or np.any(params >= upper)):
        raise ValueError("BM4 quartic optimum is outside the open physical bounds")
    return params


# =============================================================================
# 5. Universal Vinet EOS (Rydberg-London Scaling)
# =============================================================================


def _exponential_integral_kernel(z):
    """Stable integral of t*exp(z*t) over t in [0,1], including z=0."""
    z = np.asarray(z, dtype=float)
    small = np.abs(z) < 0.5
    local = np.where(small, z, 0.0)
    term = np.ones_like(z)
    series = term / 2
    for power in range(1, 25):
        term = term * local / power
        series += term / (power + 2)
    safe = np.where(small, 1.0, z)
    regular = (safe + (safe - 1) * np.expm1(safe)) / safe**2
    return np.where(small, series, regular)


def eos_vinet_energy(v: np.ndarray, e0: float, b0: float, bp: float, v0: float) -> np.ndarray:
    """
    Universal Vinet Equation of State for extreme compression.
    Ref: PRB 70, 224107 (2004).
    """
    x = 1.0 - (np.asarray(v, dtype=float) / v0) ** (1.0 / 3.0)
    z = 1.5 * (bp - 1.0) * x
    return (
        e0 + 9.0 * b0 * GPA_TO_EV_PER_ANG3 * v0 * x**2 * _exponential_integral_kernel(z)
    )


def eos_vinet_pressure(v: np.ndarray, b0: float, bp: float, v0: float) -> np.ndarray:
    """Analytical pressure for Vinet EOS in GPa."""
    eta = (v / v0) ** (1.0 / 3.0)
    xi = 1.5 * (bp - 1.0)
    return (3.0 * b0 / (eta**2)) * (1.0 - eta) * np.exp(xi * (1.0 - eta))


# =============================================================================
# 6. Poirier-Tarantola EOS (Logarithmic / Hencky Strain)
# =============================================================================

def eos_poirier_tarantola_energy(v: np.ndarray, e0: float, b0: float, bp: float, v0: float) -> np.ndarray:
    """
    Poirier-Tarantola Logarithmic Equation of State.
    Ref: PRB 70, 224107 (2004).
    E(V) = E0 + 0.5 * B0 * V0 * [ln(V/V0)]^2 - (B0 * V0 * (B' - 2) / 6) * [ln(V/V0)]^3
    """
    b0_ev = b0 * GPA_TO_EV_PER_ANG3
    ln_v = np.log(v / v0)
    term1 = 0.5 * b0_ev * v0 * (ln_v**2)
    term2 = (b0_ev * v0 * (bp - 2.0) / 6.0) * (ln_v**3)
    return e0 + term1 - term2


def eos_poirier_tarantola_pressure(v: np.ndarray, b0: float, bp: float, v0: float) -> np.ndarray:
    """Analytical pressure for Poirier-Tarantola EOS in GPa."""
    ln_v = np.log(v / v0)
    return -b0 * (v0 / v) * ln_v * (1.0 - 0.5 * (bp - 2.0) * ln_v)


# =============================================================================
# 7. SJEOS (Stabilized Jellium Equation of State - ASE Standard)
# =============================================================================

def eos_sj_energy(v: np.ndarray, c0: float, c1: float, c2: float, c3: float) -> np.ndarray:
    """
    Stabilized Jellium inverse cubic polynomial EOS.
    Ref: PRB 67, 026103 (2003).
    E(V) = c0 + c1*t + c2*t^2 + c3*t^3, where t = V^(-1/3).
    """
    t = np.asarray(v, dtype=np.float64) ** (-1.0 / 3.0)
    return c0 + c1 * t + c2 * (t**2) + c3 * (t**3)


def eos_sj_pressure(v: np.ndarray, c0: float, c1: float, c2: float, c3: float) -> np.ndarray:
    """
    Analytical cold pressure for SJEOS:
    P(V) = - dE/dV = (1/3) * t^4 * (c1 + 2*c2*t + 3*c3*t^2) [converted to GPa].
    """
    t = np.asarray(v, dtype=np.float64) ** (-1.0 / 3.0)
    dedt = c1 + 2.0 * c2 * t + 3.0 * c3 * (t**2)
    p_ev_ang3 = (1.0 / 3.0) * (t**4) * dedt
    return p_ev_ang3 * EV_PER_ANG3_TO_GPA


def fit_sjeos(v_arr: np.ndarray, e_arr: np.ndarray) -> Tuple[float, float, float, float, List[float]]:
    """
    Exact linear least-squares solver for SJEOS without initial guesses.
    Evaluates exact analytical equilibrium parameters (V0, E0, B0_gpa, B_prime, popt):
        E'(t0) = 3*c3*t0^2 + 2*c2*t0 + c1 = 0
        B0     = (t0^5 / 9) * E''(t0)
        B'     = 3 + t0*E'''(t0)/(3*E''(t0)) = (10*c3*t0 + 3*c2)/(3*c3*t0 + c2)
    """
    # A cubic in t = V**(-1/3) has four independent coefficients. A
    # rank-deficient interpolation cannot identify an equilibrium modulus.
    volumes = np.asarray(v_arr)
    energies = np.asarray(e_arr)
    if (
        volumes.ndim != 1
        or energies.ndim != 1
        or volumes.shape != energies.shape
        or volumes.size < 4
        or not np.all(np.isfinite(volumes))
        or not np.all(np.isfinite(energies))
        or np.any(volumes <= 0.0)
        or np.unique(volumes).size < 4
    ):
        raise ValueError(
            "SJEOS requires at least four distinct positive finite volumes "
            "and an equally sized one-dimensional finite energy array."
        )

    t_arr = v_arr ** (-1.0 / 3.0)
    coeffs = np.polyfit(t_arr, e_arr, deg=3)  # [c3, c2, c1, c0]
    c3, c2, c1, c0 = float(coeffs[0]), float(coeffs[1]), float(coeffs[2]), float(coeffs[3])
    popt = [c0, c1, c2, c3]

    deriv_poly = np.array([3.0 * c3, 2.0 * c2, c1], dtype=np.float64)
    roots = np.roots(deriv_poly)

    t_min_sample = float(np.min(t_arr))
    t_max_sample = float(np.max(t_arr))
    t_mid = 0.5 * (t_min_sample + t_max_sample)

    valid_t0: List[float] = []
    for r in roots:
        if abs(r.imag) < 1e-7 and r.real > 0.0:
            r_real = float(r.real)
            second_deriv = 6.0 * c3 * r_real + 2.0 * c2
            if second_deriv > 0.0:
                valid_t0.append(r_real)

    if not valid_t0:
        raise ValueError("SJEOS polynomial possesses no stable convex minimum (d²E/dt² <= 0).")

    # Select the convex root closest to the sampled volumetric domain center
    t0_opt = min(valid_t0, key=lambda x: abs(x - t_mid))

    v0 = float(t0_opt ** (-3.0))
    e0 = float(c0 + c1 * t0_opt + c2 * (t0_opt**2) + c3 * (t0_opt**3))

    d2e_dt2 = 6.0 * c3 * t0_opt + 2.0 * c2
    b0_ev = (t0_opt**5) * d2e_dt2 / 9.0
    b0_gpa = float(b0_ev * EV_PER_ANG3_TO_GPA)

    # Exact analytical pressure derivative of bulk modulus B' at V = V0:
    # B' = -1 - V0 * E'''(V0) / E''(V0) = (10*c3*t0 + 3*c2) / (3*c3*t0 + c2)
    bp_exact = float((10.0 * c3 * t0_opt + 3.0 * c2) / (3.0 * c3 * t0_opt + c2))

    return v0, e0, b0_gpa, bp_exact, popt


# =============================================================================
# 8. Anton-Schmidt EOS (Grüneisen-Scaled Low-Pressure Model)
# =============================================================================

def eos_anton_schmidt_energy(v: np.ndarray, e0: float, b0: float, bp: float, v0: float) -> np.ndarray:
    r"""
    Anton-Schmidt EOS parameterized via B' and B0.
    Ref: Intermetallics 5, 449 (1997); Comput. Phys. Commun. 182, 1708 (2011).
    n = -0.5 * B',  E_inf = E0 + B0*V0 / (n + 1)^2
    E(V) = [B0*V0 / (n + 1)] * (V/V0)^(n+1) * [ ln(V/V0) - 1/(n+1) ] + E_inf
    """
    log_ratio = np.log(np.asarray(v, dtype=float) / v0)
    z = (1.0 - 0.5 * bp) * log_ratio
    return (
        e0
        + b0 * GPA_TO_EV_PER_ANG3 * v0 * log_ratio**2 * _exponential_integral_kernel(z)
    )


def eos_anton_schmidt_pressure(v: np.ndarray, b0: float, bp: float, v0: float) -> np.ndarray:
    """
    Analytical cold pressure for Anton-Schmidt EOS:
    P(V) = - B0 * (V / V0)^n * ln(V / V0)  [in GPa].
    """
    n = -0.5 * bp
    y = v / v0
    return -b0 * (y**n) * np.log(y)


# =============================================================================
# Registry & Prior Optimization Dispatchers
# =============================================================================

EOS_REGISTRY: Dict[str, Dict[str, Any]] = {
    "parabolic": {
        "energy": eos_parabolic_energy,
        "pressure": eos_parabolic_pressure,
        "param_names": ["E0", "B0", "V0"],
    },
    "murnaghan": {
        "energy": eos_murnaghan_energy,
        "pressure": eos_murnaghan_pressure,
        "param_names": ["E0", "B0", "B_prime", "V0"],
    },
    "bm3": {
        "energy": eos_bm3_energy,
        "pressure": eos_bm3_pressure,
        "param_names": ["E0", "B0", "B_prime", "V0"],
    },
    "bm4": {
        "energy": eos_bm4_energy,
        "pressure": eos_bm4_pressure,
        "param_names": ["E0", "B0", "B_prime", "B_double_prime", "V0"],
    },
    "vinet": {
        "energy": eos_vinet_energy,
        "pressure": eos_vinet_pressure,
        "param_names": ["E0", "B0", "B_prime", "V0"],
    },
    "poirier_tarantola": {
        "energy": eos_poirier_tarantola_energy,
        "pressure": eos_poirier_tarantola_pressure,
        "param_names": ["E0", "B0", "B_prime", "V0"],
    },
    "sj": {
        "energy": eos_sj_energy,
        "pressure": eos_sj_pressure,
        "param_names": ["c0", "c1", "c2", "c3"],
    },
    "anton_schmidt": {
        "energy": eos_anton_schmidt_energy,
        "pressure": eos_anton_schmidt_pressure,
        "param_names": ["E0", "B0", "B_prime", "V0"],
    },
}


def get_eos_initial_guess(v_arr: np.ndarray, e_arr: np.ndarray, model_name: str) -> List[float]:
    """
    Computes numerically robust parameter priors for non-linear curve fitting.
    Estimates B0 via a global 2nd-degree polynomial fit (ASE Parabola Bracketing).
    """
    model_name = model_name.lower().replace("-", "_")
    if model_name == "taylor":
        model_name = "parabolic"

    coeffs = np.polyfit(v_arr, e_arr, deg=2)
    c_quad, b_lin, a_const = coeffs[0], coeffs[1], coeffs[2]

    if c_quad > 1e-12:
        v0_guess = float(-b_lin / (2.0 * c_quad))
        e0_guess = float(a_const + b_lin * v0_guess + c_quad * (v0_guess**2))
        d2e_dv2 = 2.0 * c_quad
        b0_guess = max(1.0, float(v0_guess * d2e_dv2 * EV_PER_ANG3_TO_GPA))
    else:
        min_idx = int(np.argmin(e_arr))
        v0_guess = float(v_arr[min_idx])
        e0_guess = float(e_arr[min_idx])
        b0_guess = 50.0

    v_min, v_max = float(np.min(v_arr)), float(np.max(v_arr))
    v0_guess = float(np.clip(v0_guess, v_min * 0.9, v_max * 1.1))

    if model_name == "parabolic":
        return [e0_guess, b0_guess, v0_guess]
    elif model_name == "bm4":
        bpp_guess = -1.0 / max(b0_guess, 10.0)
        return [e0_guess, b0_guess, 4.0, bpp_guess, v0_guess]
    elif model_name == "sj":
        return [e0_guess, 0.0, 0.0, 0.0]
    else:
        return [e0_guess, b0_guess, 4.0, v0_guess]


def get_eos_bounds(v_arr: np.ndarray, e_arr: np.ndarray, model_name: str) -> Tuple[List[float], List[float]]:
    """
    Constructs strict physical parameter bounds to prevent curve_fit divergence:
    - B0 in [0.01, 3000.0] GPa
    - V0 in [0.5 * V_min, 2.0 * V_max]
    - B' in [1.05, 30.0] as the default fitting prior; analytic limits are handled separately
    """
    model_name = model_name.lower().replace("-", "_")
    if model_name == "taylor":
        model_name = "parabolic"

    v_min, v_max = float(np.min(v_arr)), float(np.max(v_arr))
    e_min, e_max = float(np.min(e_arr)), float(np.max(e_arr))
    e_span = max(abs(e_max - e_min) * 5.0, 50.0)

    e0_bounds = (e_min - e_span, e_max + e_span)
    b0_bounds = (0.01, 3000.0)
    v0_bounds = (v_min * 0.5, v_max * 2.0)
    bp_bounds = (1.05, 30.0)

    if model_name == "parabolic":
        lower = [e0_bounds[0], b0_bounds[0], v0_bounds[0]]
        upper = [e0_bounds[1], b0_bounds[1], v0_bounds[1]]
    elif model_name == "bm4":
        lower = [e0_bounds[0], b0_bounds[0], bp_bounds[0], -10.0, v0_bounds[0]]
        upper = [e0_bounds[1], b0_bounds[1], bp_bounds[1], 10.0, v0_bounds[1]]
    elif model_name == "sj":
        lower = [-np.inf, -np.inf, -np.inf, -np.inf]
        upper = [np.inf, np.inf, np.inf, np.inf]
    else:
        lower = [e0_bounds[0], b0_bounds[0], bp_bounds[0], v0_bounds[0]]
        upper = [e0_bounds[1], b0_bounds[1], bp_bounds[1], v0_bounds[1]]

    return lower, upper


# Backward compatibility functional aliases
birch_murnaghan = eos_bm3_energy
vinet = eos_vinet_energy

__all__ = [
    "EOS_REGISTRY",
    "EV_PER_ANG3_TO_GPA",
    "GPA_TO_EV_PER_ANG3",
    "birch_murnaghan",
    "vinet",
    "fit_sjeos",
    "get_eos_initial_guess",
    "get_eos_bounds",
    "eos_parabolic_energy",
    "eos_parabolic_pressure",
    "eos_murnaghan_energy",
    "eos_murnaghan_pressure",
    "eos_bm3_energy",
    "eos_bm3_pressure",
    "eos_bm4_energy",
    "eos_bm4_pressure",
    "eos_vinet_energy",
    "eos_vinet_pressure",
    "eos_poirier_tarantola_energy",
    "eos_poirier_tarantola_pressure",
    "eos_sj_energy",
    "eos_sj_pressure",
    "eos_anton_schmidt_energy",
    "eos_anton_schmidt_pressure",
]
