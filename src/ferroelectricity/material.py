"""Cubic-parent constrained free energy and small-strain response in SI."""

import numpy as np

from .domains import wall_profile


def _terms(p):
    x = np.asarray(p, float)
    if x.ndim != 2 or x.shape[1] != 3 or not len(x) or not np.isfinite(x).all():
        raise ValueError("Supply finite Cartesian polarizations in C/m².")
    u = x*x
    s = u.sum(axis=1)
    return np.stack((s, (u**2).sum(axis=1), (u*np.roll(u, 1, axis=1)).sum(axis=1),
                     (u**3).sum(axis=1), (u**2*(s[:, None]-u)).sum(axis=1),
                     u.prod(axis=1)), axis=1)


def fit_cubic_landau(p_c_m2, delta_f_j_m3, *, reference, boundary, temperature_k=None):
    """Fit m-3m invariants through sixth order with optional linear temperature slopes."""
    design = _terms(p_c_m2)
    y = np.asarray(delta_f_j_m3, float)
    if (not reference or boundary not in ("clamped", "free") or y.shape != (len(design),)
            or not np.isfinite(y).all() or np.any(abs(y[design[:, 0] == 0]) > 1e-8)):
        raise ValueError("Use energy differences from the same P=0 reference and boundary.")
    limits, origin = None, 0.
    if temperature_k is not None:
        t = np.asarray(temperature_k, float)
        if (t.shape != y.shape or not np.isfinite(t).all() or np.any(t < 0)
                or np.unique(t).size < 2):
            raise ValueError("Supply multiple constrained free-energy temperatures.")
        origin = float(t.mean())
        limits = (float(t.min()), float(t.max()))
        design = np.column_stack((design, (t-origin)[:, None]*design))
    scale = np.linalg.norm(design, axis=0)
    if np.any(scale == 0):
        raise ValueError("Insufficient independent polar directions.")
    coeff, _, rank, sv = np.linalg.lstsq(design/scale, y, rcond=None)
    if rank < design.shape[1]:
        raise ValueError("Insufficient independent directions and temperatures.")
    coeff /= scale
    return dict(reference=reference, boundary=boundary, temperature_range_k=limits,
                origin_k=origin, condition=sv[0]/sv[-1], coefficients=coeff[:6],
                slope=None if limits is None else coeff[6:],
                residual_j_m3=design @ coeff-y,
                terms=["sum(Pi²)", "sum(Pi⁴)", "sum(i<j,Pi²Pj²)", "sum(Pi⁶)",
                       "sum(i!=j,Pi⁴Pj²)", "Px²Py²Pz²"])


def electrostriction(p_c_m2, relaxed_strain):
    """Fit eta_free(P) relative to the P=0 crystal in engineering Voigt order."""
    _terms(p_c_m2)
    x, y, z = np.asarray(p_c_m2).T
    design = np.column_stack((x*x, y*y, z*z, y*z, x*z, x*y))
    strain = np.asarray(relaxed_strain, float)
    if strain.shape != design.shape or not np.isfinite(strain).all():
        raise ValueError("Supply finite strain for each polarization.")
    q, _, rank, _ = np.linalg.lstsq(design, strain, rcond=None)
    if rank != 6:
        raise ValueError("Need six independent polarization products.")
    return dict(q_m4_c2=q.T, residual=strain-design @ q)


def phase_candidates(model, p_c_m2, field_v_m, *, temperature_k=None,
                     stiffness_pa=None, q_m4_c2=None, fixed_strain=None):
    """Compare supplied candidates under fixed field and mixed strain/stress conditions."""
    p = np.asarray(p_c_m2, float)
    e = np.asarray(field_v_m, float)
    if e.shape != (3,) or not np.isfinite(e).all():
        raise ValueError("Require a finite Cartesian field in V/m.")
    coeff = np.asarray(model["coefficients"], float)
    limits = model["temperature_range_k"]
    if limits is not None:
        if temperature_k is None or not limits[0] <= temperature_k <= limits[1]:
            raise ValueError("Supply a temperature inside the fitted interval.")
        coeff = coeff + (temperature_k-model["origin_k"]) * np.asarray(
            model["slope"], float)
    elif temperature_k is not None:
        raise ValueError("Static fits have no temperature dependence.")
    energy = _terms(p) @ coeff - p @ e
    strain = None
    if stiffness_pa is not None or q_m4_c2 is not None or fixed_strain is not None:
        if model["boundary"] != "clamped":
            raise ValueError("A free-crystal fit already includes strain relaxation.")
        c, q = (np.asarray(x, float) for x in (stiffness_pa, q_m4_c2))
        if (c.shape != (6,6) or q.shape != (6,6) or not np.isfinite([c, q]).all()
                or not np.allclose(c, c.T) or np.linalg.eigvalsh(c).min() <= 0):
            raise ValueError("Supply stable stiffness in Pa and a 6x6 Q matrix.")
        x, y, z = p.T
        eta0 = np.column_stack((x*x, y*y, z*z, y*z, x*z, x*y)) @ q.T
        fixed = fixed_strain or {}
        if (any(i not in range(6) for i in fixed)
                or not np.isfinite(list(fixed.values())).all()):
            raise ValueError("Fix engineering strain components by zero-based index.")
        free = [i for i in range(6) if i not in fixed]
        strain = np.zeros_like(eta0)
        for i, value in fixed.items():
            strain[:, i] = value
        if free:
            rhs = ((eta0-strain) @ c)[:, free]
            strain[:, free] = np.linalg.solve(c[np.ix_(free, free)], rhs.T).T
        energy += ((strain @ c)*(.5*strain-eta0)).sum(axis=1)
    return dict(energy_j_m3=energy, equilibrium_indices=np.flatnonzero(np.isclose(
                energy, energy.min(), rtol=1e-12, atol=1e-10)), strain=strain,
                temperature_k=temperature_k, field_v_m=e, fixed_strain=fixed_strain)


def wall_gradient(records, *, boundary, threshold_c_m2):
    """Fit one positive scalar G to periodic neutral 180° wall profiles."""
    if not boundary or not np.isfinite(threshold_c_m2) or threshold_c_m2 <= 0:
        raise ValueError("State the boundary and a positive domain threshold.")
    output, fit = [], []
    for row in records:
        area = float(row["area_a2"])
        x = np.asarray(row["profile"]["layer_distance_a"], float)
        p = np.asarray(row["profile"]["projected_p_c_m2"], float)
        if (row["boundary"] != boundary or row["wall_kind"] != "neutral_180"
                or not np.isfinite(area) or area <= 0 or p.ndim != 1 or len(p) < 6
                or x.shape != p.shape or not np.isfinite([p,x]).all()
                or x[1] <= x[0] or not np.allclose(np.diff(x), x[1]-x[0])):
            raise ValueError("Use matched periodic neutral walls on a uniform layer grid.")
        dx = x[1]-x[0]
        walls = wall_profile(p, dx, threshold_c_m2)
        if len(walls) != row["wall_count"] or not walls:
            raise ValueError("A wall was lost or its expected count is incorrect.")
        factor = .5*np.sum((np.roll(p, -1)-p)**2)/(dx*1e-10*len(walls))
        known = np.asarray([row[k+"_j_m2"] for k in ("bulk","elastic","electrostatic")])
        total = row["cell_excess_ev"]*16.02176634/(area*len(walls))
        if not np.isfinite(known).all() or not np.isfinite(total):
            raise ValueError("All energy terms are required.")
        if not row.get("held_out", False):
            fit.append((factor, total-known.sum()))
        output.append(dict(walls=walls, area_a2=area, total_j_m2=total, known_j_m2=known,
                           gradient_factor=factor, held_out=row.get("held_out", False)))
    if not fit:
        raise ValueError("Need a training profile.")
    design, y = np.asarray(fit).T
    g = (design @ y)/(design @ design)
    if g <= 0:
        raise ValueError("No positive gradient coefficient is supported.")
    for row in output:
        row["gradient_j_m2"] = g*row["gradient_factor"]
        row["residual_j_m2"] = row["total_j_m2"]-row["known_j_m2"].sum()-row["gradient_j_m2"]
    return dict(gradient_coefficient_j_m3_c_minus2=g, boundary=boundary, rows=output)


def pyroelectric(temperatures_k, phase, clamped_p, thermal_strain, piezo_c_m2, free_p):
    """Differentiate within consecutive phase segments and test the thermal chain rule."""
    t, p, strain, e, free = [np.asarray(x, float) for x in (
        temperatures_k, clamped_p, thermal_strain, piezo_c_m2, free_p)]
    labels = np.asarray(phase)
    n = len(t)
    if (t.shape != (n,) or n < 2 or labels.shape != t.shape or (np.diff(t)<=0).any()
            or np.any(t < 0) or p.shape != (n,3) or free.shape != p.shape
            or strain.shape != (n,6) or e.shape != (n,3,6)
            or not all(np.isfinite(x).all() for x in (t,p,strain,e,free))):
        raise ValueError("Match all temperature, phase, P, strain and piezo arrays.")
    rows = []
    for ids in np.split(np.arange(n), np.flatnonzero(labels[1:] != labels[:-1])+1):
        row = dict(indices=ids, phase=labels[ids[0]], status="insufficient_temperatures")
        if len(ids) >= 2:
            primary, alpha, observed = [np.gradient(x[ids], t[ids], axis=0,
                                                  edge_order=min(2, len(ids)-1))
                                        for x in (p, strain, free)]
            secondary = np.einsum("tij,tj->ti", e[ids], alpha)
            total = primary+secondary
            row.update(primary=primary, secondary=secondary, total=total, observed=observed,
                       residual=total-observed, status="single_phase")
        rows.append(row)
    return rows


def series_capacitance(p_c_m2, density_j_m3, *, thickness_m, background_relative,
                       electrode_capacitance_f_m2):
    """Stationary uniform film branch in series with positive electrode capacitance."""
    from scipy.constants import epsilon_0

    p, energy = np.asarray(p_c_m2, float), np.asarray(density_j_m3, float)
    inputs = [thickness_m, background_relative, electrode_capacitance_f_m2]
    if (p.ndim != 1 or len(p)<5 or np.any(np.diff(p)<=0) or p.shape != energy.shape
            or not np.isfinite([p,energy]).all() or min(inputs)<=0
            or not np.isfinite(inputs).all()):
        raise ValueError("Provide a positive series stack and increasing polarization grid.")
    eps = epsilon_0 * background_relative
    t, ce = thickness_m, electrode_capacitance_f_m2
    field = np.gradient(energy, p, edge_order=2)
    slope = np.gradient(field, p, edge_order=2)
    charge = p + eps*field
    frozen = 1+eps*slope
    curvature = np.divide(t*slope, frozen, out=np.full_like(p, np.nan), where=frozen > 0)
    stable = (frozen > 0) & (curvature+1/ce > 0)
    return dict(displacement_c_m2=charge, bias_v=t*field+charge/ce,
                zero_bias_depolarizing_v_m=-p/(eps+t*ce),
                film_inverse_m2_f=curvature, stack_inverse_m2_f=curvature+1/ce,
                stable_at_bias=stable, stabilized_negative=stable & (curvature<0))


def texture_charges(p_grid, *, floor_c_m2, periodic):
    """Counterclockwise winding and oriented solid angles on a two-dimensional grid."""
    p = np.asarray(p_grid, float)
    if (p.ndim != 3 or min(p.shape[:2]) < 2 or p.shape[2] != 3
            or not np.isfinite(p).all() or not np.isfinite(floor_c_m2)
            or floor_c_m2<=0 or type(periodic) is not bool):
        raise ValueError("Supply [x,y,3] polarizations, a positive mask floor and boundary.")
    corners = [np.roll(p, (-i,-j), axis=(0,1)) for i,j in ((0,0),(1,0),(1,1),(0,1))]
    if not periodic:
        corners = [v[:-1,:-1] for v in corners]
    v = np.asarray(corners)
    planar = v[...,0]+1j*v[...,1]
    delta = np.angle(np.roll(planar,-1,axis=0)*np.conj(planar))
    invalid = np.any((abs(planar)<floor_c_m2) | np.isclose(abs(delta),np.pi), axis=0)
    winding = np.ma.masked_array(delta.sum(axis=0)/(2*np.pi), mask=invalid)
    norms = np.linalg.norm(v, axis=-1)
    u = v/np.maximum(norms, floor_c_m2)[...,None]
    def angle(a,b,c):
        det = (a*np.cross(b,c)).sum(axis=-1)
        dot = 1+(a*b+b*c+c*a).sum(axis=-1)
        return 2*np.arctan2(det,dot), (abs(det)<1e-12) & (dot<=0)
    a, b, c, d = u
    one, left = angle(a,b,c)
    two, right = angle(a,c,d)
    bad = np.any(norms<floor_c_m2, axis=0) | left | right
    charge = np.ma.masked_array((one+two)/(4*np.pi), mask=bad)
    return dict(winding=winding, charge=charge, net_charge=None if bad.any() else float(charge.sum()),
                periodic=periodic, floor_c_m2=floor_c_m2)
