"""Modal transport, first-zone momentum and eigenvector projections."""

import numpy as np

from canvas.anharmonic._geometry import nearest_images
from canvas.anharmonic.integration import _multiplets


def zone_images(cart, cell, mesh):
    """Return all first-zone representatives as doubled integer addresses."""
    basis = cell.reciprocal_lattice
    inverse = np.linalg.inv(basis)
    images = []
    for q in cart:
        vectors, _ = nearest_images(q, basis, pbc=cell.pbc)
        images.append(np.rint((vectors @ inverse) * (2 * np.asarray(mesh))).astype(int))
    return images


def normal_mask(images, iq, left, right):
    """Choose zero transfer whenever equivalent zone-face images permit it."""
    a = images[iq]
    return np.array(
        [
            np.any(
                np.all(a[:, None, None] + images[j][:, None] + images[k] == 0, axis=-1)
            )
            for j, k in zip(left, right)
        ]
    )


def atom_weights(eigenvectors, frequencies):
    """Average the mass-weighted projector over unresolved multiplets."""
    weights = np.sum(abs(eigenvectors) ** 2, axis=2).transpose(0, 2, 1)
    for q, row in enumerate(frequencies):
        for group in _multiplets(row):
            weights[q, group] = weights[q, group].mean(axis=0)
    return weights


def cumulative(values, tensors):
    """Sum all modes up to each distinct abscissa, including tied modes."""
    x, index = np.unique(values, return_inverse=True)
    rows = np.zeros((len(x), 3, 3))
    np.add.at(rows, index.ravel(), tensors.reshape(-1, 3, 3))
    return x, np.cumsum(rows, axis=0)


def project(tensors, weights, elements):
    """Resolve the conductivity by frequency rank, atom and chemical species."""
    branch = tensors.sum(axis=0)
    atom = np.zeros((len(elements), 3, 3))
    for i, w in enumerate(weights.transpose(2, 0, 1)):
        active = w > 0
        atom[i] = (tensors[active] * w[active, None, None]).sum(axis=0)
    symbols, ids = np.unique(elements, return_inverse=True)
    species = np.zeros((len(symbols), 3, 3))
    np.add.at(species, ids, atom)
    return branch, atom, symbols, species


def transport_diagnostics(frequencies, linewidths, modal, tensors):
    """Check tensor closure without replacing nonfinite ballistic results."""
    low = (frequencies > 0) & (frequencies <= 1e-4)
    info = dict(
        minimum_frequency_thz=float(np.min(frequencies)),
        near_zero_positive_modes=int(low.sum()),
        negative_linewidths=int(np.count_nonzero(linewidths < 0)),
        finite_transport=bool(np.isfinite(tensors).all() and np.isfinite(modal).all()),
    )
    if info["finite_transport"]:
        reconstructed = modal.sum(axis=(1, 2))
        delta = np.max(abs(tensors - reconstructed))
        asymmetry = np.max(abs(tensors - tensors.swapaxes(-1, -2)))
        bound = 1e-10 + 1e-8 * np.max(abs(tensors))
        minimum = np.linalg.eigvalsh((tensors + tensors.swapaxes(-1, -2)) / 2).min()
        info.update(
            modal_residual_w_m_k=float(delta),
            asymmetry_w_m_k=float(asymmetry),
            minimum_principal_w_m_k=float(minimum),
            tensor_consistent=bool(max(delta, asymmetry, -minimum) <= bound),
        )
    else:
        info["tensor_consistent"] = False
    return info


def directional(tensors, vectors, axis):
    """Return signed conductivity contributions grouped by absolute projected MFP."""
    if not np.isfinite(tensors).all() or not np.isfinite(vectors).all():
        raise ValueError("Directional accumulation requires finite transport. "
                         "Check ballistic modes and scattering channels.")
    modes = np.einsum("i,...ij,j->...", axis, tensors, axis)
    paths = abs(vectors @ axis)
    edges, ids = np.unique(paths, return_inverse=True)
    total = np.cumsum(np.bincount(ids.ravel(), weights=modes.ravel()))
    fraction = total / total[-1] if total[-1] > 0 else np.full_like(total, np.nan)
    return dict(modal=modes, paths=paths, edges=edges, cumulative=total,
                fraction=fraction)


def conductivity_decomposition(archive, cuts_thz):
    """Resolve modal NPZ data over signed frequency intervals and branches.

    Internal cuts define left-closed bins, with unbounded end bins. For RTA
    only, removing channel c rescales each finite modal tensor by the ratio
    Gamma_total / sum(Gamma_remaining). These changes are nonadditive.
    """
    cuts = np.asarray(cuts_thz, float)
    if (cuts.ndim != 1 or not cuts.size or not np.isfinite(cuts).all()
            or np.any(np.diff(cuts) <= 0)):
        raise ValueError("cuts_thz must contain increasing finite frequency cuts.")
    with np.load(archive, allow_pickle=False) as data:
        freq = data["frequencies_thz"]
        modal = data["mode_kappa_tensors"]
        temp = data["temperatures"]
        solver = str(data["solver"].item())
        if (freq.ndim != 2 or temp.ndim != 1
                or modal.shape != (temp.size, *freq.shape, 3, 3)
                or not all(np.isfinite(a).all() for a in (temp, freq, modal))):
            raise ValueError("Expected finite modal tensors [T,q,band,3,3]. "
                             "Check ballistic modes before decomposition.")
        total = data["kappa_tensors"] if "kappa_tensors" in data else None
        channels = {name: data[name + "_linewidths_thz"]
                    for name in ("normal", "umklapp", "boundary", "isotope")}
        if "four_phonon_channels_thz" in data:
            channels.update(zip(("split", "redistribution", "combination"),
                                data["four_phonon_channels_thz"], strict=True))
        stored = data["linewidths_thz"] if "linewidths_thz" in data else None
    bins = np.searchsorted(cuts, freq, side="right")
    bands = np.stack([modal[:, bins == i].sum(axis=1)
                      for i in range(len(cuts) + 1)], axis=1)
    reconstructed = bands.sum(axis=1)
    if total is not None and (
            total.shape != reconstructed.shape or not np.isfinite(total).all()):
        raise ValueError("Expected one finite total tensor per temperature.")
    result = dict(temperatures_k=temp, solver=solver, unit="W/(m K)",
                  normalization="primitive cell volume and full q mesh",
                  cuts_thz=cuts, bands=bands, branches=modal.sum(axis=1),
                  total=total, reconstructed=reconstructed,
                  residual=None if total is None else reconstructed - total,
                  channel_off_delta={}, sensitivity_status="requires_rta")
    if solver != "rta":
        return result
    widths = {}
    for name, value in channels.items():
        if (value.shape not in (freq.shape, modal.shape[:3])
                or not np.isfinite(value).all() or np.any(value < 0)):
            raise ValueError(f"Invalid {name} linewidths (THz).")
        widths[name] = np.broadcast_to(value, modal.shape[:3])
    gamma = sum(widths.values())
    if stored is not None and not np.allclose(stored, gamma, rtol=1e-10, atol=1e-14):
        raise ValueError("Scattering channels do not reconstruct the saved linewidth.")
    result["sensitivity_status"] = "rta_fixed_modes"
    for name in widths:
        other = sum(value for key, value in widths.items() if key != name)
        # A conducting mode with no remaining scattering is ballistic.
        invalid = np.any((other == 0) & np.any(modal != 0, axis=(-1, -2)), axis=(1, 2))
        change = np.divide(widths[name], other, out=np.zeros_like(gamma, dtype=float),
                           where=other > 0)
        delta = np.einsum("tqb,tqbij->tij", change, modal)
        delta[invalid] = np.nan
        result["channel_off_delta"][name] = dict(delta=delta, ballistic=invalid)
    return result


def wigner_conductivity(angular_frequency, linewidth, heat_j_k, velocity_m_s,
                        q_weights, volume_a3):
    """Single-mode Wigner tensor with full angular linewidths, both in rad/s."""
    omega, rate, cv, w = [np.asarray(x,float) for x in (
        angular_frequency, linewidth, heat_j_k, q_weights)]
    v = np.asarray(velocity_m_s, complex)
    if (omega.ndim!=2 or not omega.size or cv.shape!=omega.shape or rate.shape!=omega.shape
            or w.shape!=(len(omega),) or np.any(w<0) or not np.isclose(w.sum(),1.,rtol=1e-9)
            or v.shape!=(*omega.shape,omega.shape[1],3) or np.any(omega<=0)
            or np.any(rate<=0) or np.any(cv<0) or volume_a3<=0
            or not all(np.isfinite(x).all() for x in (omega,rate,cv,w,v,volume_a3))
            or not np.allclose(v,v.swapaxes(1,2).conj(),atol=1e-9,rtol=1e-9)):
        raise ValueError("Match positive resolved modes, linewidths and Hermitian velocity matrices.")
    particle, coherence = np.zeros((2,3,3))
    for freq, width, heat, vel, weight in zip(omega,rate,cv,v,w):
        if np.any(np.diff(np.sort(freq))<=1e-10*freq.max()):
            raise ValueError("An exact multiplet has no unique population/coherence split.")
        half = (width[:,None]+width[None,:])/2
        lorentz = half/((freq[:,None]-freq[None,:])**2+half**2)
        factor = (freq[:,None]+freq[None,:])*.25
        c = heat/freq
        factor *= (c[:,None]+c[None,:])*lorentz*weight/(volume_a3*1e-30)
        diagonal = vel.diagonal(axis1=0,axis2=1).T.real
        particle += (diagonal.T*factor.diagonal()) @ diagonal
        np.fill_diagonal(factor,0.)
        coherence += np.einsum("ij,ija,ijb->ab",factor,vel,vel.conj()).real
    return dict(particle_w_mk=particle, coherence_w_mk=coherence,
                total_w_mk=particle+coherence)


def allen_feldman(angular_frequency, heat_j_k, current_over_hbar, sigma_rad_s,
                  volume_a3):
    """Return the harmonic diffuson tensor for a large disordered cell.

    Current is the *extensive* Hermitian harmonic heat-current matrix
    divided by hbar, [mode,mode,xyz] in m/s². Use positive internal
    angular modes only. Gaussian delta has width sigma in rad/s.
    The sum excludes i=j, and unresolved exact multiplets are rejected.
    This is an alternative to the Wigner estimate, never an additive term.
    """
    w, heat = map(lambda x: np.asarray(x, float), (angular_frequency, heat_j_k))
    current = np.asarray(current_over_hbar, complex)
    if (w.ndim != 1 or len(w) < 2 or heat.shape != w.shape or np.any(w <= 0)
            or current.shape != (len(w), len(w), 3) or np.any(heat < 0)
            or min(sigma_rad_s, volume_a3) <= 0
            or not all(np.isfinite(x).all() for x in (
                w, heat, current, sigma_rad_s, volume_a3))
            or not np.allclose(current, current.swapaxes(0, 1).conj(),
                               atol=1e-9, rtol=1e-9)):
        raise ValueError("Match positive modes, Hermitian currents, volume and width.")
    if np.min(np.diff(np.sort(w))) <= 1e-10 * w.max():
        raise ValueError("Degenerate multiplets need a block heat-current treatment.")
    # D_i = pi / omega_i² sum_(j != i) J_ij J_ji delta(omega_i - omega_j).
    # Contract one row at a time to avoid a full mode-pair tensor of dyads.
    diffusion = np.empty((len(w), 3, 3))
    for i, freq in enumerate(w):
        delta = np.exp(-.5*((freq-w)/sigma_rad_s)**2) / (np.sqrt(2*np.pi)*sigma_rad_s)
        delta[i] = 0.
        dyad = (current[i].T * delta) @ current[i].conj()
        diffusion[i] = np.pi * dyad.real / freq**2
    return dict(diffusivity_m2_s=diffusion,
                conductivity_w_mk=np.einsum("i,ijk->jk", heat, diffusion)
                / (volume_a3*1e-30), sigma_rad_s=sigma_rad_s)
