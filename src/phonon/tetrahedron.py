"""CANVAS phonon tetrahedron integration.

The public classes and method signatures are compatible with the original
module.  The linear-tetrahedron (LTM) component evaluates exact isoenergy
sections and linearly interpolated projection weights.

The 'blochl' method adds the Blöchl-Jepsen-Andersen (1994) correction to
*integrated vertex-projected observables*, using their corrected occupation
weights (Eq. 22). The differential projected DOS is the energy derivative of
those corrected projected cumulative weights. For a constant observable the
correction vanishes identically: the total DOS remains the linear-tetrahedron
DOS. This is a rigorous statement, not a fallback.

Reference:
    P. E. Blöchl, O. Jepsen, O. K. Andersen,
    Physical Review B 49, 16223 (1994), Eq. (22).

This approach is distinct from adding a fitted, nonphysical curvature envelope
to the total DOS. It is also NOT a claim that the entire VASP ISMEAR=-5
implementation, including its occupation handling and self-consistency, is
reproduced here.
"""
from __future__ import annotations

import time
import warnings
from typing import Optional, Sequence, Tuple
import matplotlib.pyplot as plt
import numpy as np

from canvas.core import _native


class TetrahedronTopology:
    """Six-tetrahedron decomposition of a periodic reciprocal-space mesh.

    Rows of ``reciprocal_lattice`` are reciprocal basis vectors.  Each mesh
    parallelepiped is divided into six tetrahedra around its shortest body
    diagonal; each tetrahedron has 1/(6*N_k) Brillouin-zone weight.
    """

    def __init__(self, reciprocal_lattice: np.ndarray, mesh: Sequence[int] | np.ndarray) -> None:
        self.reciprocal_lattice = np.asarray(reciprocal_lattice, dtype=np.float64)
        self.mesh = np.asarray(mesh, dtype=np.int64)
        if self.reciprocal_lattice.shape != (3, 3) or not np.all(np.isfinite(self.reciprocal_lattice)):
            raise ValueError("reciprocal_lattice must be a finite 3x3 matrix")
        if self.mesh.shape != (3,) or np.any(self.mesh < 2):
            raise ValueError("Tetrahedron integration requires three mesh sizes >= 2")
        if abs(np.linalg.det(self.reciprocal_lattice)) < 1e-14:
            raise ValueError("reciprocal lattice is singular")
        self.num_k = int(np.prod(self.mesh))
        self.microzone_lattice = self.reciprocal_lattice / self.mesh[:, None]
        self.shortest_diag = self._find_shortest_diagonal()
        self.base_tetrahedra = self._build_base_tetrahedra(self.shortest_diag)
        self.tetra_indices = self._build_mesh_connectivity()

    def _find_shortest_diagonal(self) -> int:
        a, b, c = self.microzone_lattice
        d = np.array([a+b+c, -a+b+c, a-b+c, a+b-c])
        return int(np.argmin(np.sum(d*d, axis=1)))

    @staticmethod
    def _build_base_tetrahedra(diag_idx: int) -> np.ndarray:
        """Generate six tetrahedra sharing the chosen body diagonal.

        Corner bits are ordered (x,y,z) as 0,1,2,3,4,5,6,7 with x the
        least significant bit.  Consecutive points around the diagonal form
        a six-edge cycle. This ensures six nonoverlapping equal volumes.
        """
        if diag_idx not in (0, 1, 2, 3):
            raise ValueError(f"Invalid diagonal index: {diag_idx}")
        axes = ((0, 7), (1, 6), (2, 5), (3, 4))
        start, end = axes[diag_idx]
        bits = np.array([[i & 1, (i >> 1) & 1, (i >> 2) & 1] for i in range(8)])
        # Vertices adjacent to the first diagonal endpoint form a triangle;
        # vertices adjacent to the second endpoint form another triangle.
        near = [i for i in range(8) if np.count_nonzero(bits[i] != bits[start]) == 1]
        far = [i for i in range(8) if np.count_nonzero(bits[i] != bits[end]) == 1]
        cycle = []
        for n in near:
            for f in far:
                if np.count_nonzero(bits[n] != bits[f]) == 1:
                    cycle.append((n, f))
        # Six edges of a hexagonal ring, each with both diagonal endpoints.
        out = np.array([[start, end, n, f] for n, f in cycle], dtype=np.int64)
        if out.shape != (6, 4):
            raise RuntimeError("invalid tetrahedron tiling")
        return out

    def _build_mesh_connectivity(self) -> np.ndarray:
        n1, n2, n3 = self.mesh
        offsets = np.array([[0,0,0],[1,0,0],[0,1,0],[1,1,0],
                            [0,0,1],[1,0,1],[0,1,1],[1,1,1]], dtype=int)
        grid = np.stack(np.meshgrid(np.arange(n1), np.arange(n2), np.arange(n3),
                                    indexing='ij'), axis=-1).reshape(-1, 3)
        corners = (grid[:, None, :] + offsets[None, :, :]) % self.mesh
        lin = (corners[..., 0] * n2 + corners[..., 1]) * n3 + corners[..., 2]
        return lin[:, self.base_tetrahedra].reshape(-1, 4)


class ProductionBlochlEngine:
    """Linear and corrected Blöchl tetrahedron DOS/PDOS evaluator.

    The Blöchl correction is defined on occupied vertex weights. Given a
    tetrahedron T with four eigenfrequencies e_i, its normalized unprojected
    spectral density D_T(w), and a vertex observable X_i:

       delta N_X,T(w) = D_T(w) / 40 * sum_i X_i * sum_j (e_j-e_i).

    For a constant X_i this correction is zero. For projected DOS, X_i is
    the atomic participation at a tetrahedron vertex. The derivative of
    N_X,T(w) produces a frequency-dependent corrected projected DOS.

    Numerical differentiation is applied *after* assembling the analytic
    cumulative correction over the full mesh. This minimizes cancellation
    errors and keeps the full energy-grid choice in one place.
    """

    def __init__(self, topology: TetrahedronTopology, tol: float = 1e-10) -> None:
        self.topology = topology
        self.num_k = topology.num_k
        self.tol = float(tol)
        if not np.isfinite(self.tol) or self.tol <= 0:
            raise ValueError("tol must be positive")

    def compute_blochl_curvatures(self, flat_evals: np.ndarray) -> np.ndarray:
        """Legacy diagnostic six-neighbor curvature proxy, NOT Blöchl weights."""
        n1,n2,n3 = self.topology.mesh
        e = np.asarray(flat_evals, dtype=float).reshape(n1,n2,n3)
        lap = sum(np.roll(e, shift, axis=ax) for ax in range(3) for shift in (-1,1)) - 6*e
        return (lap / 40.0).reshape(-1)

    def _inputs(self, eigenvalues, energy_grid, method, projections):
        """Validate shared point and finite-volume integration inputs."""
        method = str(method).strip().lower()
        if method not in ('ltm', 'blochl'):
            raise ValueError("method must be 'ltm' or 'blochl'")
        grid = np.asarray(energy_grid, dtype=float)
        if (
            grid.ndim != 1 or grid.size < 3 or not np.all(np.isfinite(grid))
            or np.any(np.diff(grid) <= 0)
        ):
            raise ValueError(
                "energy_grid must be finite, strictly increasing, and contain >= 3 nodes"
            )
        ev = np.asarray(eigenvalues, dtype=float)
        if not ev.size or ev.size % self.num_k or not np.all(np.isfinite(ev)):
            raise ValueError("eigenvalues must contain N_k rows and finite values")
        ev = ev.reshape(self.num_k, -1)
        proj = None
        if projections is not None:
            proj = np.asarray(projections, dtype=float)
            if proj.size % (self.num_k * ev.shape[1]):
                raise ValueError("projections dimensions incompatible with eigenvalues")
            proj = proj.reshape(self.num_k, ev.shape[1], -1)
            if not np.all(np.isfinite(proj)):
                raise ValueError("projections contain nonfinite weights")

        return method, grid, ev, proj

    def integrate_bins(self, eigenvalues, energy_grid, method="ltm", projections=None):
        """Average the spectral measure over the cells of a trapezoidal grid.

        Unlike point evaluation in integrate(), even a peak entirely between
        nodes contributes its exact weight. The two outer edges are the grid
        endpoints. An atom of spectral mass on an internal edge goes left.
        """
        method, grid, ev, proj = self._inputs(
            eigenvalues, energy_grid, method, projections
        )
        edges = np.r_[grid[0], grid[:-1] + np.diff(grid) / 2, grid[-1]]
        widths = np.diff(edges)
        if np.any(widths <= 0):
            raise ValueError("Frequency grid is too fine to resolve bin edges")
        ids = self.topology.tetra_indices
        channels = 0 if proj is None else proj.shape[-1]
        mass = np.zeros((grid.size, 1 + channels))
        for band in range(ev.shape[1]):
            energies = ev[ids, band]
            order = np.argsort(energies, axis=1)
            e = np.take_along_axis(energies, order, axis=1)
            p = None
            if proj is not None:
                p = proj[np.take_along_axis(ids, order, axis=1), band]

            # Full occupations are steps at the upper vertex. Difference
            # those steps directly to avoid subtracting large cumulative sums.
            end = np.searchsorted(edges, e[:, 3], side="left")
            inside = (end > 0) & (end < len(edges))
            bins = end[inside] - 1
            mass[:, 0] += np.bincount(bins, minlength=grid.size)
            if p is not None:
                np.add.at(mass[:, 1:], bins, p[inside].mean(axis=1))

            # Only a flat mode can carry finite mass exactly at the left edge.
            left = (e[:, 0] == edges[0]) & (end == 0)
            mass[0, 0] += left.sum()
            if p is not None:
                mass[0, 1:] += p[left].mean(axis=1).sum(axis=0)

            # Partial occupations exist only between the outer vertices.
            # Bound temporary storage even for a very large reciprocal mesh.
            start = np.searchsorted(edges, e[:, 0], side="right")
            counts = np.maximum(end - start, 0)
            partial = np.zeros((len(edges), 1 + channels))
            block = max(1, 131072 // (1 + channels))
            offsets = np.cumsum(counts)
            for lo in range(0, offsets[-1], block):
                pair = np.arange(lo, min(lo + block, offsets[-1]))
                rows = np.searchsorted(offsets, pair, side="right")
                edge = end[rows] - (offsets[rows] - pair)
                volume, moments, density = self._occupied(e[rows], edges[edge])
                partial[:, 0] += np.bincount(
                    edge, weights=volume, minlength=len(edges)
                )
                if p is not None:
                    if method == "blochl":
                        # Eq. 22. Center relative frequencies before taking
                        # their mean to resolve nearly degenerate vertices.
                        shift = e[rows] - e[rows, :1]
                        moments += (density / 10)[:, None] * (
                            shift.mean(axis=1, keepdims=True) - shift
                        )
                    values = np.einsum("ij,ijc->ic", moments, p[rows])
                    np.add.at(partial[:, 1:], edge, values)
            mass += np.diff(partial, axis=0)
        mass /= len(ids) * widths[:, None]
        return mass[:, 0], None if proj is None else mass[:, 1:]

    @staticmethod
    def _occupied(e, w):
        """Clipped volume, integrals of four barycentric coordinates and DOS.

        Each row satisfies e0 < w < e3. A clipped simplex contributes its
        volume times the mean of its four vertices. Crossed edges alone enter
        the denominators, including at repeated interior frequencies.
        """
        volume = np.empty(len(w))
        moments = np.empty_like(e)
        density = np.empty_like(w)
        native = _native.select("occupied", len(w) >= 2048)
        if (native and w.ndim == 1 and e.shape == (len(w), 4)
                and e.dtype == w.dtype == np.float64 and moments.flags.c_contiguous):
            native(len(w), np.ascontiguousarray(e), np.ascontiguousarray(w),
                   volume, moments, density)
            return volume, moments, density
        for upper in (False, True):
            mask = (w >= e[:, 2]) if upper else (w < e[:, 1])
            v = e[mask, ::-1] if upper else e[mask]
            r = (w[mask, None] - v[:, :1]) / (v[:, 1:] - v[:, :1])
            fraction = r.prod(axis=1)
            centroid = np.column_stack((4 - r.sum(axis=1), r)) / 4
            integral = fraction[:, None] * centroid
            volume[mask] = 1 - fraction if upper else fraction
            moments[mask] = .25 - integral[:, ::-1] if upper else integral
            density[mask] = 3 * r[:, 0] * r[:, 1] / abs(v[:, 3] - v[:, 0])

        mid = (e[:, 1] <= w) & (w < e[:, 2])
        v = e[mid]
        low = v[:, [0, 0, 1, 1]]
        high = v[:, [2, 3, 3, 2]]
        a, b, c, d = ((w[mid, None] - low) / (high - low)).T
        # Intersections P,Q,R,S on edges 02,03,13,12. Split the occupied
        # polyhedron into (0,1,P,Q), (1,P,Q,R) and (1,P,S,R).
        first = a * b
        second = a * c * (1 - b)
        third = c * d * (1 - a)
        volume[mid] = first + second + third
        moments[mid] = (
            first[:, None] * np.column_stack((3 - a - b, np.ones_like(a), a, b))
            + second[:, None] * np.column_stack((2 - a - b, 2 - c, a, b + c))
            + third[:, None] * np.column_stack((1 - a, 3 - c - d, a + d, c))
        ) / 4
        density[mid] = 3 * (b * (1 - c) + c * (1 - d)) / (v[:, 2] - v[:, 0])
        return volume, moments, density

    def integrate(self, eigenvalues: np.ndarray, energy_grid: np.ndarray,
                  method: str = 'blochl', projections: Optional[np.ndarray] = None
                  ) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray]:
        """Return (DOS, projected DOS or None, integrated total DOS).

        Values here are point samples. For quadrature on an output grid use
        integrate_bins(), which retains the weight of unresolved bands.
        This method preserves the original signature, channel ordering and
        shapes of CANVAS.  ``method='ltm'`` uses standard linear tetrahedra.
        ``method='blochl'`` adds the Blöchl occupation-weight correction to
        vertex-dependent observables (e.g. atomic mode projections).

        Important physical properties
        -----------------------------
        1. For the total DOS, X_i = 1, so delta N_total = 0 exactly.
           Consequently, the 'ltm' and 'blochl' total DOS are identical.
        2. For a complete set of projector channels with sum_c X_ic = 1,
           the correction sums to zero over channels at each frequency:
           sum_c delta PDOS_c(w) = 0.
        3. Corrected spectral weights are not guaranteed to be nonnegative
           at *every individual frequency*. Small negative projected values
           may occur due to the asymptotic correction and the discretized
           differentiation. No clipping or rescaling is performed here.
        4. The 1/40 coefficient applies to the *normalized tetrahedron DOS*
           associated with each tetrahedron. The entire mesh is normalized
           by the number of tetrahedra at the end.
        """
        method, grid, ev, proj = self._inputs(
            eigenvalues, energy_grid, method, projections
        )
        dos = np.zeros(len(grid), dtype=float)
        idos = np.zeros(len(grid), dtype=float)
        nchan = 0 if proj is None else proj.shape[-1]
        pdos = np.zeros((len(grid), nchan), dtype=float) if proj is not None else None
        # Corrected integrated projector weights as a function of frequency.
        # The spectral derivative of this function will be the correction to
        # PDOS. It is identically zero for the total DOS (unit projector).
        occupation_correction = (
            np.zeros((len(grid), nchan), dtype=float)
            if method == 'blochl' and proj is not None else None
        )
        tetra_ids = self.topology.tetra_indices
        nt = tetra_ids.shape[0]
        for b in range(ev.shape[1]):
            et = ev[tetra_ids, b]
            pt = proj[tetra_ids, b, :] if proj is not None else None
            order = np.argsort(et, axis=1, kind='stable')
            es = np.take_along_axis(et, order, axis=1)
            ps = np.take_along_axis(pt, order[:, :, None], axis=1) if pt is not None else None

            # Eq. (22) of Blöchl, Jepsen & Andersen (1994):
            # delta w_i,T(E) = D_T(E)/40 * sum_j (e_j-e_i).
            # The observable projected onto tetrahedron vertices contributes
            # delta N_X,T(E) = sum_i X_i * delta w_i,T(E).
            # Collect its scalar coefficient A_T = (1/40)*sum_i X_i*(4 ebar - 4 e_i)
            # and supply it as a *constant* extra channel to the existing
            # exact tetrahedron integration kernel. The kernel then returns
            # A_T * D_T(E), namely the correction to cumulative X weight.
            if occupation_correction is not None:
                energy_mean = es.mean(axis=1, keepdims=True)
                correction_coefficient = np.einsum(
                    'tvc,tv->tc', ps, energy_mean - es, optimize=True
                ) / 10.0
                # Repeating A_T at all four corners makes its linear
                # barycentric interpolation exactly constant.
                extra = np.broadcast_to(
                    correction_coefficient[:, None, :], ps.shape
                )
                ps_extended = np.concatenate((ps, extra), axis=-1)
            else:
                ps_extended = ps

            d, p, c = self._integrate_single_band(
                es, None, ps_extended, grid, self.tol
            )
            dos += d / nt
            idos += c / nt
            if pdos is not None:
                if p is None:
                    raise RuntimeError("Projected DOS integration returned no channels")
                pdos += p[:, :nchan] / nt
                if occupation_correction is not None:
                    occupation_correction += p[:, nchan:] / nt

        if occupation_correction is not None:
            # N_X^B(E) = N_X^LTM(E) + delta N_X(E).
            # Therefore PDOS^B(E) = PDOS^LTM(E) + d/dE delta N_X(E).
            # Numerical differentiation is a controlled approximation whose
            # error decreases as energy_grid is refined. The interior
            # derivative is second-order on uniform or nonuniform grids.
            pdos += np.gradient(
                occupation_correction, grid, axis=0, edge_order=2
            )

        return dos, pdos, idos

    @staticmethod
    def _integrate_single_band(e_sorted: np.ndarray, d_sorted: Optional[np.ndarray],
                               p_sorted: Optional[np.ndarray], energy_grid: np.ndarray,
                               tol: float) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray]:
        """Exact contour-section integration on a canonical unit tetrahedron.

        For a linear frequency field E(x)=sum_i lambda_i E_i, intersection
        points of the plane E(x)=w with the six edges form either a triangle
        (one-versus-three corners) or quadrilateral (two-versus-two). The DOS
        contribution equals 6 A_section / |grad E| because the reference
        tetrahedron has volume 1/6. A linearly interpolated vertex projection
        integrates exactly by taking its average over each section triangle.

        For completely flat tetrahedra a delta peak is distributed over grid
        nodes with trapezoidal quadrature weights, preserving its integral
        even at either endpoint. IDOS uses the Heaviside step for flat modes.
        """
        e = np.asarray(e_sorted, dtype=float)
        wgrid = np.asarray(energy_grid, dtype=float)
        if e.ndim != 2 or e.shape[1] != 4:
            raise ValueError('e_sorted must have shape (N_tetra,4)')
        if np.any(np.diff(e,axis=1) < -tol):
            raise ValueError('tetrahedron energies must be sorted')
        if d_sorted is not None:
            warnings.warn('d_sorted correction ignored: only derived LTM weights are supported', RuntimeWarning, stacklevel=2)
        p = None if p_sorted is None else np.asarray(p_sorted,dtype=float)
        if p is not None and p.shape[:2] != e.shape:
            raise ValueError('p_sorted shape must be (N_tetra,4,N_channel)')
        nw = len(wgrid)
        dos = np.zeros(nw)
        idos = np.zeros(nw)
        pdos = np.zeros((nw,p.shape[-1])) if p is not None else None
        flat = (e[:,3]-e[:,0] <= tol)
        if np.any(flat):
            ee = np.mean(e[flat],axis=1)
            idos += np.searchsorted(np.sort(ee), wgrid, side="right")
            # A delta peak outside the requested interval has no spectral
            # density on this grid. Keep its cumulative occupation above,
            # rather than moving missing spectral weight to an endpoint.
            in_grid = (ee >= wgrid[0]) & (ee <= wgrid[-1])
            ee = ee[in_grid]
            trapezoid_weights = np.empty(nw)
            dw = np.diff(wgrid)
            trapezoid_weights[0]=dw[0]/2; trapezoid_weights[-1]=dw[-1]/2
            trapezoid_weights[1:-1] = (dw[:-1]+dw[1:])/2
            pos = np.searchsorted(wgrid,ee,side='left')
            pos = np.clip(pos,1,nw-1)
            t = np.clip((ee-wgrid[pos-1])/(wgrid[pos]-wgrid[pos-1]),0,1)
            a,b = pos-1,pos
            np.add.at(dos,a,(1-t)/trapezoid_weights[a])
            np.add.at(dos,b,t/trapezoid_weights[b])
            if pdos is not None:
                pf=np.mean(p[flat][in_grid],axis=1)
                np.add.at(
                    pdos, a, (1 - t)[:, None] * pf / trapezoid_weights[a, None]
                )
                np.add.at(pdos, b, t[:, None] * pf / trapezoid_weights[b, None])
        e=e[~flat]
        if p is not None: p=p[~flat]
        if len(e)==0: return dos,pdos,idos
        if np.all(np.diff(e, axis=1) >= 0):
            d, projected, cumulative = ProductionBlochlEngine._sorted_sections(
                e, p, wgrid
            )
            dos += d
            idos += cumulative
            if pdos is not None:
                pdos += projected
            return dos, pdos, idos
        # The legacy API accepts inversions smaller than tol. Preserve its
        # general section construction for those almost-sorted inputs.
        # Vertices of a canonical simplex (volume 1/6).
        coords = np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
        edges = [(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)]
        gradient = e[:,1:]-e[:,[0]]
        grad_norm = np.linalg.norm(gradient,axis=1)
        # Edge interpolation is only performed for crossed edges. A fixed
        # crossing mask gives a consistent triangle or quadrilateral ordering.
        for iw,w in enumerate(wgrid):
            idos[iw] += np.count_nonzero(e[:,3] <= w)
            active = (e[:,0] < w) & (w < e[:,3])
            if not np.any(active): continue
            ea=e[active]; ga=grad_norm[active]
            pa=p[active] if p is not None else None
            lower = ea <= w
            indices=np.flatnonzero(active)
            for mask_code in range(1,15):
                bitmask = np.array([(mask_code>>i)&1 for i in range(4)],dtype=bool)
                select = np.all(lower==bitmask[None,:],axis=1)
                if not np.any(select): continue
                es=ea[select]; gs=ga[select]
                ps=pa[select] if pa is not None else None
                low=np.where(bitmask)[0].tolist(); high=np.where(~bitmask)[0].tolist()
                if len(low)==1:
                    pairs=[(low[0],hi) for hi in high]
                elif len(low)==3:
                    pairs=[(lo,high[0]) for lo in low]
                elif len(low)==2:
                    a,b=low; c,d=high
                    pairs=[(a,c),(a,d),(b,d),(b,c)]
                else: continue
                xyz=[]; bary=[]
                for i,j in pairs:
                    v=(w-es[:,i])/(es[:,j]-es[:,i])
                    v=np.clip(v,0,1)
                    xyz.append(coords[i][None,:]+v[:,None]*(coords[j]-coords[i])[None,:])
                    bb=np.zeros((len(es),4));bb[:,i]=1-v;bb[:,j]=v
                    bary.append(bb)
                xyz=np.stack(xyz,axis=1); bary=np.stack(bary,axis=1)
                tri_list=[(0,1,2)] if len(pairs)==3 else [(0,1,2),(0,2,3)]
                dens=np.zeros(len(es))
                proj_dens=np.zeros((len(es),ps.shape[2])) if ps is not None else None
                for ia,ib,ic in tri_list:
                    area=0.5*np.linalg.norm(np.cross(xyz[:,ib]-xyz[:,ia],xyz[:,ic]-xyz[:,ia]),axis=1)
                    term=6*area/gs
                    dens+=term
                    if ps is not None:
                        interp=(bary[:,ia]+bary[:,ib]+bary[:,ic])/3
                        proj_dens+=term[:,None]*np.einsum('ni,nic->nc',interp,ps)
                dos[iw]+=np.sum(dens)
                if pdos is not None: pdos[iw]+=np.sum(proj_dens,axis=0)
                # Exact clipped-volume CDF in barycentric coordinates.
                if len(low)==1:
                    a=low[0]
                    frac=np.prod((w-es[:,a,None])/(es[:,high]-es[:,a,None]),axis=1)
                elif len(low)==3:
                    h=high[0]
                    frac=1-np.prod((es[:,h,None]-w)/(es[:,h,None]-es[:,low]),axis=1)
                else:
                    # Low vertices A,B and high C,D. Three tetrahedra tile
                    # the clipped six-vertex polyhedron without overlap.
                    a,b=low; c,d=high
                    # Section points order: ac,ad,bd,bc
                    A=np.broadcast_to(coords[a],(len(es),3));B=np.broadcast_to(coords[b],(len(es),3))
                    P,Q,R,S=xyz[:,0],xyz[:,1],xyz[:,2],xyz[:,3]
                    def vol(x,y,z,t):
                        return np.abs(np.einsum('ij,ij->i',y-x,np.cross(z-x,t-x)))
                    frac=vol(A,B,P,Q)+vol(B,P,Q,R)+vol(B,P,S,R)
                idos[iw]+=np.sum(np.clip(frac,0,1))
        return dos,pdos,idos

    @staticmethod
    def _sorted_sections(e, p, grid):
        """Evaluate the same three sorted sections without geometric cross products.

        On a linear isoenergy plane, its oriented area vector is parallel to
        grad(E). Thus 6*area/|grad(E)| equals three times a cross-product
        component divided by that gradient component. The expressions below
        cancel those common factors using crossed-edge ratios only. They do
        not divide by equal-energy edges within either side of the section.
        Projection centroids and the three-volume quadrilateral CDF retain
        the original simplex decomposition.
        """
        dos = np.zeros(len(grid))
        idos = np.searchsorted(np.sort(e[:, 3]), grid, side="right").astype(float)
        pdos = np.zeros((len(grid), p.shape[-1])) if p is not None else None
        for iw, omega in enumerate(grid):
            active = (e[:, 0] < omega) & (omega < e[:, 3])
            if not np.any(active):
                continue
            energies = e[active]
            projections = p[active] if p is not None else None
            counts = np.count_nonzero(energies <= omega, axis=1)
            for lower_count in (1, 2, 3):
                select = counts == lower_count
                if not np.any(select):
                    continue
                values = energies[select]
                weights = projections[select] if p is not None else None
                if lower_count == 1:
                    ratios = np.clip(
                        (omega - values[:, [0]]) / (values[:, 1:] - values[:, [0]]),
                        0,
                        1,
                    )
                    density = (
                        3 * ratios[:, 0] * ratios[:, 1] / (values[:, 3] - values[:, 0])
                    )
                    cumulative = np.prod(ratios, axis=1)
                    if weights is not None:
                        bary = np.empty_like(values)
                        bary[:, 1:] = ratios / 3
                        bary[:, 0] = (
                            (1 - ratios[:, 0]) + (1 - ratios[:, 1]) + (1 - ratios[:, 2])
                        ) / 3
                elif lower_count == 3:
                    ratios = np.clip(
                        (omega - values[:, :3]) / (values[:, [3]] - values[:, :3]),
                        0,
                        1,
                    )
                    density = (
                        3
                        * (1 - ratios[:, 1])
                        * (1 - ratios[:, 2])
                        / (values[:, 3] - values[:, 0])
                    )
                    cumulative = 1 - np.prod(
                        (values[:, [3]] - omega) / (values[:, [3]] - values[:, :3]),
                        axis=1,
                    )
                    if weights is not None:
                        bary = np.empty_like(values)
                        bary[:, :3] = (1 - ratios) / 3
                        bary[:, 3] = ratios.sum(axis=1) / 3
                else:
                    # Original section edge order: 02, 03, 13, 12.
                    a, b, c, d = np.clip(
                        (omega - values[:, [0, 0, 1, 1]])
                        / (values[:, [2, 3, 3, 2]] - values[:, [0, 0, 1, 1]]),
                        0,
                        1,
                    ).T
                    first = 3 * b * (1 - c) / (values[:, 2] - values[:, 0])
                    second = 3 * c * (1 - d) / (values[:, 2] - values[:, 0])
                    density = first + second
                    cumulative = a * b + a * c * (1 - b) + c * d * (1 - a)
                    if weights is not None:
                        bary = (
                            np.stack([(1 - a) + (1 - b), 1 - c, a, b + c], axis=1) / 3
                        )
                        other = (
                            np.stack([1 - a, (1 - c) + (1 - d), a + d, c], axis=1) / 3
                        )
                        projected = first[:, None] * np.einsum(
                            "ni,nic->nc", bary, weights
                        )
                        projected += second[:, None] * np.einsum(
                            "ni,nic->nc", other, weights
                        )
                dos[iw] += np.sum(density)
                idos[iw] += np.sum(np.clip(cumulative, 0, 1))
                if weights is not None:
                    if lower_count != 2:
                        projected = density[:, None] * np.einsum(
                            "ni,nic->nc", bary, weights
                        )
                    pdos[iw] += np.sum(projected, axis=0)
        return dos, pdos, idos


def mesh_dos(reciprocal, mesh, periodic, frequencies, grid, method, projections):
    """Integrate on periodic axes with constant extension along open axes."""
    mesh = tuple(mesh)
    if any(n < 2 for n, active in zip(mesh, periodic) if active):
        raise ValueError("Tetrahedra require at least two points per periodic axis")
    shape = tuple(n if active else 2 for n, active in zip(mesh, periodic))
    if not all(periodic):
        if any(n != 1 for n, active in zip(mesh, periodic) if not active):
            raise ValueError("Each open axis requires exactly one mesh point")
        # For a tilted vacuum vector, use the intrinsic periodic metric
        # when selecting the diagonal. Open reciprocal rows span the normal
        # space of the periodic direct lattice.
        reciprocal = np.array(reciprocal, dtype=float, copy=True)
        active = np.asarray(periodic, dtype=bool)
        normals, _ = np.linalg.qr(reciprocal[~active].T)
        reciprocal[active] -= (reciprocal[active] @ normals) @ normals.T
        reciprocal[~active] = normals.T
        indices = np.arange(len(frequencies)).reshape(mesh)
        indices = np.broadcast_to(indices, shape).ravel()
        frequencies = frequencies[indices]
        projections = projections[indices]
    topology = TetrahedronTopology(reciprocal, shape)
    return ProductionBlochlEngine(topology).integrate_bins(
        frequencies, grid, method, projections
    )


def run_clean_verification() -> None:
    """Self-contained simple-cubic one-band LTM benchmark and PDF plot."""
    recip = 2*np.pi*np.eye(3); mesh=(16,16,16)
    frac=np.stack(np.meshgrid(*[np.arange(n)/n for n in mesh],indexing='ij'),axis=-1).reshape(-1,3)
    k=frac@recip
    energy=-2*(np.cos(k[:,0])+np.cos(k[:,1])+np.cos(k[:,2]))
    x=np.linspace(-6.5,6.5,601)
    integrator=ProductionBlochlEngine(TetrahedronTopology(recip,mesh))
    t0=time.perf_counter()
    dos,_,idos=integrator.integrate(energy.reshape(-1,1),x,method='ltm')
    area=np.trapz(dos,x)
    print(f'LTM benchmark: area={area:.7f}, IDOS={idos[-1]:.7f}, time={time.perf_counter()-t0:.2f}s')
    fig,ax=plt.subplots()
    ax.plot(x,dos,label='Exact linear tetrahedron')
    ax.set(xlabel='Energy',ylabel='DOS',title='Simple-cubic tight-binding DOS')
    ax.legend();fig.tight_layout();fig.savefig('tetrahedron_verification.pdf');plt.close(fig)


if __name__ == '__main__':
    run_clean_verification()
