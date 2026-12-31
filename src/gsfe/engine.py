"""GSFE sampling with checked constraints, provenance, and signed telemetry.

The interface normal must be aligned with a Cartesian axis; in-plane cells may
be oblique. Logs use the first sampled energy, while stored surfaces use the
lowest sampled energy. Neither Fourier interpolation nor a finite search grid
certifies a global ground state. Energies are divided by one slip-plane area;
users must account for multiple interacting fault interfaces in the input cell.
"""

from __future__ import annotations

from copy import copy
from functools import partial
from itertools import tee
from pathlib import Path
import hashlib
import inspect
import json
import re
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize

from canvas.core.execution import ordered_potential_map, property_evaluator
from canvas.core.selector import AtomSelector
from canvas.core.structure import Structure
from canvas.gsfe.layers import LayerAnalyzer
from canvas.gsfe.result import (
    EV_PER_ANG2_TO_MJ_PER_M2,
    GSFEResult,
)
from canvas.gsfe.schema import GSFE_ALIASES, resolve_gsfe_params
from canvas.gsfe.stress import (
    compute_shear_stress_field,
    fft_interpolate_2d,
    spacing_to_grid_size,
)
from canvas.io.plot_runtime import automatic_plot
from canvas.io.checkpoint import resolve_checkpoint_read_path
from canvas.io.checkpoint import (
    atomic_dump_json,
    load_checkpoint,
    sanitize_for_json,
)
from canvas.potentials.base import BasePotential
from canvas.potentials._compat import checkpoint_class, checkpoint_source
from canvas.potentials.capabilities import check_applicability
from canvas.relax.optimizer import StructureOptimizer
from canvas.relax.sampling import sample_resources


def _relax_shift(engine, potential, point):
    """Attach only the process-local model to an independent slip template."""
    engine.potential = potential
    return engine._evaluate_slip_state(*point)


class GSFEngine:
    """Sample constrained energy surfaces and export checked GSFE results."""

    def __init__(
        self,
        struct: Structure,
        potential: BasePotential,
        params: Optional[Dict[str, Any]] = None,
        **kwargs: Any,
    ) -> None:
        """
        Initializes the GSFE engine, resolves layer partitioning, sets up coordinate
        geometries, and calibrates high-symmetry stacking origins.

        Parameters
        ----------
        struct : Structure
            Pristine input crystal or slab structure.
        potential : BasePotential
            Evaluator computing energy, forces, and virial stress.
        params : Optional[Dict[str, Any]], default=None
            Base configuration parameter dictionary.
        **kwargs : Any
            Dynamic overrides for configuration specifications.
        """
        merged_params = (params or {}).copy()
        merged_params.update(kwargs)
        self._auto_plot = automatic_plot(merged_params)
        self._explicit_plot_parameters = {
            GSFE_ALIASES.get(str(key).strip().lower(), str(key).strip().lower())
            for key in merged_params
        } & {'color_map', 'contour_levels'}
        self.params: Dict[str, Any] = resolve_gsfe_params(merged_params)

        self.struct: Structure = Structure.coerce(struct).copy()
        self.potential: BasePotential = potential
        check_applicability(potential, "gsfe")
        self._resources = sample_resources(self.params, potential, "gsfe")

        # 1. Resolve interfacial normal axis and in-plane slip vectors
        raw_norm = str(self.params["normal_axis"]).lower()
        norm_map = {"x": 0, "0": 0, "y": 1, "1": 1, "z": 2, "2": 2}
        self.normal_axis: int = norm_map.get(raw_norm, 2)
        self.slip_axes: Tuple[int, int] = tuple(
            ax for ax in (0, 1, 2) if ax != self.normal_axis
        )  # type: ignore

        ax1, ax2 = self.slip_axes
        self._validate_geometry()
        if self.params["calc_polarization"]:
            if self.struct.pbc[self.normal_axis]:
                raise ValueError("Use lattice_dim=2D with a nonperiodic slip normal")
            if not callable(getattr(potential, "electric_response", None)):
                raise ValueError("calc_polarization requires a field response model")
        cross_prod = np.cross(self.struct.lattice[ax1], self.struct.lattice[ax2])
        self.slip_area: float = float(np.linalg.norm(cross_prod))
        if not np.isfinite(self.slip_area) or self.slip_area <= 0:
            raise ValueError('The slip-plane area must be finite and positive')

        # 2. Kinematic calculation modality & discretization
        raw_path = self.params.get("path_segments")
        self.calc_mode: str = "path" if raw_path is not None else "grid"

        raw_mesh = self.params["grid_mesh"]
        if isinstance(raw_mesh, str):
            raw_mesh = [int(x) for x in raw_mesh.split()]
        self.grid_mesh: Tuple[int, int] = (int(raw_mesh[0]), int(raw_mesh[1]))

        # 3. Interfacial relaxation mode & tolerances
        raw_relax = str(self.params["relax_mode"]).strip().lower()
        if "full" in raw_relax:
            self.relax_mode: str = "full_internal"
        elif "z" in raw_relax or "normal" in raw_relax or "breath" in raw_relax:
            self.relax_mode = "relax_z"
        else:
            self.relax_mode = "rigid"

        self.force_tol: float = float(self.params["force_tol"])
        self.max_iters: int = int(self.params["max_iters"])
        self.calc_corrugation: bool = bool(self.params.get("calc_corrugation", True))

        # 4. Checkpoint & serialization paths (.grd format adopted)
        self.output_prefix: str = str(self.params.get("output_prefix", "CANVAS"))
        self.resume_calc: bool = bool(self.params["resume_calc"])
        self.checkpoint_file: Path = Path(self.params.get("checkpoint_file", "checkpoint.json"))

        self.grd_file: Path = Path(f"{self.output_prefix}_gsfe_grid.grd")
        self.rep_file: Path = Path(
            self.params.get("output_report") or f"{self.output_prefix}_gsfe_report.txt"
        )
        self.pdf_file: Path = Path(
            self.params.get("output_plot") or f"{self.output_prefix}_gsfe.pdf"
        )
        self.traj_file: Path = Path(f"{self.output_prefix}_gsfe_trajectory.xyz")

        # SlidingKit ground-state structure export destination
        default_gs_name = f"{self.output_prefix}_min_stacking.vasp"
        self.ground_state_file: Path = Path(
            self.params.get("ground_state_filename") or default_gs_name
        )

        # 5. Layer analyzer, atom partitioning & AA-stacking calibration
        self.layer_analyzer: LayerAnalyzer = LayerAnalyzer(
            struct=self.struct,
            z_gap_threshold=float(self.params.get("z_gap_threshold", 2.50)),
            normal_axis=self.normal_axis,
        )
        self.mobile_indices, self.fixed_indices = self._resolve_partitioning()
        self.mobile_indices, self.fixed_indices = (
            self.layer_analyzer._checked_partition(
                self.mobile_indices, self.fixed_indices,
            )
        )

        # Apply species-aware registry alignment when the layer motifs match
        if bool(self.params.get("calibrate_aa", True)):
            self.struct, self.aa_offset = self.layer_analyzer.calibrate_aa_alignment(
                self.mobile_indices, self.fixed_indices, self.slip_axes
            )
        else:
            self.aa_offset = (0.0, 0.0)
        self._identity_runtime_baseline = self._digest(self._runtime_identity())
        self._task_identity = self._checkpoint_identity()

    def _validate_geometry(self):
        """Require an axis-aligned normal while allowing oblique in-plane cells."""
        lattice = np.asarray(self.struct.lattice, dtype=float)
        coordinates = np.asarray(self.struct.frac_coords, dtype=float)
        if (lattice.shape != (3, 3) or not np.isfinite(lattice).all()
                or not np.isfinite(coordinates).all() or self.struct.num_atoms < 2
                or np.linalg.cond(lattice) > 1e8):
            raise ValueError('GSFE requires finite coordinates and a nonsingular cell')
        in_plane = list(self.slip_axes)
        scale = max(float(np.linalg.norm(lattice, axis=1).max()), 1.)
        if (np.any(np.abs(lattice[in_plane, self.normal_axis]) > 1e-10 * scale)
                or np.any(np.abs(lattice[self.normal_axis, in_plane])
                          > 1e-10 * scale)):
            raise ValueError('GSFE currently requires the interface normal and '
                             'normal cell vector to align with normal_axis; '
                             'rotate the structure before calculating')
        if not all(self.struct.pbc[axis] for axis in in_plane):
            raise ValueError('Both slip directions must be periodic')

    @staticmethod
    def _digest(value):
        """Hash canonical JSON-compatible metadata and checkpoint contents."""
        def encode(item):
            if isinstance(item, dict):
                return {str(key): encode(val) for key, val in item.items()}
            if isinstance(item, np.ndarray):
                return encode(item.tolist())
            if isinstance(item, (list, tuple)):
                return [encode(val) for val in item]
            if isinstance(item, np.generic):
                return item.item()
            if isinstance(item, Path):
                return str(item.resolve())
            if item is None or isinstance(item, (str, bool, int, float)):
                return item
            raise TypeError(f'Nonserializable checkpoint identity: {type(item)}')
        payload = json.dumps(encode(value), sort_keys=True, allow_nan=False,
                             separators=(',', ':')).encode()
        return hashlib.sha256(payload).hexdigest()

    def _runtime_identity(self):
        """Bind mutable derived controls when they differ from construction."""
        return dict(normal_axis=self.normal_axis, slip_axes=self.slip_axes,
                    calc_mode=self.calc_mode, grid_mesh=self.grid_mesh,
                    relax_mode=self.relax_mode, force_tol=self.force_tol,
                    max_iters=self.max_iters, calc_corrugation=self.calc_corrugation,
                    slip_area=self.slip_area)

    def _checkpoint_identity(self):
        """Bind a cache to geometry, potential contents, constraints, and sampling."""
        potential = self.potential
        descriptor = {
            'class': checkpoint_class(type(potential)),
            'config': getattr(potential, 'config', {}),
        }
        try:
            descriptor['source'] = checkpoint_source(inspect.getsource(type(potential)))
        except (OSError, TypeError):
            descriptor['source'] = type(potential).__qualname__
        identity = getattr(potential, 'checkpoint_identity', None)
        if callable(identity):
            identity = identity()
        if identity is not None:
            descriptor['explicit'] = identity
        opaque = []
        model_path = getattr(potential, 'model_path', None)
        if model_path is not None:
            model_file = Path(model_path).expanduser().resolve()
            checksum = hashlib.sha256()
            with model_file.open('rb') as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                    checksum.update(chunk)
            descriptor['model_file'] = [str(model_file), checksum.hexdigest()]
        else:
            # Include private analytic parameters as well as public ones.
            # Opaque wrappers must provide an explicit external-state identity.
            parameters = {}
            opaque = []
            for key, value in vars(potential).items():
                if key == 'config' or any(word in key.lower() for word in
                                         ('cache', 'calls', 'history', 'last', 'elapsed')):
                    continue
                try:
                    self._digest(value)
                except (TypeError, ValueError):
                    opaque.append(key)
                else:
                    parameters[key] = value
            descriptor['parameters'] = parameters
        self._checkpoint_reusable = (
            model_path is not None or identity is not None or not opaque
        )
        try:
            potential_identity = self._digest(descriptor)
        except (TypeError, ValueError):
            if identity is not None:
                explicit = {key: descriptor[key] for key in
                            ('class', 'source', 'explicit', 'model_file')
                            if key in descriptor}
                potential_identity = self._digest(explicit)
            else:
                self._checkpoint_reusable = False
                potential_identity = self._digest({
                    'class': descriptor['class'], 'source': descriptor['source'],
                    'unverifiable_configuration': True,
                })
        keys = (
            'normal_axis', 'grid_mesh', 'path_segments', 'relax_mode', 'force_tol',
            'max_iters', 'layer_mode', 'slide_layer', 'slide_atoms', 'fixed_atoms',
            'cleave_z', 'z_gap_threshold', 'calibrate_aa', 'select_atoms',
            'select_species', 'select_x_range', 'select_y_range', 'select_z_range',
            'calc_corrugation',
        )
        payload = {
            'version': 'gsfe-verified-v3', 'lattice': self.struct.lattice,
            'positions': self.struct.frac_coords, 'elements': self.struct.elements,
            'pbc': self.struct.pbc, 'selective_mask': self.struct.selective_mask,
            'mobile': self.mobile_indices, 'fixed': self.fixed_indices,
            'parameters': {key: self.params.get(key) for key in keys},
            'potential': potential_identity,
        }
        runtime = self._runtime_identity()
        if self._digest(runtime) != self._identity_runtime_baseline:
            payload['runtime_controls'] = runtime
        return self._digest(payload)

    @staticmethod
    def _validated_evaluation(struct, energy, forces):
        """Reject invalid energies or missing/nonfinite Cartesian forces."""
        energy = float(energy)
        forces = np.asarray(forces, dtype=float)
        if (not np.isfinite(energy) or forces.shape != (struct.num_atoms, 3)
                or not np.isfinite(forces).all()):
            raise ValueError('GSFE requires a finite energy and (N, 3) forces')
        return energy, forces

    def _relax_internal(self, shifted_struct, mask):
        """Minimize internal coordinates at fixed layer in-plane centroids.

        Each independent displacement is paired with the negative displacement
        of a pivot in the same active group. Thus neither layer can slide back
        to another registry while retaining arbitrary allowed internal motions.
        """
        reference = shifted_struct.cartesian_coords.copy()
        free = np.flatnonzero(mask.ravel()).tolist()
        constraints = []
        for group in (self.mobile_indices, self.fixed_indices):
            for axis in self.slip_axes:
                active = group[mask[group, axis]]
                if len(active):
                    pivot = int(active[-1] * 3 + axis)
                    independent = [int(atom * 3 + axis) for atom in active[:-1]]
                    free.remove(pivot)
                    constraints.append((pivot, independent, active, axis))
        free = np.asarray(free, dtype=int)
        slots = {int(index): position for position, index in enumerate(free)}
        latest = {}
        def evaluate(parameters):
            displacement = np.zeros(reference.size)
            displacement[free] = parameters
            for pivot, independent, _, _ in constraints:
                displacement[pivot] = -sum(displacement[index] for index in independent)
            state = shifted_struct.copy()
            state.cartesian_coords = reference + displacement.reshape(reference.shape)
            energy, forces, _ = self.potential.compute(state)
            energy, forces = self._validated_evaluation(state, energy, forces)
            gradient = -forces.ravel()[free].copy()
            for pivot, independent, _, _ in constraints:
                for index in independent:
                    gradient[slots[index]] += forces.ravel()[pivot]
            latest.update(state=state, energy=energy, forces=forces)
            return energy, gradient
        if len(free):
            fit = minimize(
                evaluate, np.zeros(len(free)), jac=True, method='L-BFGS-B',
                options={'maxiter': self.max_iters, 'ftol': 0.,
                         'gtol': self.force_tol * .1, 'maxls': 40},
            )
            evaluate(fit.x)
        else:
            evaluate(np.empty(0))
        projected = np.where(mask, latest['forces'], 0.)
        for _, _, active, axis in constraints:
            projected[active, axis] -= np.mean(projected[active, axis])
        fmax = float(np.max(np.linalg.norm(projected, axis=1)))
        if fmax > self.force_tol:
            raise RuntimeError(f'GSFE internal relaxation did not converge: '
                               f'projected Fmax={fmax:.6g}, tolerance={self.force_tol}')
        return latest['state'], latest['energy'], fmax

    def _resolve_partitioning(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Resolves mobile (sliding) vs. fixed (substrate) atoms using either declarative
        selection, layer gap clustering, or explicit z-cleavage overrides.
        """
        layer_mode = str(self.params.get("layer_mode", "auto"))
        slide_layer = self.params.get("slide_layer", 1)
        slide_atoms = self.params.get("slide_atoms")
        fixed_atoms = self.params.get("fixed_atoms")

        cleave_z = self.params.get('cleave_z')
        if cleave_z is not None:
            coordinates = self.struct.cartesian_coords[:, self.normal_axis]
            return (np.flatnonzero(coordinates >= float(cleave_z)),
                    np.flatnonzero(coordinates < float(cleave_z)))

        mobile, fixed = self.layer_analyzer.resolve_slide_mask(
            layer_mode=layer_mode,
            slide_layer=slide_layer,
            slide_atoms=slide_atoms,
            fixed_atoms=fixed_atoms,
            params=self.params,
        )

        return mobile, fixed

    def _get_inplane_lattice_2d(self) -> np.ndarray:
        """
        Extracts the exact 2x2 in-plane Cartesian lattice sub-matrix along slip_axes.
        """
        ax1, ax2 = self.slip_axes
        lat = self.struct.lattice
        return np.array(
            [
                [lat[ax1, ax1], lat[ax1, ax2]],
                [lat[ax2, ax1], lat[ax2, ax2]],
            ],
            dtype=np.float64,
        )

    def _generate_slip_points(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generates in-plane fractional and exact 2D Cartesian displacement coordinates.
        """
        if self.calc_mode == "grid":
            n1, n2 = self.grid_mesh
            u1_vals = np.linspace(0.0, 1.0, n1, endpoint=False)
            u2_vals = np.linspace(0.0, 1.0, n2, endpoint=False)
            u1_grid, u2_grid = np.meshgrid(u1_vals, u2_vals, indexing="ij")
            frac_pts = np.column_stack([u1_grid.flatten(), u2_grid.flatten()])
        else:
            raw_path = str(self.params['path_segments'])
            parts = raw_path.split('->')
            if len(parts) < 2:
                raise ValueError('path_segments requires start -> end [N]')
            def parse_point(text, first=False):
                match = re.fullmatch(
                    r'\s*([^\s,]+)[\s,]+([^\s\[]+)\s*'
                    r'(?:\[\s*(\d+)\s*\])?\s*', text,
                )
                if match is None or (first and match.group(3) is not None):
                    raise ValueError(f'Invalid slip path node: {text!r}')
                point = np.array([float(match.group(1)), float(match.group(2))])
                count = int(match.group(3)) if match.group(3) else 20
                if not np.isfinite(point).all() or count < 2:
                    raise ValueError('Path nodes must be finite with at least 2 points')
                return point, count
            previous, _ = parse_point(parts[0], first=True)
            segments = []
            for index, text in enumerate(parts[1:]):
                following, count = parse_point(text)
                if np.linalg.norm(following - previous) <= 1e-12:
                    raise ValueError('Consecutive slip path endpoints must differ')
                segment = np.linspace(previous, following, count)
                segments.append(segment if index == 0 else segment[1:])
                previous = following
            frac_pts = np.concatenate(segments)

        # Exact metric transformation into the 2D Cartesian slip plane
        lat2d = self._get_inplane_lattice_2d()
        cart_pts = frac_pts @ lat2d

        return frac_pts, cart_pts

    def _build_relaxation_mask(self, shifted_struct: Structure) -> np.ndarray:
        """
        Constructs the (N_atoms, 3) boolean selective_mask for ionic relaxation,
        honoring declarative AtomSelector constraints (select_atoms, select_species,
        select_x/y/z_range) when provided.
        """
        mask = np.zeros_like(shifted_struct.frac_coords, dtype=bool)
        if self.relax_mode == 'full_internal':
            mask[self.mobile_indices, :] = True
            mask[self.fixed_indices, self.normal_axis] = True
        else:
            mask[self.mobile_indices, self.normal_axis] = True
            mask[self.fixed_indices, self.normal_axis] = True
        if LayerAnalyzer._has_active_selector_params(self.params):
            groups = AtomSelector.resolve_groups(self.struct, self.params)
            selected = np.unique(np.concatenate([group.indices for group in groups]))
            if not len(selected):
                raise ValueError('GSFE relaxation selection is empty')
            selected_mask = np.zeros_like(mask)
            selected_mask[selected, :] = True
            mask &= selected_mask
        # Preserve caller constraints and anchor one substrate normal coordinate.
        mask &= np.asarray(self.struct.selective_mask, dtype=bool)
        normal_positions = self.layer_analyzer._normal_positions(self.struct)
        anchor = self.fixed_indices[np.argmin(normal_positions[self.fixed_indices])]
        mask[anchor, self.normal_axis] = False
        return mask

    def _shifted(self, u1, u2):
        """Shift the mobile layer at fixed fractional in-plane registry."""
        shifted_struct = self.struct.copy()
        ax1, ax2 = self.slip_axes

        shifted_frac = shifted_struct.frac_coords.copy()
        shifted_frac[self.mobile_indices, ax1] += u1
        shifted_frac[self.mobile_indices, ax2] += u2
        shifted_frac[:, list(self.slip_axes)] %= 1.0
        shifted_struct.frac_coords = shifted_frac
        return shifted_struct

    def _sample_shifts(self, points):
        """Keep independent shifts ordered; only the parent owns the surface."""
        if self.relax_mode != "rigid":
            # Serialize geometry and controls once, never the loaded model.
            template = copy(self)
            template.potential = None
            yield from ordered_potential_map(
                self.potential, partial(_relax_shift, template),
                points, self._resources,
            )
            return
        cells, inputs = tee(self._shifted(*point) for point in points)
        with property_evaluator(self.potential, self._resources) as evaluate:
            for row, cell in zip(evaluate(inputs), cells):
                energy, forces = self._validated_evaluation(cell, row[0], row[1])
                yield cell, energy, float(np.max(np.linalg.norm(forces, axis=1)))

    def _evaluate_slip_state(
        self, u1: float, u2: float
    ) -> Tuple[Structure, float, float]:
        """Evaluate a single shift, enforcing the active relaxation mask."""
        shifted_struct = self._shifted(u1, u2)
        if self.relax_mode in ("relax_z", "full_internal"):
            mask = self._build_relaxation_mask(shifted_struct)
            shifted_struct.selective_mask = mask
            if self.relax_mode == 'full_internal':
                return self._relax_internal(shifted_struct, mask)

            step_opt = StructureOptimizer(
                init_struct=shifted_struct,
                potential=self.potential,
                params={
                    "relax_mode": "positions",
                    "force_tol": self.force_tol,
                    "max_iters": self.max_iters,
                    "print_interval": 0,
                    "nprint": 0,
                    "verbose": False,
                    "traj_interval": 0,
                    "output_structure": False,
                },
            )
            opt_struct = step_opt.run()
            if (
                not np.allclose(opt_struct.lattice, shifted_struct.lattice,
                                rtol=0., atol=1e-10)
                or not np.allclose(
                    opt_struct.cartesian_coords[~mask],
                    shifted_struct.cartesian_coords[~mask], rtol=0., atol=1e-9,
                )
            ):
                raise RuntimeError('GSFE relaxation changed fixed coordinates or cell')
            energy, forces, _ = self.potential.compute(opt_struct)

            energy, forces = self._validated_evaluation(opt_struct, energy, forces)
            active_forces = np.where(mask, forces, 0.)
            fmax = float(np.max(np.linalg.norm(active_forces, axis=1)))
            report = getattr(step_opt, 'result', None)
            if report is None or not report.converged or fmax > self.force_tol:
                reason = getattr(report, 'termination_reason', 'missing convergence report')
                raise RuntimeError(f'GSFE relaxation failed at ({u1}, {u2}): '
                                   f'Fmax={fmax:.6g}, tolerance={self.force_tol}; {reason}')
            return opt_struct, energy, fmax

        energy, forces, _ = self.potential.compute(shifted_struct)
        energy, forces = self._validated_evaluation(shifted_struct, energy, forces)
        fmax = float(np.max(np.linalg.norm(forces, axis=1)))
        return shifted_struct, energy, fmax

    def run(self) -> GSFEResult:
        """
        Executes full GSFE mapping with strictly budgeted 80-column console telemetry,
        performs 2D FFT spectral resampling, extracts ground-state structures,
        and generates publication-grade visualizations.
        """
        if self.params["calc_polarization"]:
            from canvas.io.config_paths import check_results

            check_results(
                dict(self.params, task_type="gsfe", auto_plot=self._auto_plot)
            )
        # Owners and evaluators are mutable. Recheck before accepting cache
        # entries, while retaining the original v3 digest for unchanged owners.
        self._task_identity = self._checkpoint_identity()
        w = 80
        sep = "=" * w
        d_sep = "-" * w

        axis_names = ["x", "y", "z"]
        norm_name = axis_names[self.normal_axis].upper()
        slip_names = (
            f'{axis_names[self.slip_axes[0]].upper()}'
            '-'
            f'{axis_names[self.slip_axes[1]].upper()}'
        )

        frac_pts, cart_pts = self._generate_slip_points()
        total_evals = len(frac_pts)

        relax_desc = (
            "Z-Relaxed (Normal Breathing)"
            if self.relax_mode == "relax_z"
            else ("Full Internal DOFs" if self.relax_mode == "full_internal" else "Rigid (Clamped)")
        )

        sys.stdout.write(f"\n{sep}\n")
        sys.stdout.write(
            f"  CANVAS GENERALIZED STACKING FAULT ENERGY (GSFE) ENGINE\n"
            f"  Calculation Modality  : {self.calc_mode.upper()} SCAN\n"
            f"  Slip Interface Plane  : Normal [{norm_name}], In-plane ({slip_names})\n"
            f"  Slip Plane Area       : {self.slip_area:10.4f} Å²\n"
            f"  Interfacial Relaxation: {relax_desc}\n"
            f"  Mobile Slab Partition : {len(self.mobile_indices)} atoms (Substrate: {len(self.fixed_indices)})\n"
            f"  Identified Layers     : {self.layer_analyzer.total_layers}\n"
            f"  AA Tare Calibration   : {'Applied (Offset: ' + f'{self.aa_offset[0]:.3f}, {self.aa_offset[1]:.3f})' if self.layer_analyzer.aa_calibrated else 'Skipped or disabled'}\n"
            f"  Total Sampling States : {total_evals} states\n"
            f"  Checkpoint File       : {self.checkpoint_file.name}\n"
        )
        sys.stdout.write(f"{sep}\n")
        sys.stdout.write(
            ">>> [GSFEngine] Step gamma is relative to the first sampled "
            "state; negative values are allowed.\n"
        )

        # Layout budget: 5 + 3 + 7 + 3 + 7 + 3 + 14 + 3 + 13 + 3 + 7 + 3 + 9 = 80 chars
        sys.stdout.write(
            f"{'Step':^5} | {'u_1':^7} | {'u_2':^7} | "
            f"{'Energy (eV)':^14} | {'gamma (mJ/m²)':^13} | {'dz (Å)':^7} | {'Fmax(e/A)':^9}\n"
        )
        sys.stdout.write(f"{d_sep}\n")
        sys.stdout.flush()

        # ---------------------------------------------------------------------
        # Checkpoint Inspection & Zero-Recomputation State Recovery
        # ---------------------------------------------------------------------
        cached_energies: Dict[int, float] = {}
        cached_dz: Dict[int, float] = {}
        cached_fmax: Dict[int, float] = {}
        cached_frac_coords: Dict[int, List[List[float]]] = {}

        checkpoint_path = (
            resolve_checkpoint_read_path(
                self.checkpoint_file, legacy_names=("CHECKPOINT.json",)
            ) if self.resume_calc else self.checkpoint_file
        )
        if self.resume_calc and checkpoint_path.is_file():
            if not self._checkpoint_reusable:
                raise ValueError('Potential external state cannot be verified; '
                                 'provide JSON-compatible checkpoint_identity '
                                 'metadata or disable resume_calc')
            ckpt = load_checkpoint(checkpoint_path)
            if not ckpt or ckpt.get('task_type') != 'gsfe':
                raise ValueError('Checkpoint is invalid or belongs to another task; '
                                 'disable resume_calc to start a new calculation')
            if ckpt and ckpt.get("task_type") == "gsfe":
                st_state = ckpt.get("engine_state", {})
                saved_total = int(ckpt.get("total_steps", 0))
                if (saved_total != total_evals
                        or st_state.get('task_identity') != self._task_identity):
                    raise ValueError('GSFE checkpoint identity does not match this '
                                     'structure, potential, constraints, or sampling; '
                                     'disable resume_calc to start a new calculation')
                if saved_total == total_evals:
                    cache_fields = ('completed_evaluations', 'completed_dz',
                                    'completed_fmax', 'completed_frac_coords')
                    if st_state.get('cache_digest') != self._digest({
                        key: st_state.get(key, {}) for key in cache_fields
                    }):
                        raise ValueError('GSFE checkpoint cache integrity check failed')
                    raw_cached = st_state.get("completed_evaluations", {})
                    raw_dz = st_state.get("completed_dz", {})
                    raw_fmax = st_state.get("completed_fmax", {})
                    raw_coords = st_state.get("completed_frac_coords", {})

                    cached_energies = {int(k): float(v) for k, v in raw_cached.items()}
                    cached_dz = {int(k): float(v) for k, v in raw_dz.items()}
                    cached_fmax = {int(k): float(v) for k, v in raw_fmax.items()}
                    cached_frac_coords = {int(k): v for k, v in raw_coords.items()}
                    keys = set(cached_energies)
                    if any(set(group) != keys for group in
                           (cached_dz, cached_fmax, cached_frac_coords)):
                        raise ValueError('Incomplete GSFE checkpoint entries')
                    for index in keys:
                        positions = np.asarray(cached_frac_coords[index], float)
                        if (not 0 <= index < total_evals
                                or positions.shape != self.struct.frac_coords.shape
                                or not np.isfinite(positions).all()
                                or not np.isfinite(cached_energies[index])
                                or not np.isfinite(cached_dz[index])
                                or not np.isfinite(cached_fmax[index])
                                or cached_fmax[index] < 0):
                            raise ValueError('Invalid GSFE checkpoint entry')
                        if (self.relax_mode != 'rigid'
                                and cached_fmax[index] > self.force_tol):
                            raise ValueError('Checkpoint contains unconverged states')

                    if len(cached_energies) > 0:
                        sys.stdout.write(
                            f">>> [GSFEngine] Inherited {len(cached_energies)}/{total_evals} "
                            f"states from '{self.checkpoint_file.name}'.\n"
                        )
                        sys.stdout.flush()

        energies_list: List[float] = []
        structures_list: List[Structure] = []
        corrugation_list: List[float] = []
        running_e_ref: Optional[float] = None

        # ---------------------------------------------------------------------
        # Primary In-Plane Exploration Loop
        # ---------------------------------------------------------------------
        samples = self._sample_shifts(
            point for i, point in enumerate(frac_pts) if i not in cached_energies
        )
        for idx, (u1, u2) in enumerate(frac_pts):
            step_num = idx + 1

            if idx in cached_energies:
                e_val = cached_energies[idx]
                energies_list.append(e_val)
                running_e_ref = e_val if running_e_ref is None else min(running_e_ref, e_val)

                rebuilt_st = self.struct.copy()
                rebuilt_st.frac_coords = np.array(
                    cached_frac_coords[idx], dtype=np.float64,
                )

                if self.relax_mode != 'rigid':
                    rebuilt_st.selective_mask = self._build_relaxation_mask(rebuilt_st)

                structures_list.append(rebuilt_st)
                dz_val = cached_dz[idx]
                fmax_val = cached_fmax[idx]
                corrugation_list.append(dz_val)

                # Report signed energies relative to the first sampled state.
                g_mj = (
                    (e_val - energies_list[0]) / self.slip_area
                ) * EV_PER_ANG2_TO_MJ_PER_M2
                fmax_str = f"{fmax_val:9.2e}"

                sys.stdout.write(
                    f"{step_num:5d} | {u1:7.4f} | {u2:7.4f} | "
                    f"{e_val:14.6f} | {g_mj:13.2f} | {dz_val:7.4f} | {fmax_str:^9}\n"
                )
                sys.stdout.flush()
                continue

            rel_struct, e_val, fmax_val = next(samples)
            energies_list.append(e_val)
            structures_list.append(rel_struct)
            running_e_ref = e_val if running_e_ref is None else min(running_e_ref, e_val)

            dz_val = (
                self.layer_analyzer.compute_corrugation(
                    rel_struct, self.mobile_indices, self.fixed_indices
                )
                if self.calc_corrugation
                else 0.0
            )
            corrugation_list.append(dz_val)

            cached_energies[idx] = e_val
            cached_dz[idx] = dz_val
            cached_fmax[idx] = fmax_val
            cached_frac_coords[idx] = rel_struct.frac_coords.tolist()

            # Report signed energies relative to the first sampled state.
            g_mj = (
                (e_val - energies_list[0]) / self.slip_area
            ) * EV_PER_ANG2_TO_MJ_PER_M2
            fmax_str = f"{fmax_val:9.2e}"

            is_all_finished = len(energies_list) == total_evals
            ckpt_payload = {
                "canvas_version": "0.1.0",
                "task_type": "gsfe",
                "status": "completed" if is_all_finished else "running",
                "completed_step": len(energies_list),
                "total_steps": total_evals,
                "structure": sanitize_for_json(self.struct),
                "engine_state": {
                    "e0": float(running_e_ref),
                    'task_identity': self._task_identity,
                    'checkpoint_reusable': self._checkpoint_reusable,
                    'cache_digest': self._digest({
                        'completed_evaluations': cached_energies,
                        'completed_dz': cached_dz,
                        'completed_fmax': cached_fmax,
                        'completed_frac_coords': cached_frac_coords,
                    }),
                    "slip_area": self.slip_area,
                    "normal_axis": self.normal_axis,
                    "slip_axes": list(self.slip_axes),
                    "completed_evaluations": cached_energies,
                    "completed_dz": cached_dz,
                    "completed_fmax": cached_fmax,
                    "completed_frac_coords": cached_frac_coords,
                },
            }
            atomic_dump_json(ckpt_payload, self.checkpoint_file)

            sys.stdout.write(
                f"{step_num:5d} | {u1:7.4f} | {u2:7.4f} | "
                f"{e_val:14.6f} | {g_mj:13.2f} | {dz_val:7.4f} | {fmax_str:^9}\n"
            )
            sys.stdout.flush()

        sys.stdout.write(f"{sep}\n\n")
        sys.stdout.flush()

        # Global ground-state minimum energy across the sampled manifold
        samples.close()
        e0 = float(np.min(energies_list)) if len(energies_list) > 0 else 0.0
        min_idx = int(np.argmin(energies_list)) if len(energies_list) > 0 else 0
        ground_state_st = structures_list[min_idx].copy() if structures_list else None
        ground_state_shift = frac_pts[min_idx].copy() if len(frac_pts) > 0 else np.zeros(2)

        # ---------------------------------------------------------------------
        # SlidingKit 2D FFT Spectral Resampling Engine
        # ---------------------------------------------------------------------
        interp_shape: Optional[Tuple[int, int]] = None
        interp_gamma: Optional[np.ndarray] = None
        interp_gamma_unclipped: Optional[np.ndarray] = None
        interp_frac_pts: Optional[np.ndarray] = None
        interp_cart_pts: Optional[np.ndarray] = None
        interp_dz_arr: Optional[np.ndarray] = None

        lat2d = self._get_inplane_lattice_2d()

        if self.calc_mode == "grid" and bool(self.params.get("fft_interpolate", True)):
            spacing_target = float(self.params.get("interp_spacing", 0.04))
            t_nx, t_ny = spacing_to_grid_size(lat2d, spacing=spacing_target)
            n1, n2 = self.grid_mesh
            t_nx, t_ny = max(t_nx, n1), max(t_ny, n2)
            interp_shape = (t_nx, t_ny)

            n1, n2 = self.grid_mesh
            raw_e_2d = np.array(energies_list, dtype=np.float64).reshape((n1, n2))
            interp_e_2d = fft_interpolate_2d(raw_e_2d, t_nx, t_ny)

            # Preserve unclipped manifold to prevent derivative clipping artifacts
            interp_gamma_unclipped = (
                (interp_e_2d - e0) / self.slip_area
            ) * EV_PER_ANG2_TO_MJ_PER_M2
            interp_gamma = interp_gamma_unclipped.copy()

            # Construct continuous fractional and Cartesian grids
            u1_dense = np.linspace(0.0, 1.0, t_nx, endpoint=False)
            u2_dense = np.linspace(0.0, 1.0, t_ny, endpoint=False)
            u1_grid_d, u2_grid_d = np.meshgrid(u1_dense, u2_dense, indexing="ij")
            interp_frac_pts = np.column_stack([u1_grid_d.flatten(), u2_grid_d.flatten()])
            interp_cart_pts = interp_frac_pts @ lat2d

            if self.calc_corrugation and corrugation_list:
                raw_dz_2d = np.array(corrugation_list, dtype=np.float64).reshape((n1, n2))
                interp_dz_2d = fft_interpolate_2d(raw_dz_2d, t_nx, t_ny)
                interp_dz_arr = interp_dz_2d.flatten()

        # ---------------------------------------------------------------------
        # Non-Orthogonal Restoring Shear Stress Field Evaluation
        # ---------------------------------------------------------------------
        tau_x = None
        tau_y = None
        tau_mag = None
        max_friction = 0.0

        if self.calc_mode == "grid" and bool(self.params.get("calc_shear_stress", True)):
            n1, n2 = self.grid_mesh
            g_surface_unclipped = (
                (np.array(energies_list, dtype=np.float64) - e0) / self.slip_area
            ) * EV_PER_ANG2_TO_MJ_PER_M2
            g_surface_2d = g_surface_unclipped.reshape((n1, n2))

            stress_meth = str(self.params.get("stress_method", "fft_gradient"))
            tau_x, tau_y, tau_mag, max_friction = compute_shear_stress_field(
                gamma_surface=g_surface_2d,
                lattice_2d=lat2d,
                method=stress_meth,
            )

        # ---------------------------------------------------------------------
        # Result Packaging & Deliverable Generation
        # ---------------------------------------------------------------------
        result = GSFEResult(
            calc_mode=self.calc_mode,
            disp_fractional=frac_pts,
            disp_cartesian=cart_pts,
            energies=np.array(energies_list, dtype=np.float64),
            e0=e0,
            slip_area=self.slip_area,
            normal_axis=self.normal_axis,
            slip_axes=self.slip_axes,
            mobile_indices=self.mobile_indices,
            fixed_indices=self.fixed_indices,
            relax_mode=self.relax_mode,
            grid_shape=self.grid_mesh if self.calc_mode == "grid" else None,
            structures=structures_list,
            corrugation_dz=np.array(corrugation_list, dtype=np.float64) if self.calc_corrugation else None,
            shear_stress_x=tau_x,
            shear_stress_y=tau_y,
            shear_stress_mag=tau_mag,
            max_static_friction=max_friction,
            # SlidingKit FFT spectral extensions
            interp_grid_shape=interp_shape,
            interp_disp_fractional=interp_frac_pts,
            interp_disp_cartesian=interp_cart_pts,
            interp_gamma=interp_gamma,
            interp_gamma_unclipped=interp_gamma_unclipped,
            interp_corrugation_dz=interp_dz_arr,
            ground_state_structure=ground_state_st,
            ground_state_shift=ground_state_shift,
            ground_state_energy=e0,
            min_stacking_label=(
                'Shift_'
                f'{ground_state_shift[0]:.4f}'
                '_'
                f'{ground_state_shift[1]:.4f}'
            ),
        )

        # Automated standard serialization (.grd format, report, trajectory)
        if self.params["calc_polarization"]:
            path = f"{self.output_prefix}_gsfe_polarization.json"
            result.sample_polarization(self.potential, path)
            print(f">>> [GSFEngine] Sheet polarization (pC/m) saved to {path}")
        result.save_data(str(self.grd_file))
        result.save_report(str(self.rep_file))
        result.save_trajectory_xyz(str(self.traj_file))

        # Export relaxed ground state structure POSCAR if requested
        if bool(self.params.get("export_ground_state", True)):
            result.save_ground_state_poscar(filename=str(self.ground_state_file))

        if self._auto_plot:
            # Publication plotting conforming to SlidingKit styles (tile, color_map, contours)
            tile_cfg = self.params.get("plot_tile", [2, 2])
            if isinstance(tile_cfg, (list, tuple)) and len(tile_cfg) >= 2:
                tile_tuple = (int(tile_cfg[0]), int(tile_cfg[1]))
            else:
                tile_tuple = (2, 2)

            # Schema defaults must not become explicit overrides of project plot settings.
            plot_overrides = self._plot_overrides()
            result.plot(
                filename=str(self.pdf_file),
                tile=tile_tuple,
                show_contours=bool(self.params.get("show_contour", True)),
                **plot_overrides,
            )

        sys.stdout.write(
            f"[+] GSFE analysis completed successfully.\n"
            f"  * Grid Data Package : {self.grd_file}\n"
            f"  * Trajectory Stream : {self.traj_file}\n"
            f"  * Diagnostic Report : {self.rep_file}\n"
            f"  * Ground-State POSCAR: {self.ground_state_file}\n"
            f"  * Publication Plot  : {self.pdf_file if self._auto_plot else 'disabled'}\n"
            f"  * Checkpoint File   : {self.checkpoint_file.name} (Status: COMPLETED)\n\n"
        )
        sys.stdout.flush()
        return result

    def _plot_overrides(self) -> Dict[str, Any]:
        """Forward only plotting settings explicitly present in task input."""
        arguments = {}
        if 'color_map' in self._explicit_plot_parameters:
            arguments['color_map'] = str(self.params['color_map'])
        if 'contour_levels' in self._explicit_plot_parameters:
            arguments['num_contourf_levels'] = int(self.params['contour_levels'])
        return arguments


__all__ = ["GSFEngine"]
