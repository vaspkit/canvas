r"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.crystor.result
Author: CANVAS Core Development Team

Theoretical Foundations & Crystallographic Diagnostics:
========================================================
Encapsulates and visualizes structural prediction results produced by CrystorEngine.
1. 80-Column Standard Telemetry Report:
   Generates publication-quality ASCII summary reports aligned to an exact
   80-column terminal budget, displaying energy/enthalpy, hit frequencies,
   point/space/layer/rod groups, and morphological metrics.
2. Multi-Dimensional Geometric Analysis:
   - 0D: Computes real-space Radius of Gyration ($R_g$ in Angstroms):
         R_g = \sqrt{\frac{1}{N} \sum_{i=1}^{N} \|\mathbf{r}_i - \mathbf{r}_{\text{cm}}\|^2}
   - 2D: Computes in-plane Projected Basal Area per Atom ($\mathrm{\AA^2/atom}$):
         A_{\text{at}} = \frac{\|(\mathbf{a} \times \mathbf{b})_z\|}{N}
   - 1D & 3D: Computes Unit Cell Volume per Atom ($\mathrm{\AA^3/atom}$):
         V_{\text{at}} = \frac{|\det(\mathbf{L})|}{N}
3. Artifact Serialization:
   Exports VASP POSCAR files, ExtXYZ continuous trajectories, and summary text files.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np

from canvas.core.structure import Structure


def _safe_cartesian_coords(struct: Structure) -> np.ndarray:
    """Safely resolves Cartesian coordinates from Structure instance."""
    coords = getattr(struct, "cartesian_coords", getattr(struct, "cart_coords", None))
    if coords is None:
        return np.asarray(struct.frac_coords, dtype=np.float64) @ np.asarray(struct.lattice, dtype=np.float64)
    return np.asarray(coords, dtype=np.float64)


class CrystorResult:
    """
    Data container and exporter for Crystal Structure Prediction (AIRSS) polymorphs.
    """

    def __init__(
        self,
        structures: List[Structure],
        dimension: str = "3D",
        target_count: int = 10,
        elapsed_time: float = 0.0,
        statistics: Optional[Dict[str, Any]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.structures = structures
        self.dimension = dimension.upper()
        self.target_count = target_count
        self.elapsed_time = elapsed_time
        self.statistics = statistics or {}
        self.metadata = metadata or {}

    @property
    def num_generated(self) -> int:
        """Returns the total number of unique polymorphs identified."""
        return len(self.structures)

    @staticmethod
    def _compute_geometric_metric(struct: Structure, dimension: str) -> Tuple[str, float]:
        """
        Computes the primary dimensional morphology metric for a candidate structure.

        Returns:
            Tuple[str, float]: (Column Header Label, Quantitative Value)
        """
        dim = dimension.upper()
        num_atoms = max(1, struct.num_atoms)

        if dim == "0D":
            coords = _safe_cartesian_coords(struct)
            centroid = np.mean(coords, axis=0)
            rg = float(np.sqrt(np.mean(np.sum((coords - centroid) ** 2, axis=-1))))
            return "Rg (A)", rg

        if dim == "2D":
            lat = struct.lattice
            axes = np.flatnonzero(struct.pbc)
            area_total = float(np.linalg.norm(np.cross(lat[axes[0]],lat[axes[1]])))
            return "Area(A^2/at)", area_total / num_atoms

        if dim == "1D":
            axis = np.flatnonzero(struct.pbc)[0]
            return "L(A/at)", float(np.linalg.norm(struct.lattice[axis])) / num_atoms
        vol_total = float(struct.volume)
        return "Vol(A^3/at)", vol_total / num_atoms

    def summary(self) -> str:
        """Render the ranking independently of file publication."""
        w = 80
        sep_double = "=" * w
        sep_single = "-" * w

        raw_count = self.statistics.get("raw_generated", self.num_generated)
        total_attempts = self.statistics.get("total_generation_attempts", raw_count)
        quenched = self.statistics.get("quenched", False)
        target_p = float(self.statistics.get("target_pressure", 0.0))
        relax_axes_str = self.statistics.get("relax_axes", "xyz")

        metric_name = "Enthalpy(eV/at)" if target_p != 0.0 else "Energy (eV/at)"
        diff_metric_name = "dH (meV)" if target_p != 0.0 else "dE (meV)"

        z_pool = self.metadata.get("allowable_z_pool", [1])
        z_str = ", ".join(map(str, z_pool))

        dim_tag = self.dimension.upper()
        if dim_tag == "2D":
            dim_desc = "2D (Periodic Monolayer / Slab)"
            sym_hdr = "Layer Group "
            cell_relax_desc = f"In-Plane Variable-Cell (relax_axes='{relax_axes_str}')"
        elif dim_tag == "0D":
            dim_desc = "0D (Isolated Molecular Cluster)"
            sym_hdr = "Point Group "
            cell_relax_desc = "Fixed-Box / Positions Only (relax_cell=False)"
        elif dim_tag == "1D":
            dim_desc = "1D (Periodic Nanowire / Rod)"
            sym_hdr = "Rod Group   "
            cell_relax_desc = f"Axial Variable-Cell (relax_axes='{relax_axes_str}')"
        else:
            dim_desc = "3D (Periodic Bulk)"
            sym_hdr = "Space Group "
            cell_relax_desc = f"Full Variable-Cell (relax_axes='{relax_axes_str}')"

        geo_hdr, _ = self._compute_geometric_metric(
            self.structures[0] if self.structures else Structure(np.eye(3), np.zeros((1, 3)), ["H"]),
            self.dimension,
        )

        unresolved = self.statistics.get("unresolved_mapping_pairs", ())
        candidate_label = "Provisional Candidates" if unresolved else "Unique Candidates"
        lines = [
            sep_double,
            f"{'CRYSTAL STRUCTURE PREDICTION (AIRSS) REPORT':^{w}}",
            sep_double,
            f"  Target Formula       : {self.metadata.get('target_formula', 'N/A')}",
            f"  Lattice Dimension    : {dim_desc}",
            f"  Cell Relaxation Mode : {cell_relax_desc}",
            f"  Multiplicity Pool (Z): [{z_str}]",
            f"  Target Pressure      : {target_p:.2f} GPa",
            f"  Evaluated Trials     : {raw_count} structures (from {total_attempts} attempts)",
            f"  {candidate_label:<20}: {self.num_generated} structures retained",
            f"  Failed Quenches      : {self.statistics.get('failed',0)} (excluded)",
            f"  PES Quenching Status : {'ENABLED (Converged Candidates Only)' if quenched else 'GEOMETRIC SEARCH ONLY'}",
            f"  Total Wall-Clock Time: {self.elapsed_time:.2f} s",
            sep_single,
            # Exact 80-char budget: 6 + 3 + 14 + 3 + 8 + 3 + 4 + 3 + 6 + 3 + 12 + 3 + 12 = 80
            f"  {'Rank':<4} | {metric_name:<14} | {diff_metric_name:<8} | {'Hits':<4} | {'Nat(Z)':<6} | {sym_hdr:<12} | {geo_hdr:<12}",
            sep_single,
        ]

        if "feasible_group_pairs" in self.statistics:
            diagnostics = [
                f"  Compatible Group/Z  : {self.statistics['feasible_group_pairs']}",
                f"  Incompatible Group/Z: {self.statistics['incompatible_group_pairs']}",
                f"  Geometry Match Calls: {self.statistics['geometry_match_calls']}",
                f"  Deduplication Time  : {self.statistics['deduplication_seconds']:.3f} s",
            ]
            for name, count in sorted(self.statistics["generation_rejections"].items()):
                diagnostics.append(f"  {name.replace('_', ' ').capitalize()}: {count}")
            if "group_sampling" in self.statistics:
                diagnostics.extend([
                    f"  Group Sampling      : {self.statistics['group_sampling']}",
                    f"  Quench Workers      : {self.statistics['quench_workers']}",
                ])
            if "termination_reason" in self.statistics:
                diagnostics.extend([
                    f"  Random Seed         : {self.metadata.get('random_seed', 'N/A')}",
                    f"  Search Strategy     : {self.metadata.get('search_strategy', 'airss')}",
                    f"  Potential           : {self.metadata.get('potential') or 'N/A'}",
                    f"  Model               : {self.metadata.get('model_path') or 'N/A'}",
                    f"  Model Head          : {self.metadata.get('model_head') or 'N/A'}",
                    f"  Termination         : {self.statistics['termination_reason']}",
                    f"  Before Output Limit : {self.statistics['unique_before_output_limit'] if not unresolved else 'unresolved'}",
                    f"  Duplicates Removed  : {self.statistics['duplicates_removed']}",
                ])
            if unresolved:
                log_file = self.statistics.get("trial_log_file", "trial log")
                diagnostics.append(
                    f"  Unresolved Pairs    : {len(unresolved)} (see {log_file})"
                )
            if self.statistics.get("candidate_audit_file"):
                diagnostics.append(
                    f"  Review Flags        : {self.statistics['flagged_candidates']} candidates "
                    "(see candidate audit)"
                )
            lines[-3:-3] = diagnostics

        for idx, struct in enumerate(self.structures, start=1):
            info = getattr(struct, "info", {})
            rank = info.get("csp_rank", idx)
            metric_val = (
                info.get("enthalpy_per_atom")
                if target_p != 0.0
                else info.get("energy_per_atom", info.get("enthalpy_per_atom"))
            )
            rel_val = info.get("relative_energy_mev", 0.0)
            hits = info.get("hit_count", 1)
            z_val = info.get("formula_units", 1)
            nat_str = f"{struct.num_atoms}({z_val})"

            raw_sym = str(info.get("space_group", "Unknown")).strip()
            sym_str = raw_sym[:12]

            _, geo_val = self._compute_geometric_metric(struct, self.dimension)
            geo_val_str = f"{geo_val:<12.2f}"

            val_str = f"{metric_val:<14.5f}" if metric_val is not None else f"{'N/A':<14}"
            rel_str = f"{rel_val:<8.2f}" if rel_val is not None else f"{'N/A':<8}"

            row_str = (
                f"  #{rank:<3d} | {val_str} | {rel_str} | {hits:<4d} | "
                f"{nat_str:<6} | {sym_str:<12} | {geo_val_str}"
            )
            lines.append(row_str)

        if not quenched:
            lines.append("Geometry-only IDs are not thermodynamic ranks; energy is unavailable.")
        if dim_tag != '3D':
            lines.append("Low-dimensional PBC is preserved in ExtXYZ; POSCAR requires explicit boundary settings.")
            lines.append("Low-dimensional group labels denote initial symmetry; relaxed groups are not certified.")
        lines.append(sep_double)
        return "\n".join(lines) + "\n"

    def save_summary_txt(self, filename: Union[str, Path]) -> Path:
        """
        Generates and formats an ASCII thermodynamic and crystallographic report
        strictly aligned to an exact 80-column terminal budget.
        """
        out_path = Path(filename).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)


        out_path.write_text(self.summary(), encoding="utf-8")

        sys.stdout.write(f">>> [CrystorResult] Standard 80-column report saved to: '{out_path}'\n")
        sys.stdout.flush()
        return out_path

    def save_poscars(self, output_dir: Union[str, Path], prefix: str = "csp") -> List[Path]:
        """
        Exports all unique ranked polymorph structures to VASP POSCAR files.
        """
        target_dir = Path(output_dir).resolve()
        target_dir.mkdir(parents=True, exist_ok=True)
        saved_paths = []

        for idx, struct in enumerate(self.structures, start=1):
            fpath = target_dir / f"{prefix}_rank_{idx:02d}.vasp"
            exported = struct.copy()
            if not all(struct.pbc):
                exported.comment += ' | Crystor PBC='+','.join('T' if flag else 'F' for flag in struct.pbc)
            exported.to_file(fpath,fmt="poscar")
            saved_paths.append(fpath)

        return saved_paths

    def save_extxyz(self, filepath: Union[str, Path]) -> Path:
        """
        Serializes all unique ranked polymorphs into a single concatenated ExtXYZ file.
        """
        out_path = Path(filepath).resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)

        with open(out_path, "w", encoding="utf-8") as f:
            for idx, struct in enumerate(self.structures, start=1):
                lat_flat = " ".join(f"{val:.8f}" for val in struct.lattice.flatten())
                info = getattr(struct, "info", {})
                e = info.get("energy")
                epa = info.get("energy_per_atom")
                sym = info.get("space_group", "Unknown")
                cart_coords = _safe_cartesian_coords(struct)

                header = (
                    f'Lattice="{lat_flat}" Properties=species:S:1:pos:R:3 '
                    f'rank={idx} space_group="{sym}" '
                    f'pbc="{" ".join("T" if flag else "F" for flag in struct.pbc)}"'
                )
                for key in ('energy','energy_per_atom','enthalpy','enthalpy_per_atom'):
                    value = info.get(key)
                    if value is not None and np.isfinite(value):
                        header += f' {key}={float(value):.10g}'
                header += f' crystor_status="{info.get("crystor_status","unknown")}"'
                if self.statistics.get("unresolved_mapping_pairs"):
                    header += ' deduplication="provisional"'
                if info.get("trial_id") is not None:
                    header += " trial_id=" + str(int(info["trial_id"]))
                f.write(f"{struct.num_atoms}\n")
                f.write(f"{header}\n")
                for elem, coord in zip(struct.elements, cart_coords):
                    f.write(f"{elem:<3} {coord[0]:15.8f} {coord[1]:15.8f} {coord[2]:15.8f}\n")

        return out_path


__all__ = ["CrystorResult"]
