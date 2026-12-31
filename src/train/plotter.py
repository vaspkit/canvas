"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.train.plotter
Author: CANVAS Core Development Team

File Capabilities & Architecture Overview:
==========================================
Decoupled visualization engine for training dynamics and physical accuracy benchmarks.
Strictly specifies matplotlib.use("Agg") before importing pyplot to prevent
runtime GUI/display crashes on headless high-performance computing (HPC) nodes.

Visualization Mechanics & Parity Decompositions:
1. Convergence History (Loss Trajectory):
   Log-scaled dual-axis trajectory rendering of weighted training and validation
   loss curves, automatically annotating the early-stopping optimum epoch.
2. Specific Energy Parity:
   Normalized per-atom potential energy parity (eV/atom) with meV/atom statistical
   annotations (MAE, RMSE, R^2).
3. Flattened Cartesian Force Component Parity:
   Vector forces are flattened into their constituent orthogonal Cartesian
   projections (Fx, Fy, Fz in eV/Angstrom). High-density scatter clouds are
   rasterized with tuned alpha transparency to visualize distribution density.
4. Voigt Cauchy Stress Decomposition Parity:
   Decomposes macroscopic Cauchy stress tensors (in GPa) into normal diagonal
   components (sigma_xx, sigma_yy, sigma_zz) and off-diagonal shear components
   (sigma_yz, sigma_xz, sigma_xy), rendered with distinct marker palettes.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any, Dict, Optional, Tuple, Union
import numpy as np

# Force headless rendering backend prior to importing pyplot
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from canvas.io.plot_export import property_axes
from canvas.io.plot_runtime import (
    configured_plot,
    save_plot,
)

from canvas.train.result import TrainResult


# =============================================================================
# Mathematical Metric Utilities
# =============================================================================

def _compute_metrics(ref: np.ndarray, pred: np.ndarray) -> Tuple[float, float, float]:
    """
    Computes Mean Absolute Error (MAE), Root-Mean-Square Error (RMSE),
    and the Coefficient of Determination (R^2).

    Parameters
    ----------
    ref : np.ndarray
        Ground-truth reference array.
    pred : np.ndarray
        Model predicted array.

    Returns
    -------
    Tuple[float, float, float]
        (MAE, RMSE, R^2)
    """
    if len(ref) == 0 or len(pred) == 0:
        return float("nan"), float("nan"), float("nan")

    diff = pred - ref
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff ** 2)))

    ss_res = float(np.sum(diff ** 2))
    ss_tot = float(np.sum((ref - np.mean(ref)) ** 2))
    # R^2 is invariant under a common unit scale. A fixed variance threshold
    # breaks that invariance; zero reference variance leaves R^2 undefined.
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0.0 else float("nan")

    return mae, rmse, r2


# =============================================================================
# Standalone Individual Plotting Routines
# =============================================================================

@configured_plot
def plot_train_loss(result: TrainResult, filename: Union[str, Path]) -> None:
    """
    Renders the training and validation loss convergence curves on a logarithmic scale.

    Parameters
    ----------
    result : TrainResult
        Populated immutable training results container.
    filename : Union[str, Path]
        Output destination for the rendered publication-grade figure (.pdf).
    """
    out_path = Path(filename).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    epochs = result.epochs
    train_loss = result.train_loss
    valid_loss = result.valid_loss

    if len(epochs) == 0:
        return

    fig, ax = plt.subplots(figsize=(7.0, 5.0), dpi=300)

    ax.plot(epochs, train_loss, label="Training Loss", color="#1f77b4", lw=2.0)
    ax.plot(epochs, valid_loss, label="Validation Loss", color="#d62728", lw=2.0, linestyle="--")

    # Mark best checkpoint epoch based on minimum validation loss
    if len(valid_loss) > 0:
        best_idx = int(np.argmin(valid_loss))
        best_epoch = int(epochs[best_idx])
        ax.axvline(best_epoch, color="#2ca02c", linestyle=":", lw=1.5, label=f"Best Epoch ({best_epoch})")

    ax.set_yscale("log")
    ax.set_xlabel("Optimization Epoch", fontsize=12, fontweight="bold")
    ax.set_ylabel("Total Weighted Loss (Log Scale)", fontsize=12, fontweight="bold")
    ax.set_title(
        f"CANVAS ML Potential Convergence: {'Fine-Tuning' if result.is_finetune else 'Training'}",
        fontsize=13,
        fontweight="bold",
        pad=12,
    )

    ax.grid(True, which="both", ls=":", alpha=0.6)
    ax.legend(frameon=True, facecolor="white", framealpha=0.9, fontsize=11)

    out_path = save_plot(fig, out_path, format="pdf", dpi=300)
    plt.close(fig)

    for key, label in (
        ("energy_meV_atom", "Energy RMSE (meV/atom)"),
        ("force_eV_A", "Force RMSE (eV/Å)"),
        ("stress_GPa", "Stress RMSE (GPa)"),
        ("e0", f"Clamped piezoelectric RMSE ({result.metadata.get('e0_unit')})"),
        ("trend", f"Piezo slope RMSE per unit strain ({result.metadata.get('e0_unit')})"),
        ("replay", "Replay force RMSE (eV/Å)"),
        ("born", "Born effective charge RMSE (e)"),
        ("dielectric", "Electronic relative permittivity RMSE"),
    ):
        curves = result.loss_components
        if "train_" + key not in curves:
            continue
        fig, ax = plt.subplots(figsize=(7.0, 5.0), dpi=300)
        for part, style, color in (
            ("train", "-", "#1f77b4"), ("valid", "--", "#d62728")
        ):
            ax.plot(epochs, curves[part + "_" + key], style, color=color,
                    marker="o" if len(epochs)==1 else None, label=part.title())
        ax.set_xlabel("Generation" if result.metadata.get("optimizer") == "snes"
                      else "Epoch")
        ax.set_ylabel(label)
        ax.legend()
        ax.grid(True, ls=":", alpha=0.6)
        target = Path(filename)
        stem = target.stem.removesuffix("_loss")
        target = target.with_name(f"{stem}_{key.split('_')[0]}_rmse.pdf")
        save_plot(fig, target, format="pdf", dpi=300)
        plt.close(fig)

    sys.stdout.write(f">>> [TrainPlotter] Loss convergence plot saved to: '{out_path}'\n")
    sys.stdout.flush()


@configured_plot
def plot_train_parity(result: TrainResult, filename: Union[str, Path]) -> None:
    """
    Renders multi-panel parity scatter plots comparing reference DFT labels against
    neural network predictions with explicit component-level breakdown.

    Parameters
    ----------
    result : TrainResult
        Populated immutable training results container.
    filename : Union[str, Path]
        Output destination for the rendered figure (.pdf).
    """
    out_path = Path(filename).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    p_data = result.parity_data
    has_e = "energy_ref" in p_data and "energy_pred" in p_data
    has_f = "force_ref" in p_data and "force_pred" in p_data
    has_s = "stress_ref" in p_data and "stress_pred" in p_data

    panels = sum([has_e, has_f, has_s])
    if panels == 0:
        return

    fig, axes = plt.subplots(1, panels, figsize=(5.5 * panels, 5.0), dpi=300)
    if panels == 1:
        axes = [axes]

    for name, axis in zip(
        [name for name, present in (
            ('energy_parity', has_e), ('force_parity', has_f),
            ('stress_parity', has_s)
        ) if present], axes
    ):
        property_axes(name, axis)
    cur_ax = 0

    # -------------------------------------------------------------------------
    # Panel 1: Per-Atom Energy Parity (eV/atom)
    # -------------------------------------------------------------------------
    if has_e:
        ax = axes[cur_ax]
        property_axes('energy_parity', ax)
        e_ref = p_data["energy_ref"]
        e_pred = p_data["energy_pred"]
        mae_mev, rmse_mev, r2 = _compute_metrics(e_ref * 1000.0, e_pred * 1000.0)

        _draw_parity_scatter(
            ax=ax,
            ref=e_ref,
            pred=e_pred,
            title="Energy Parity",
            unit="eV/atom",
            color="#2ca02c",
            alpha=0.6,
            point_size=20,
        )
        _annotate_metrics(ax, f"MAE : {mae_mev:.2f} meV/atom\nRMSE: {rmse_mev:.2f} meV/atom\nR²  : {r2:.4f}")
        cur_ax += 1

    # -------------------------------------------------------------------------
    # Panel 2: Cartesian Force Components Parity (Flattened Fx, Fy, Fz)
    # -------------------------------------------------------------------------
    if has_f:
        ax = axes[cur_ax]
        property_axes('force_parity', ax)
        f_ref = p_data["force_ref"].flatten()
        f_pred = p_data["force_pred"].flatten()
        mae_mev, rmse_mev, r2 = _compute_metrics(f_ref * 1000.0, f_pred * 1000.0)

        _draw_parity_scatter(
            ax=ax,
            ref=f_ref,
            pred=f_pred,
            title="Force Components Parity",
            unit="eV/Å",
            color="#1f77b4",
            alpha=0.25,
            point_size=6,
            max_points=10000,
        )
        _annotate_metrics(ax, f"MAE : {mae_mev:.2f} meV/Å\nRMSE: {rmse_mev:.2f} meV/Å\nR²  : {r2:.4f}")
        cur_ax += 1

    # -------------------------------------------------------------------------
    # Panel 3: Voigt Stress Decomposition Parity (Normal vs. Shear in GPa)
    # -------------------------------------------------------------------------
    if has_s:
        ax = axes[cur_ax]
        ref_s_mat = p_data["stress_ref"]
        pred_s_mat = p_data["stress_pred"]

        s_ref_normal, s_pred_normal, s_ref_shear, s_pred_shear = _extract_voigt_stress_components(
            ref_s_mat, pred_s_mat
        )

        all_ref = np.concatenate([s_ref_normal, s_ref_shear])
        all_pred = np.concatenate([s_pred_normal, s_pred_shear])
        mae_gpa, rmse_gpa, r2 = _compute_metrics(all_ref, all_pred)

        _draw_stress_parity_scatter(
            ax=ax,
            ref_norm=s_ref_normal,
            pred_norm=s_pred_normal,
            ref_shear=s_ref_shear,
            pred_shear=s_pred_shear,
        )
        _annotate_metrics(ax, f"MAE : {mae_gpa:.3f} GPa\nRMSE: {rmse_gpa:.3f} GPa\nR²  : {r2:.4f}")
        cur_ax += 1

    out_path = save_plot(fig, out_path, format="pdf", dpi=300)
    plt.close(fig)

    sys.stdout.write(f">>> [TrainPlotter] Parity benchmark plot saved to: '{out_path}'\n")
    sys.stdout.flush()


# =============================================================================
# Unified 2x2 Master Diagnostic Canvas (Publication-Grade All-in-One)
# =============================================================================

@configured_plot
def plot_train_diagnostics(result: TrainResult, filename: Union[str, Path]) -> None:
    """
    Renders an integrated 2x2 comprehensive publication-ready diagnostic sheet.

    Subplots Layout:
        (a) Training & Validation Loss convergence curves.
        (b) Per-atom specific energy parity.
        (c) Flattened Cartesian force component parity.
        (d) Cauchy virial stress parity (partitioning normal vs shear components).

    Parameters
    ----------
    result : TrainResult
        Populated immutable training results container.
    filename : Union[str, Path]
        Output path for the combined vector report (.pdf).
    """
    out_path = Path(filename).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axs = plt.subplots(2, 2, figsize=(11.0, 10.0), dpi=300)
    plt.subplots_adjust(wspace=0.25, hspace=0.25)
    for name, axis in zip(
        ('loss', 'energy_parity', 'force_parity', 'stress_parity'), axs.flat
    ):
        property_axes(name, axis)

    p_data = result.parity_data

    # (a) Convergence Trajectory
    ax_loss = axs[0, 0]
    epochs = result.epochs
    if len(epochs) > 0:
        ax_loss.plot(epochs, result.train_loss, label="Train Loss", color="#1f77b4", lw=1.8)
        ax_loss.plot(epochs, result.valid_loss, label="Valid Loss", color="#d62728", lw=1.8, ls="--")
        if len(result.valid_loss) > 0:
            best_idx = int(np.argmin(result.valid_loss))
            ax_loss.axvline(epochs[best_idx], color="#2ca02c", ls=":", lw=1.5, label=f"Best Ep ({epochs[best_idx]})")
        ax_loss.set_yscale("log")
        ax_loss.set_xlabel("Optimization Epoch", fontsize=10, fontweight="bold")
        ax_loss.set_ylabel("Weighted Loss (Log Scale)", fontsize=10, fontweight="bold")
        ax_loss.set_title("(a) Convergence History", fontsize=11, fontweight="bold", loc="left")
        ax_loss.legend(frameon=True, framealpha=0.9, loc="upper right")
        ax_loss.grid(True, which="both", ls=":", alpha=0.5)

    # (b) Energy Parity
    ax_e = axs[0, 1]
    if "energy_ref" in p_data and "energy_pred" in p_data:
        e_ref, e_pred = p_data["energy_ref"], p_data["energy_pred"]
        mae, rmse, r2 = _compute_metrics(e_ref * 1000.0, e_pred * 1000.0)
        _draw_parity_scatter(ax_e, e_ref, e_pred, "(b) Energy Parity", "eV/atom", "#2ca02c", 0.6, 18)
        _annotate_metrics(ax_e, f"MAE : {mae:.2f} meV/atom\nRMSE: {rmse:.2f} meV/atom\nR²  : {r2:.4f}")
    else:
        ax_e.text(0.5, 0.5, "No Energy Data", ha="center", va="center")

    # (c) Force Component Parity
    ax_f = axs[1, 0]
    if "force_ref" in p_data and "force_pred" in p_data:
        f_ref = p_data["force_ref"].flatten()
        f_pred = p_data["force_pred"].flatten()
        mae, rmse, r2 = _compute_metrics(f_ref * 1000.0, f_pred * 1000.0)
        _draw_parity_scatter(ax_f, f_ref, f_pred, "(c) Force Components Parity", "eV/Å", "#1f77b4", 0.25, 5, 8000)
        _annotate_metrics(ax_f, f"MAE : {mae:.2f} meV/Å\nRMSE: {rmse:.2f} meV/Å\nR²  : {r2:.4f}")
    else:
        ax_f.text(0.5, 0.5, "No Force Data", ha="center", va="center")

    # (d) Virial Stress Parity
    ax_s = axs[1, 1]
    if "stress_ref" in p_data and "stress_pred" in p_data and len(p_data["stress_ref"]) > 0:
        s_ref_n, s_pred_n, s_ref_s, s_pred_s = _extract_voigt_stress_components(
            p_data["stress_ref"], p_data["stress_pred"]
        )
        all_r = np.concatenate([s_ref_n, s_ref_s])
        all_p = np.concatenate([s_pred_n, s_pred_s])
        mae, rmse, r2 = _compute_metrics(all_r, all_p)
        _draw_stress_parity_scatter(ax_s, s_ref_n, s_pred_n, s_ref_s, s_pred_s, title="(d) Virial Stress Parity")
        _annotate_metrics(ax_s, f"MAE : {mae:.3f} GPa\nRMSE: {rmse:.3f} GPa\nR²  : {r2:.4f}")
    else:
        ax_s.text(0.5, 0.5, "Stress Evaluation Disabled\n(Non-periodic / Molecular Mode)", ha="center", va="center", color="#777777")
        ax_s.set_title("(d) Virial Stress Parity", fontsize=11, fontweight="bold", loc="left")

    out_path = save_plot(fig, out_path, format="pdf", dpi=300)
    plt.close(fig)

    sys.stdout.write(f">>> [TrainPlotter] Comprehensive diagnostic plot saved to: '{out_path}'\n")
    sys.stdout.flush()


# =============================================================================
# Sub-Routine Helper Methods
# =============================================================================

def _extract_voigt_stress_components(
    ref_matrices: np.ndarray, pred_matrices: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Separates 3x3 Cauchy stress tensors into diagonal normal tensions and
    off-diagonal shear stresses in Voigt notation.
    """
    ref_norm, pred_norm = [], []
    ref_shear, pred_shear = [], []

    # Handle shape (N_frames, 3, 3) or (N_frames, 9)
    r_m = ref_matrices.reshape(-1, 3, 3)
    p_m = pred_matrices.reshape(-1, 3, 3)

    for i in range(len(r_m)):
        # Normal components: sigma_xx, sigma_yy, sigma_zz
        ref_norm.extend([r_m[i, 0, 0], r_m[i, 1, 1], r_m[i, 2, 2]])
        pred_norm.extend([p_m[i, 0, 0], p_m[i, 1, 1], p_m[i, 2, 2]])

        # Shear components: sigma_yz, sigma_xz, sigma_xy
        ref_shear.extend([r_m[i, 1, 2], r_m[i, 0, 2], r_m[i, 0, 1]])
        pred_shear.extend([p_m[i, 1, 2], p_m[i, 0, 2], p_m[i, 0, 1]])

    return (
        np.array(ref_norm, dtype=np.float64),
        np.array(pred_norm, dtype=np.float64),
        np.array(ref_shear, dtype=np.float64),
        np.array(pred_shear, dtype=np.float64),
    )


def _draw_parity_scatter(
    ax: matplotlib.axes.Axes,
    ref: np.ndarray,
    pred: np.ndarray,
    title: str,
    unit: str,
    color: str,
    alpha: float,
    point_size: float,
    max_points: int = 6000,
) -> None:
    """Renders a standard scatter parity plot with an ideal y = x line."""
    if len(ref) == 0:
        return

    # Subsample if dataset is extraordinarily dense
    if len(ref) > max_points:
        idx = np.random.choice(len(ref), size=max_points, replace=False)
        r_p, p_p = ref[idx], pred[idx]
    else:
        r_p, p_p = ref, pred

    vmin = min(float(np.min(r_p)), float(np.min(p_p)))
    vmax = max(float(np.max(r_p)), float(np.max(p_p)))
    span = vmax - vmin
    pad = span * 0.05 if span > 1e-6 else 0.1
    lims = [vmin - pad, vmax + pad]

    ax.plot(lims, lims, color="#d62728", linestyle="--", lw=1.5, zorder=1)
    ax.scatter(r_p, p_p, color=color, alpha=alpha, s=point_size, edgecolors="none", rasterized=True, zorder=2)

    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel(f"Reference DFT ({unit})", fontsize=10, fontweight="bold")
    ax.set_ylabel(f"Predicted ML ({unit})", fontsize=10, fontweight="bold")
    ax.set_title(title, fontsize=11, fontweight="bold", loc="left")
    ax.grid(True, ls=":", alpha=0.5)


def _draw_stress_parity_scatter(
    ax: matplotlib.axes.Axes,
    ref_norm: np.ndarray,
    pred_norm: np.ndarray,
    ref_shear: np.ndarray,
    pred_shear: np.ndarray,
    title: str = "Stress Parity",
) -> None:
    """Renders stress parity differentiating normal vs. shear components."""
    all_r = np.concatenate([ref_norm, ref_shear])
    all_p = np.concatenate([pred_norm, pred_shear])
    if len(all_r) == 0:
        return

    vmin = min(float(np.min(all_r)), float(np.min(all_p)))
    vmax = max(float(np.max(all_r)), float(np.max(all_p)))
    span = vmax - vmin
    pad = span * 0.05 if span > 1e-6 else 0.5
    lims = [vmin - pad, vmax + pad]

    ax.plot(lims, lims, color="#d62728", linestyle="--", lw=1.5, zorder=1)
    if len(ref_norm) > 0:
        ax.scatter(ref_norm, pred_norm, color="#1f77b4", alpha=0.7, s=20, label="Normal", edgecolors="none", zorder=2)
    if len(ref_shear) > 0:
        ax.scatter(ref_shear, pred_shear, color="#ff7f0e", alpha=0.7, s=20, marker="^", label="Shear", edgecolors="none", zorder=2)

    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel("Reference DFT (GPa)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Predicted ML (GPa)", fontsize=10, fontweight="bold")
    ax.set_title(title, fontsize=11, fontweight="bold", loc="left")
    ax.legend(frameon=True, framealpha=0.9, loc="lower right", fontsize=9)
    ax.grid(True, ls=":", alpha=0.5)


def _annotate_metrics(ax: matplotlib.axes.Axes, text: str) -> None:
    """Places a translucent statistical info card in the top-left quadrant."""
    ax.text(
        0.05,
        0.95,
        text,
        transform=ax.transAxes,
        va="top",
        ha="left",
        fontsize=9,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc", alpha=0.85),
    )


__all__ = [
    "plot_train_loss",
    "plot_train_parity",
    "plot_train_diagnostics",
]