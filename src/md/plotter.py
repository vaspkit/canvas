"""
CANVAS: Computational Atomistic Neural-network Versatile Analysis Suite
Module: canvas.md.plotter
Author: CANVAS Core Development Team

File Capabilities & Features:
=============================
1. Headless Publication-Quality Renderer (MDPlotter):
   - Multi-panel thermodynamic dashboard rendering (Energy, Temperature, Pressure, Volume).
   - High-resolution figure export (PNG, PDF, SVG) with explicit DPI controls.
2. Advanced Transport & Structural Graphing:
   - plot_msd: Plots Mean Squared Displacement with linear Einstein regression window and slope.
   - plot_rdf: Dual-axis plot displaying pair distribution function g(r) alongside cumulative CN N(r).
   - plot_vdos: Vibrational Density of States phonon spectrum.
   - plot_van_hove: Self van Hove G_s(r, t) discrete displacement probability peaks.

Mathematical & Theoretical Foundations:
========================================
1. Conserved Thermodynamic Gauge:
       Delta H_drift = | H(t) - H(0) | / | H(0) |
   Monitors energy conservation stability across symplectic integration.
2. Einstein MSD Linear Fit Window:
       MSD(t) = 6 * D * t + b
   Highlighted with regression residuals and R^2 goodness-of-fit annotations.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence, Tuple, Union
import matplotlib
matplotlib.use("Agg")  # Force headless rendering
import matplotlib.pyplot as plt
import numpy as np

from canvas.io.plot_export import property_axes
from canvas.io.plot_runtime import add_colorbar, configured_plotter, save_plot
from canvas.md.result import MDResult


@configured_plotter
class MDPlotter:
    """Renders high-resolution publication-quality graphs for MDResult trajectories."""

    def __init__(self, result: MDResult, plot_config=None) -> None:
        self.res = result
        from canvas.io.plot_config import load_plot_config
        self.plot_config = plot_config if plot_config is not None else load_plot_config()

    def plot_summary(
        self,
        filename: Union[str, Path] = "md_trajectory_summary.pdf",
        dpi: Optional[int] = None,
    ) -> None:
        """Renders and saves a 4-panel thermodynamic trajectory dashboard."""
        res = self.res
        t_ps = res.time_points_fs / 1000.0

        fig, axs = plt.subplots(4, 1, figsize=(10, 12), sharex=True)
        plt.subplots_adjust(hspace=0.15)
        for name, axis in zip(
            ('energy', 'temperature', 'pressure', 'volume'), axs
        ):
            property_axes(name, axis)

        # Panel 1: Energy & Conserved Invariant
        axs[0].plot(t_ps, res.kinetic_energies, label="Kinetic Energy", lw=1)
        axs[0].plot(t_ps, res.total_energies, label="Total Energy", lw=1)
        axs[0].plot(t_ps, res.potential_energies, color="#1f77b4", lw=1.5, label="Potential Energy")
        axs[0].plot(t_ps, res.conserved_quantities, color="#d62728", lw=1.2, ls="--", label="Conserved Quantity")
        axs[0].set_ylabel("Energy (eV)", fontsize=11, fontweight="bold")
        axs[0].grid(True, linestyle=":", alpha=0.6)
        axs[0].legend(loc="upper right", frameon=True)
        axs[0].set_title(f"CANVAS MD Dashboard - Ensemble: {res.ensemble.upper()}", fontsize=13, fontweight="bold")

        # Panel 2: Temperature
        axs[1].plot(t_ps, res.temperatures, color="#2ca02c", lw=1.2, label="Instantaneous T")
        axs[1].axhline(np.mean(res.temperatures), color="#1b5e20", ls=":", label=f"Mean T ({np.mean(res.temperatures):.1f} K)")
        axs[1].set_ylabel("Temperature (K)", fontsize=11, fontweight="bold")
        axs[1].grid(True, linestyle=":", alpha=0.6)
        axs[1].legend(loc="upper right", frameon=True)

        # Panel 3: Pressure
        axs[2].plot(t_ps, res.pressures, color="#9467bd", lw=1.0, alpha=0.8, label="Instantaneous P")
        axs[2].axhline(np.mean(res.pressures), color="#4a148c", ls=":", label=f"Mean P ({np.mean(res.pressures):.2f} GPa)")
        axs[2].set_ylabel("Pressure (GPa)", fontsize=11, fontweight="bold")
        axs[2].grid(True, linestyle=":", alpha=0.6)
        axs[2].legend(loc="upper right", frameon=True)

        # Panel 4: Volume
        axs[3].plot(t_ps, res.volumes, color="#ff7f0e", lw=1.5, label="Cell Volume")
        axs[3].set_ylabel("Volume (Å³)", fontsize=11, fontweight="bold")
        axs[3].set_xlabel("Simulation Time (ps)", fontsize=11, fontweight="bold")
        axs[3].grid(True, linestyle=":", alpha=0.6)
        axs[3].legend(loc="upper right", frameon=True)

        self._save_figure(fig,filename,dpi)
        plt.close(fig)

    def plot_msd(
        self,
        species: str,
        filename: Union[str, Path] = "msd_diffusion.pdf",
        fit_range: Tuple[float, float] = (0.2, 0.8),
        dpi: Optional[int] = None,
    ) -> None:
        """Renders species MSD curve with fitted linear Einstein diffusion slope."""
        data = self.res.calculate_diffusion_diagnostics(species, fit_range=fit_range)
        t_ps, msd = data["time_ps"], data["msd_a2"]

        fig, ax = plt.subplots(figsize=(8, 6))
        ax.plot(t_ps, msd, color="#1f77b4", lw=2.0, label=f"MSD ({species})")
        fit = data["fit"]
        if fit is not None:
            first, last = fit["lag_indices"]
            times = t_ps[first:last + 1]
            slope = fit["D_cm2_s"] * 6e4
            prefix = "D" if data["status"] == "identified" else "Apparent D"
            label = f"{prefix} = {fit['D_cm2_s']:.3e} cm²/s (R² = {fit['R_squared']:.3f})"
            ax.plot(times, slope * times + fit["intercept_a2"], color="#d62728",
                    ls="--", lw=2.0, label=label)
        if data["status"] != "identified":
            ax.text(.98, .04, data["status"].replace("_", " "), transform=ax.transAxes,
                    ha="right")

        ax.set_xlabel("Time (ps)", fontsize=12, fontweight="bold")
        ax.set_ylabel("MSD (Å²)", fontsize=12, fontweight="bold")
        ax.set_title(f"Mean Squared Displacement - Species: {species}", fontsize=13, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(loc="upper left", frameon=True)

        self._save_figure(fig,filename,dpi)
        plt.close(fig)

    def plot_rdf(
        self,
        center: str,
        neighbor: str,
        filename: Union[str, Path] = "rdf_coordination.pdf",
        r_max: float = 6.0,
        dpi: Optional[int] = None,
    ) -> None:
        """Renders partial pair correlation function g(r) with cumulative coordination number N(r)."""
        r, gr = self.res.calculate_rdf(center, neighbor, r_max=r_max)
        _, nr = self.res.calculate_coordination_number(center, neighbor, r_max=r_max)

        fig, ax1 = plt.subplots(figsize=(8, 6))

        color = "#1f77b4"
        ax1.set_xlabel("Distance r (Å)", fontsize=12, fontweight="bold")
        ax1.set_ylabel(f"g_{{{center}-{neighbor}}}(r)", color=color, fontsize=12, fontweight="bold")
        ax1.plot(r, gr, color=color, lw=2.0, label="g(r)")
        ax1.tick_params(axis="y", labelcolor=color)
        ax1.set_ylim(bottom=0)
        ax1.grid(True, linestyle=":", alpha=0.6)

        property_axes('rdf', ax1)
        ax2 = ax1.twinx()
        property_axes('coordination', ax2)
        ax2.set_xlabel(ax1.get_xlabel())
        color = "#d62728"
        ax2.set_ylabel(f"Coordination Number N(r)", color=color, fontsize=12, fontweight="bold")
        ax2.plot(r, nr, color=color, lw=1.8, ls="--", label="N(r)")
        ax2.tick_params(axis="y", labelcolor=color)
        ax2.set_ylim(bottom=0)

        plt.title(f"Pair Distribution & Coordination: {center} - {neighbor}", fontsize=13, fontweight="bold")
        self._save_figure(fig,filename,dpi)
        plt.close(fig)

    def plot_advanced(self, method: str, params=None, filename='md_advanced.pdf',
                      x_key=None, y_keys=None, dpi=None):
        """Plot a new MDResult analysis using data labels supplied by caller.

        The result can be a (x,y[,z...]) tuple or a dictionary with named
        arrays. Complex observables are plotted as their real components.
        Unsupported multi-D arrays require explicit slice before plotting.
        """
        method='calculate_'+str(method).removeprefix('calculate_')
        if not callable(getattr(self.res,method,None)):
            raise ValueError(f'Unknown analysis method: {method}')
        data=getattr(self.res,method)(**(params or {}))
        if isinstance(data,dict):
            if x_key is None or not y_keys:
                raise ValueError('Dictionary results need x_key and y_keys')
            xs=np.asarray(data[x_key]);ys=[np.asarray(data[k]) for k in y_keys]
            labels=list(y_keys)
        elif isinstance(data,tuple) and len(data)>=2:
            xs=np.asarray(data[0]);ys=[np.asarray(k) for k in data[1:]]
            labels=[f'series_{i}' for i in range(1,len(data))]
        else:
            raise ValueError('Plotting requires 1D tuples or named dictionary arrays')
        if xs.ndim!=1 or any(y.shape!=xs.shape for y in ys):
            raise ValueError('Only 1D curves are supported; select a q vector or time slice')
        fig,ax=plt.subplots(figsize=(8,5))
        for y,label in zip(ys,labels):ax.plot(xs,y.real,label=label)
        ax.set(xlabel=str(x_key or 'Time / Coordinate'),ylabel='Observable',title=method)
        ax.grid(alpha=.25);ax.legend()
        self._save_figure(fig,filename,dpi)
        plt.close(fig)

    def plot_analysis(self, method, data, prefix):
        """Render one or more views of a stored offline analysis result."""
        if method == "thermal_conductivity":
            return self.plot_thermal(data, prefix)
        axes_labels = {
            "time_fs":"Time (fs)", "time_ps":"Time (ps)", "atom_ids":"Atom ID",
            "frequency_thz":"Frequency (THz)", "distance_a":"Distance (Å)",
            "rmsd_a":"RMSD (Å)", "rmsf_a":"RMSF (Å)", "vacf_a2_ps2":"VACF (Å²/ps²)",
            "spectrum":"Relative vibrational spectrum",
            "temperature_k":"Temperature (K)", "free_energy_ev":"Free energy (eV)",
            "md_energy_ev":"MD energy (eV)", "volume_a3":"Volume (Å³)",
            "potential_energy_ev":"Potential energy (eV)", "kinetic_energy_ev":"Kinetic energy (eV)",
            "total_energy_ev":"Total energy (eV)", "conserved_energy_ev":"Conserved energy (eV)",
            "pressure_gpa":"Pressure (GPa)", "max_frame_displacement_a":"Maximum frame displacement (Å)",
            "self_weighted_msd_a2":"Charge-weighted self MSD (e² Å²)",
            "charge_msd_e2_a2":"Collective charge MSD (e² Å²)",
            "current_acf_e2_a2_ps2": "Charge-current ACF (e² Å²/ps²)",
            "cumulative_sigma_s_m": "Cumulative conductivity (S/m)",
            "number_density_a3":"Number density (Å⁻³)", "mass_density_g_cm3":"Mass density (g/cm³)",
            "atomic_fraction":"Atomic fraction", "rdf":"g(r)", "correlation":"Survival probability",
            "alpha2":"Non-Gaussian parameter α₂",
        }
        simple = {
            "rmsd_rmsf": (("time_fs","rmsd_a"),("atom_ids","rmsf_a")),
            "velocity_spectrum": (("time_fs","vacf_a2_ps2"),("frequency_thz","spectrum")),
            "paired_residence": (("time_fs","correlation"),),
            "pcdat": (("distance_a","rdf"),),
            "ionic_conductivity": (("time_ps","self_weighted_msd_a2"),
                                   ("time_ps","charge_msd_e2_a2")),
            "haven_ratio": (("time_ps","charge_msd_e2_a2"),),
            "green_kubo_conductivity": (
                ("time_ps", "current_acf_e2_a2_ps2"),
                ("time_ps", "cumulative_sigma_s_m"),
            ),
            "transport_pool": (
                ("time_ps", "current_acf_e2_a2_ps2"),
                ("time_ps", "cumulative_sigma_s_m"),
            ),
            "non_gaussian": (("time_ps","alpha2"),),
        }
        views = []
        curve_labels = []
        def numeric(values):
            if isinstance(values,dict) and set(values)=={"real","imag"}:
                return complex(values["real"],values["imag"])
            if isinstance(values,list):
                return [numeric(value) for value in values]
            return np.nan if values is None else values

        def add(x,y,xlabel,ylabel,name,heat=False):
            views.append((np.asarray(numeric(x)),np.asarray(numeric(y)),xlabel,ylabel,name,heat))
        if method in ("isf","dsf") and isinstance(data,dict):
            return [path for part,values in data.items()
                    for path in self.plot_analysis(method,values,f"{prefix}_{part}")]
        if method in simple and isinstance(data,dict):
            for x,y in simple[method]:
                if y in data:
                    add(data[x],data[y],x,y,y)
        elif method == "green_kubo_species":
            components = [data]
            curve_labels = ["Total"]
            for pair in data["species_decomposition"]["pairs"]:
                label = "–".join(pair["species"])
                if "self" in pair:
                    components.extend((pair["self"], pair["distinct"]))
                    curve_labels.extend((f"{label} self", f"{label} distinct"))
                else:
                    components.append(pair)
                    curve_labels.append(label)
            for _, key in simple["green_kubo_conductivity"]:
                curves = np.column_stack([component[key] for component in components])
                add(data["time_ps"], curves, "Lag (ps)", key, key)
        elif method in ("isf","dsf","msd","non_gaussian","van_hove","distinct_van_hove",
                        "rdf","rdf_2d","time_resolved_rdf","four_point_susceptibility",
                        "diffusion_decomposition","vacf","vdos","angle_distribution",
                        "coordination_number") and isinstance(data,(tuple,list)):
            unit_x,labels = {
                "isf":("Lag (frames)",("F(q,t)",)),
                "dsf":("Frequency (THz)",("S(q,f)",)),
                "msd":("Time (ps)",("MSD (Å²)",)),
                "non_gaussian":("Time (ps)",("Non-Gaussian parameter",)),
                "van_hove":("Radius (Å)",("Self distribution",)),
                "distinct_van_hove":("Radius (Å)",("Distinct density (Å⁻³)",)),
                "rdf":("Radius (Å)",("g(r)",)), "rdf_2d":("Radius (Å)",("g₂ᴅ(r)",)),
                "time_resolved_rdf":("Radius (Å)",("g(r)",)),
                "four_point_susceptibility":("Time (ps)",("Overlap","χ₄")),
                "diffusion_decomposition":("Time (ps)",("Self MSD (Å²)","Distinct MSD (Å²)","Collective MSD (Å²)")),
                "vacf":("Time (ps)",("Normalized VACF",)),
                "vdos":("Frequency (THz)",("Relative spectrum",)),
                "angle_distribution":("Angle (°)",("Probability density",)),
                "coordination_number":("Radius (Å)",("Coordination number",)),
            }[method]
            for i,label in enumerate(labels,1):
                y = np.asarray(numeric(data[i]))
                if method in ("rdf_2d","time_resolved_rdf") and y.ndim==2:
                    add(data[0],y,unit_x,"Frame block",f"view{i}",heat=True)
                else:
                    add(data[0],y,unit_x,label,f"view{i}")
        elif method == "slab_rdf":
            add(data["radius_a"], data["rdf"], "Radius (Å)", "g(r)", "slab_rdf")
        elif method == "reactive_analysis":
            counts = data["species"]
            curve_labels = sorted({label for frame in counts for label in frame})
            timeline = np.arange(len(counts))*data["frame_interval_fs"]
            values = [[frame.get(label, 0) for label in curve_labels] for frame in counts]
            add(timeline, values, "Time (fs)", "Molecule count", "species")
        elif method == "four_point_structure":
            curve_labels = [f"q = {q}" for q in data["q_inv_a"]]
            add(data["time_ps"], data["s4"], "Lag (ps)", "S₄(q, t)", "s4")
            bins = np.asarray(data["radial_edges_a"])
            add(.5*(bins[1:]+bins[:-1]), data["g4"], "Radius (Å)", "Lag (ps)",
                "g4", heat=data["time_ps"])
        elif method == "cascade_damage":
            curve_labels = ["Vacant sites", "Interstitials"]
            values = np.column_stack([data["vacancies"], data["interstitials"]])
            add(data["time_fs"], values, "Time (fs)", "Defect count", "damage")
        elif method == "current_spectrum":
            curve_labels = [f"q = {q}" for q in data["q_inv_a"]]
            for mode in ("longitudinal", "transverse"):
                add(data["frequency_thz"], np.asarray(data[mode]["spectrum"]).T,
                    "Frequency (THz)", f"{mode.capitalize()} power (Å²/ps)", mode)
        elif method == "shear_viscosity":
            curve_labels = data["components"]
            add(data["time_ps"], data["cumulative_pa_s"], "Lag (ps)",
                "Running viscosity (Pa s)", "viscosity")
        elif method == "local_temperature":
            add(data["fractional_centers"], data["temperature_k"],
                "Fractional position", "Temperature (K)", "temperature")
        elif method=="trajectory_quality":
            for label,arr in data["samples"].items():
                add(data["time_fs"],arr,"Time (fs)",label,label)
        elif method=="layer_profile":
            for key in ("number_density_a3","mass_density_g_cm3","atomic_fraction"):
                values = np.column_stack([group[key] for group in data["groups"].values()])
                add(data["distance_a"],values,"Distance (Å)",key,key)
        elif method=="van_hove_series":
            for key in ("self_radial_probability_a_inv","distinct_number_density_a3_inv"):
                if key in data:
                    add(data["radius_a"],data[key],"Radius (Å)","Lag (fs)",key,heat=data["time_fs"])
        elif method=="bond_histogram":
            add(data["centers"],data["percent"],"Bin coordinate","Occurrences (%)","histogram")
        elif method=="non_affine":
            vals = data["d2min_a2"]
            add(np.arange(1,len(vals)+1),vals,"Atom ID","D²min (Å²)","d2min")
        elif method=="atomic_displacement":
            add(data["time_fs"],data["magnitude_a"],"Time (fs)","Displacement (Å)","magnitude")
        elif method == "pair_distances":
            curve_labels = [f"{i}–{j}" for i, j in data["pair_atom_ids"]]
            time = data["time_fs"]
            add(time, data["distance_a"], "time_fs", "distance_a", "distance")
            if "contact" in data:
                add(time, data["contact"], "time_fs", "Contact (0 or 1)", "contact")
        elif method == "atomic_msd":
            curve_labels = [f"Atom {atom_id}" for atom_id in data["atom_ids"]]
            add(data["time_ps"], data["msd_a2"], "Lag (ps)", "MSD (Å²)", "msd")
        elif method == "diffusion_diagnostics":
            add(data["time_ps"], data["msd_a2"], "Lag (ps)", "MSD (Å²)", "msd")
        elif method == "transport_convergence":
            rows = data["prefixes"]
            duration = [row["duration_ps"] for row in rows]
            for key, label in (
                ("sigma_ne_s_m", "Nernst–Einstein conductivity (S/m)"),
                ("einstein_sigma_charge_s_m", "Einstein charge conductivity (S/m)"),
                ("green_kubo_sigma_charge_s_m", "Green–Kubo conductivity (S/m)"),
                ("haven_ratio_ne_over_charge", "Haven ratio"),
            ):
                estimates = [row["estimates"][key] for row in rows]
                add(duration, estimates, "Trajectory span (ps)", label, key)
        elif method=="diffusion_tensor":
            for symbol,entry in data.items():
                add(entry["time_fs"],np.trace(entry["covariance_a2"],axis1=1,axis2=2),
                    "Time (fs)","Total MSD (Å²)",symbol)
        elif method=="crystallinity":
            values = data["crystalline_fraction"]
            add(np.arange(len(values)),values,"Frame","Crystalline fraction","fraction")
        elif method=="sro":
            values = data["alpha"] if isinstance(data,dict) else data
            add(np.arange(len(values)),values,"Frame","Warren–Cowley α","order")
        elif method=="steinhardt_series":
            for family in ("local_q","local_w"):
                for l,values in data[family].items():
                    add(data["time_fs"],values,"Time (fs)",f"{family[-1]}{l}",f"{family}_{l}")
        elif method in ("ion_hopping","site_occupancy","migration_network"):
            n = len(data["occupancy"])
            add(np.arange(1,n+1),data["occupancy"],"Site","Fractional occupancy","occupancy")
            add(np.arange(1,n+1),data["hop_counts"],"Destination site","Departure site","hops",heat=True)
        elif method=="sdf":
            section = np.sum(data["probability"],axis=2).T
            add((np.arange(section.shape[1])+.5)/section.shape[1],section,
                "Fractional a","Fractional b","xy",heat=(np.arange(len(section))+.5)/len(section))
        elif method=="hydrogen_bonds":
            values = data["correlation"]
            add(np.arange(len(values)),values,"Lag (frames)","H-bond survival","survival")
        elif method=="msd_fit":
            t = np.asarray(data["fit_times_fs"], dtype=float)
            y = t*data["slopes_a2_fs"][-1]+data["intercepts_a2"][-1]
            add(t,y,"Time (fs)","MSD fit (Å²)","fit")
        elif method=="arrhenius":
            if "phase_fits" in data:
                return [path for i, fit in enumerate(data["phase_fits"].values(), 1)
                        for path in self.plot_analysis(method, fit, f"{prefix}_phase{i}")]
            values = data["fit_diffusion_cm2_s"]
            add(data["temperature_k"],values,"Temperature (K)","Fitted D (cm²/s)","fit")
        elif method=="dynamic_coordination":
            add(np.arange(len(data)),np.mean(data,axis=1),"Frame","Mean coordination","coordination")
        elif method=="residence":
            add(np.arange(len(data[0])),data[0],"Lag (frames)","Survival","survival")

        paths = []
        for x,y,xlabel,ylabel,name,heat in views:
            fig,ax = plt.subplots()
            try:
                if heat is not False:
                    vertical = np.arange(1,len(y)+1) if heat is True else np.asarray(heat)
                    config = self.plot_config
                    limits = config["contour_limits"]
                    options = {} if limits is None else dict(zip(("vmin", "vmax"), limits))
                    image = ax.pcolormesh(
                        x, vertical, y, shading="nearest", cmap=config["color_map"],
                        **options,
                    )
                    intensity_labels = {
                        "self_radial_probability_a_inv":"Radial probability (Å⁻¹)",
                        "distinct_number_density_a3_inv":"Distinct density (Å⁻³)",
                        "xy":"Projected voxel probability", "hops":"Transition count",
                        "g4": "Connected overlap G₄(r, t)",
                    }
                    add_colorbar(
                        fig, image, ax=ax, label=intensity_labels.get(name, "g(r)"),
                    )
                else:
                    if curve_labels:
                        for curve, label in zip(y.T, curve_labels):
                            if method == "reactive_analysis" or (
                                    method == "pair_distances" and name == "contact"):
                                ax.step(x, curve, label=label, where="post")
                            else:
                                ax.plot(x, curve, label=label)
                    else:
                        ax.plot(x,y.real)
                        if np.iscomplexobj(y) and np.any(y.imag):
                            ax.plot(x,y.imag,linestyle="--")
                if method == "diffusion_diagnostics":
                    ax.set_title(f"Diffusion {data['status'].replace('_', ' ')}")
                    if data["fit"] is not None:
                        lo, hi = data["fit"]["time_window_ps"]
                        ax.axvspan(lo, hi, alpha=.15, label="Fit window")
                        ax.legend()
                if method in ("green_kubo_conductivity", "green_kubo_species"):
                    ax.set_title(f"Green–Kubo: {data['status'].replace('_', ' ')}")
                    window = data["integration_window"]
                    if window is not None:
                        lo, hi = window["cutoff_window_ps"]
                        ax.axvspan(lo, hi, alpha=.15, label="Cutoff window")
                        ax.legend()
                if method in ("ionic_conductivity", "haven_ratio") and "diagnostics" in data:
                    report = data["diagnostics"]
                    key = (
                        "haven_ratio_ne_over_charge" if method == "haven_ratio"
                        else "sigma_ne_s_m" if name == "self_weighted_msd_a2"
                        else "sigma_charge_s_m"
                    )
                    label = {
                        "sigma_ne_s_m": "Nernst–Einstein conductivity",
                        "sigma_charge_s_m": "Collective conductivity",
                        "haven_ratio_ne_over_charge": "Haven ratio",
                    }[key]
                    status = "not identified" if report["reasons"][key] else "identified"
                    ax.set_title(f"{label} {status}")
                    lo, hi = report["fit"]["time_window_ps"]
                    ax.axvspan(lo, hi, alpha=.15, label="Fit window")
                    ax.legend()
                ax.set(xlabel=axes_labels.get(xlabel,xlabel),ylabel=axes_labels.get(ylabel,ylabel))
                for spine in ax.spines.values():
                    spine.set_visible(True)
                if method in ("green_kubo_conductivity", "green_kubo_species"):
                    self._save_figure(fig, f"{prefix}_{name}.pdf", marker_area_factor=.25)
                else:
                    self._save_figure(fig,f"{prefix}_{name}.pdf")
                paths.extend(self._last_saved_paths)
            finally:
                plt.close(fig)
        return paths

    def _fill_areas(self, fig):
        if self.plot_config["fill_areas"]:
            for ax in fig.axes:
                for line in ax.lines:
                    if line.get_transform() is ax.transData:
                        ax.fill_between(line.get_xdata(), line.get_ydata(), 0,
                                        color=line.get_color(), alpha=.2)

    def _save_figure(self,fig,filename,dpi=None,*,marker_area_factor=1.):
        config=self.plot_config if dpi is None else self.plot_config.with_overrides({'figure_dpi':dpi})
        if marker_area_factor != 1.:
            config = config.with_overrides({
                "marker_scale": config["marker_scale"] * marker_area_factor,
            })
        explicit_size=any(config.sources[k]!='builtin' for k in ('figure_width','figure_height'))
        with config.context():
            config.apply(fig,resize=len(fig.axes)==1 or explicit_size)
            self._fill_areas(fig)
            path=Path(filename);path.parent.mkdir(parents=True,exist_ok=True)
            save_plot(fig, path, plot_config=config, apply_style=False,
                      bbox_inches='tight')
            self._last_saved_paths = fig._canvas_saved_paths

    @classmethod
    def plot_thermodynamics(
        cls,
        result: MDResult,
        save_path: Union[str, Path] = "md_trajectory_summary.pdf",
        dpi: Optional[int] = None,
    ) -> None:
        """Class method facade to plot thermodynamics trajectory dashboard."""
        plotter = cls(result)
        plotter.plot_summary(filename=save_path, dpi=dpi)

    plot_thermo = plot_thermodynamics
    def _groups(self, params):
        """Freeze selector membership on the first saved production frame."""
        from canvas.core.selector import AtomSelector, AtomGroup
        from canvas.core.structure import Structure
        keys=('select_species','select_atoms','select_x_range','select_y_range','select_z_range')
        explicit=any(params.get(k) is not None and str(params[k]).strip().lower() not in ('','none') for k in keys)
        if not len(self.res.trajectory_coords):
            raise ValueError('No production trajectory frames are available.')
        frame=Structure._from_native(lattice=self.res.trajectory_cells[0],coords=self.res.trajectory_coords[0],
                        elements=self.res.elements,coords_are_cartesian=True)
        if explicit:
            # Avoid the core resolver's missing-channel padding: mismatched
            # non-scalar lists would otherwise accidentally select all atoms.
            sizes=[len([v for v in str(params[k]).split(';') if v.strip()]) for k in keys if params.get(k) is not None]
            if sizes and any(size not in (1,max(sizes)) for size in sizes):
                raise ValueError('Partitioned selection parameters must have one or the same number of groups.')
            groups=AtomSelector.resolve_groups(frame,params)
        else:
            groups=[]
            for element in dict.fromkeys(self.res.elements):
                ids=np.flatnonzero(np.array(self.res.elements)==element)
                mask=np.zeros(len(self.res.elements),dtype=bool);mask[ids]=True
                groups.append(AtomGroup(element,ids,mask))
        if any(not len(group) for group in groups):
            raise ValueError('An atom selection matched no atoms; check selector ranges on the first production frame.')
        # Include all filters and an ordinal so spatial channels cannot share labels.
        labeled=[]
        for i,g in enumerate(groups):
            extra=[]
            for key in ('select_x_range','select_y_range'):
                if explicit and params.get(key) is not None:
                    parts=str(params[key]).split(';');value=parts[0] if len(parts)==1 else parts[i]
                    extra.append(f'{key[7].upper()}({value})')
            labeled.append((f'{i+1}: {g.label} {" ".join(extra)} (N={len(g)})',g.indices))
        return labeled

    def _save_curves(self,curves, filename, xlabel, ylabel, title):
        with self.plot_config.context():
            fig,ax=plt.subplots(figsize=(self.plot_config['figure_width'],self.plot_config['figure_height']),layout='constrained')
        try:
            for label,x,y in curves:
                ax.plot(x,y,label=label,lw=1.4)
            ax.set(xlabel=xlabel,ylabel=ylabel,title=title)
            ax.grid(alpha=.25);ax.legend(fontsize=8)
            path=Path(filename);path.parent.mkdir(parents=True,exist_ok=True)
            self.plot_config.apply(fig)
            self._fill_areas(fig)
            return save_plot(fig, path, plot_config=self.plot_config,
                             apply_style=False, bbox_inches='tight')
        finally:
            plt.close(fig)

    def plot_thermal(self, data, prefix):
        """Save the current, diagonal HCACF and running conductivity separately."""
        paths = []
        lag = data["lag_ps"]
        if "energy_current_ev_a_ps" in data:
            axes = "uv" if "area_a2" in data else "xyz"
            series = [("energy_current", data["energy_current_ev_a_ps"],
                       data["time_ps"], "Energy current (eV Å/ps)")]
            for key, name, ylabel in (
                ("cumulative_sheet_w_k", "sheet_conductance", "Sheet (W/K)"),
                ("cumulative_kappa_w_m_k", "thermal_conductivity", "κ (W/m/K)"),
            ):
                if key in data:
                    tensor = np.asarray(data[key], float)
                    series.append((name, tensor.diagonal(axis1=1, axis2=2),
                                   lag, ylabel))
            for name, values, x, ylabel in series:
                if not np.isfinite(values).any():
                    continue
                curves = [(axis, x, y) for axis, y in zip(axes, np.asarray(values).T)]
                paths.append(self._save_curves(
                    curves, f"{prefix}_{name}.pdf",
                    "Time (ps)" if name == "energy_current" else "Lag (ps)",
                    ylabel, name.replace("_", " ").capitalize(),
                ))
            return paths
        for name, values, x, ylabel, title in (
            ("heat_current", np.asarray(data["heat_current_ev_a_ps"]), data["time_ps"],
             "Heat current (eV Å/ps)", "Heat current"),
            ("hcacf", np.diagonal(data["hcacf_ev2_a2_ps2"], axis1=1, axis2=2),
             lag, "HCACF (eV² Å²/ps²)", "Heat-current autocorrelation"),
            ("thermal_conductivity", np.diagonal(
                data["cumulative_kappa_w_m_k"], axis1=1, axis2=2
             ), lag, "κ (W/m/K)", "Running thermal conductivity"),
        ):
            curves = [(axis, x, row) for axis, row in zip("xyz", values.T)]
            if name == "thermal_conductivity":
                curves.append(("Trace / 3", x, data["isotropic_w_m_k"]))
            paths.append(self._save_curves(
                curves, f"{prefix}_{name}.pdf",
                "Time (ps)" if name == "heat_current" else "Lag (ps)", ylabel, title,
            ))
        return paths

    def plot_all(self, output_prefix='md', params=None, properties=None):
        original=self.plot_config
        try:
            return self._plot_all(output_prefix,params,properties)
        finally:
            self.plot_config=original

    def _plot_all(self, output_prefix='md', params=None, properties=None):
        """Save available properties as PDFs and return a manifest of skipped plots.

        Selector groups are static material identities, not instantaneous spatial
        populations. Defaults: per element, unique RDF pairs, directed CN/angles.
        No benchmark-specific reference curve or automatic claim of diffusion.
        """
        import json
        import warnings
        from itertools import combinations_with_replacement,product
        from canvas.md.schema import sanitize_md_params
        from canvas.md.transport import compute_vacf
        p=sanitize_md_params(params or {})
        config=self.plot_config.with_overrides(params or {})
        self.plot_config=config
        p.update(dict(config.values))
        prefix=Path(output_prefix).expanduser();prefix.parent.mkdir(parents=True,exist_ok=True)
        manifest={'saved':{},'skipped':{},'notes':[], 'groups':[], 'plot_config':config.manifest()}
        selected=None if properties is None else set(properties)
        def wants(name):
            if selected is not None:return name in selected
            return name not in ('thermo','analysis_summary') or p['plot_summary']
        def skip(name,reason):
            manifest['skipped'][name]=str(reason)
            warnings.warn(f'[MDPlotter] {name} skipped: {reason}',UserWarning,stacklevel=2)
        def emit(name,curves,xlabel,ylabel,title):
            if not curves:
                skip(name,'No valid nonempty curves.');return
            filename=str(config.output_path(f'{prefix}_{name}.pdf'))
            self._save_curves(curves,filename,xlabel,ylabel,title)
            manifest['saved'][name]=filename
        for name,ylabel,curves in (
            ('temperature','Temperature (K)',[('System',self.res.time_points_fs/1000,self.res.temperatures)]),
            ('energy','Energy (eV)',[(key,self.res.time_points_fs/1000,value) for key,value in
                (('Potential',self.res.potential_energies),('Kinetic',self.res.kinetic_energies),('Total',self.res.total_energies))]),
            ('conserved_energy','Extended / mechanical energy (eV)',[('Integrator diagnostic',self.res.time_points_fs/1000,self.res.conserved_quantities)]),
            ('pressure','Pressure (GPa)',[('Hydrostatic',self.res.time_points_fs/1000,self.res.pressures)]),
            ('volume','Volume (Angstrom^3)',[('Cell',self.res.time_points_fs/1000,self.res.volumes)]),
        ):
            if wants(name):
                if not self.res.thermodynamic_data_available:skip(name,'No thermodynamic histories in imported trajectory.')
                elif not any(np.all(np.isfinite(y)) for _,_,y in curves):skip(name,'No finite values available.')
                else:emit(name,curves,'Time (ps)',ylabel,name.replace('_',' ').title())
        if wants('thermo'):
            if self.res.thermodynamic_data_available:
                filename=str(config.output_path(f'{prefix}_thermo.pdf'))
                self.plot_summary(filename)
                for index, output in enumerate(self._last_saved_paths):
                    manifest['saved'][f'thermo_{index + 1}'] = str(output)
            else:skip('thermo','Trajectory import has no thermodynamic histories.')
        try:
            groups=self._groups(p);analyzer=self.res.analyzer
        except ValueError as error:
            skip('analysis',error)
            groups=[];analyzer=None
        manifest['groups']=[{'label':name,'indices_zero_based':ids.tolist()} for name,ids in groups]
        if analyzer is not None:
            n=analyzer.n_frames
            stride=p['analysis_stride'] or max(1,int(np.ceil(n/50)))
            lag=p['van_hove_lag'] or max(1,n//10)
            manifest['parameters']={'structural_stride_frames':stride,'rdf_cutoff_A':p['rdf_cutoff'],
                                    'angle_cutoff_A':p['angle_cutoff'],'van_hove_lag_frames':lag,
                                    'van_hove_lag_ps':lag*analyzer.dt_ps,'selector_frame':0}
            if not all(self.res.pbc):manifest['notes'].append('RDF uses 3D cell-volume normalization, including any vacuum.')
            variable=not np.allclose(analyzer.cells,analyzer.cells[0],rtol=1e-8,atol=1e-10)
            if variable:manifest['notes'].append('Cartesian MSD contains affine cell motion; automatic diffusion fits are omitted.')
            rdf_curves=[]
            for name,method,ordered,ylabel in [('rdf',analyzer.calculate_rdf,False,'g(r)'),
                                             ('coordination',analyzer.calculate_coordination_number,True,'Coordination number'),
                                             ('angles',analyzer.calculate_angle_distribution,True,'Probability density (1/degree)')]:
                if not wants(name) and not (name=='rdf' and wants('analysis_summary')):continue
                curves=[]
                pairs=product(groups,repeat=2) if ordered else combinations_with_replacement(groups,2)
                for (a,ai),(b,bi) in pairs:
                    try:
                        kw={'r_cut':p['angle_cutoff']} if name=='angles' else {'r_max':p['rdf_cutoff']}
                        x,y=method(ai,bi,stride=stride,**kw)
                        if name=='angles' and not np.any(y):continue
                        curves.append((f'{a} -> {b}',x,y))
                    except ValueError as error:skip(f'{name}:{a}->{b}',error)
                if name=='rdf':rdf_curves=curves
                emit(name,curves,'Angle (degree)' if name=='angles' else 'r (Angstrom)',ylabel,
                     'Geometric angles (center -> neighbor group)' if name=='angles' else name.upper())
            total_curves=[];component_curves=[];diffusion_curves=[];fit_records=[]
            need_msd=any(wants(k) for k in ('msd','msd_components','diffusion','analysis_summary'))
            if need_msd:
                for label,ids in groups:
                    try:
                        t,total,components=analyzer.calculate_msd(ids,return_components=True)
                        total_curves.append((label,t,total))
                        for axis in range(3):component_curves.append((f'{label} {"xyz"[axis]}',t,components[:,axis]))
                        if (wants('diffusion') or wants('analysis_summary')) and any(
                            self.res.pbc
                        ):
                            axes = tuple(map(int, np.flatnonzero(self.res.pbc)))
                            projected = components[:, axes].sum(axis=1)
                            diagnostics = analyzer._diagnose_diffusion(ids, axes, t, projected)
                            diagnostics.pop("time_ps")
                            diagnostics.pop("msd_a2")
                            record = {"group": label, "axes": list(axes),
                                      "status": diagnostics["status"],
                                      "diagnostics": diagnostics}
                            if n >= 4 and not variable:
                                from canvas.md.transport import fit_diffusion_coefficient

                                dim = len(axes)
                                d, r2 = fit_diffusion_coefficient(t, projected, dim=dim)
                                record.update(D_cm2_s=d, R_squared=r2, fit_fraction=[.2, .8])
                                plateau = projected[1:] / (2 * dim * t[1:]) * 1e-4
                                if diagnostics["status"] == "identified":
                                    status = f"D={diagnostics['D_cm2_s']:.3g}"
                                else:
                                    status = "diffusion not identified"
                                diffusion_curves.append((f"{label}: {status}", t[1:], plateau))
                            fit_records.append(record)
                    except ValueError as error:skip(f'msd:{label}',error)
                if wants('msd'):emit('msd',total_curves,'Lag (ps)','MSD (Angstrom^2)','Total Cartesian MSD')
                if wants('msd_components'):emit('msd_components',component_curves,'Lag (ps)','MSD (Angstrom^2)','Cartesian MSD components')
                if wants('diffusion'):emit('diffusion',diffusion_curves,'Lag (ps)','MSD / (2 d t) (cm^2/s)','Apparent diffusion; linear regime must be checked')
                manifest['diffusion_fits']=fit_records
            spectra=[]
            for name in ('vdos','vacf','van_hove','non_gaussian'):
                if not wants(name) and not (name=='vdos' and wants('analysis_summary')):continue
                curves=[]
                if name in ('vdos','vacf') and analyzer.velocities is None:
                    skip(name,'Velocities were not recorded.');continue
                for label,ids in groups:
                    try:
                        if name=='vdos':x,y=analyzer.calculate_vdos(ids,max_freq_thz=p['vdos_max_thz'])
                        elif name=='vacf':x,y=compute_vacf(analyzer.velocities,ids,analyzer.dt_fs)
                        elif name=='van_hove':x,y=analyzer.calculate_van_hove(ids,lag,r_max=p['rdf_cutoff'])
                        else:x,y=analyzer.calculate_non_gaussian(ids,stride=max(1,n//100))
                        if not len(x):continue
                        curves.append((label,x,y))
                    except ValueError as error:skip(f'{name}:{label}',error)
                if name=='vdos':spectra=curves
                if wants(name):
                    xlabel={'vdos':'Frequency (THz)','vacf':'Lag (ps)','van_hove':'r (Angstrom)','non_gaussian':'Lag (ps)'}[name]
                    ylabel={'vdos':'Normalized spectrum (1/THz)','vacf':'Cvv(t) / Cvv(0)','van_hove':'Gs(r,t) (1/Angstrom^3)','non_gaussian':'alpha2 (3D definition)'}[name]
                    emit(name,curves,xlabel,ylabel,name.replace('_',' ').title())
            if wants('analysis_summary'):
                fig,axs=plt.subplots(2,2,figsize=(11,8),layout='constrained')
                try:
                    for name, axis in zip(
                        ('rdf', 'msd', 'vdos', 'diffusion'), axs.flat
                    ):
                        property_axes(name, axis)
                    for axis, xlabel, ylabel in zip(
                        axs.flat,
                        ('r (Angstrom)', 'Lag (ps)', 'Frequency (THz)', 'Lag (ps)'),
                        ('g(r)', 'MSD (Angstrom^2)',
                         'Normalized spectrum (1/THz)', 'D (cm^2/s)'),
                    ):
                        axis.set(xlabel=xlabel, ylabel=ylabel)
                    for ax,curves,title in zip(axs.flat,[rdf_curves,total_curves,spectra,diffusion_curves],['RDF (Angstrom, g(r))','MSD (ps, Angstrom^2)','VDOS (THz, 1/THz)','Apparent diffusion (ps, cm^2/s)']):
                        for label,x,y in curves:ax.plot(x,y,label=label)
                        ax.set_title(title);ax.grid(alpha=.25)
                        if curves:ax.legend(fontsize=7)
                        else:ax.text(.5,.5,'Unavailable; see plot manifest',ha='center',transform=ax.transAxes)
                    filename = config.output_path(f'{prefix}_analysis_summary.pdf')
                    save_plot(fig, filename, plot_config=config)
                    for index, output in enumerate(fig._canvas_saved_paths):
                        manifest['saved'][f'analysis_summary_{index + 1}'] = str(output)
                finally:plt.close(fig)
        path=Path(f'{prefix}_plots.json');path.write_text(json.dumps(manifest,indent=2)+'\n')
        for filename in manifest['saved'].values():print(f'>>> [MDPlotter] Saved: {filename}')
        return manifest

    def plot_vdos(self, selection=None, filename='vdos.pdf', max_freq_thz=30.0):
        x,y=self.res.calculate_vdos(selection,max_freq_thz=max_freq_thz)
        self._save_curves([(str('All' if selection is None else selection),x,y)],filename,'Frequency (THz)','Normalized spectrum (1/THz)','VDOS')

    def plot_vacf(self, selection='all', filename='vacf.pdf'):
        from canvas.md.structural import _resolve_atom_indices
        from canvas.md.transport import compute_vacf
        analyzer=self.res.analyzer
        if analyzer.velocities is None:raise ValueError('VACF requires velocities.')
        x,y=compute_vacf(analyzer.velocities,_resolve_atom_indices(selection,self.res.elements),analyzer.dt_fs)
        self._save_curves([(str(selection),x,y)],filename,'Lag (ps)','Cvv(t) / Cvv(0)','VACF')

    def plot_van_hove(self, selection='all', lag_frame=1, filename='van_hove.pdf'):
        x,y=self.res.calculate_van_hove(selection,lag_frame)
        self._save_curves([(str(selection),x,y)],filename,'r (Angstrom)','Gs(r,t) (1/Angstrom^3)','Self van Hove')
