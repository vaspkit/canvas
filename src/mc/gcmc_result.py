"""Production averages, diagnostics and plot archives for open systems."""

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from canvas.io.checkpoint import atomic_dump_json


@dataclass
class GCMCResult:
    """Particle counts refer to guests, including whole molecular units."""

    final_structure: object
    species: list
    volume: float
    samples: np.ndarray
    moves: dict
    evaluations: int
    params: object
    scan: list = field(default_factory=list)
    provenance: dict = field(default_factory=dict)

    widom: dict = field(default_factory=dict)
    exchange: list = field(default_factory=list)

    @property
    def production(self):
        return self.samples[self.samples[:, 0] > self.params.equilibration_steps]

    def summary(self):
        data = self.production
        counts = data[:, 2:]
        stats = {}
        for name, x in zip(self.species, counts.T):
            from .statistics import chain_stats

            stats[name] = dict(chain_stats(x), density_a3_inv=x.mean()/self.volume)
        covariance = (counts-counts.mean(axis=0)).T @ (counts-counts.mean(axis=0))
        extra = {}
        if self.params.calculate_loading or self.params.calculate_isosteric_heat:
            from .adsorption import properties

            extra = properties(self, stats)
        return dict(adsorption=extra, widom=self.widom, exchanges=len(self.exchange),
                    provenance=self.provenance, components=stats, species=self.species, mean_energy_ev=data[:, 1].mean(),
                    covariance=(covariance/len(data)).tolist(), volume_a3=self.volume,
                    samples=len(data), moves=self.moves, evaluations=self.evaluations,
                    params=self.params.to_dict(), scan=self.scan)

    def export(self):
        prefix = self.params.output_prefix
        doc = self.summary()
        atomic_dump_json(doc, f"{prefix}_summary.json")
        if self.widom:
            atomic_dump_json(self.widom, f"{prefix}_widom.json")
        if self.exchange:
            diagnostics = self.provenance["replica_diagnostics"]
            atomic_dump_json(dict(diagnostics=diagnostics, columns=["step", "left", "log_ratio",
                                           "accepted", "walkers"],
                                  swaps=self.exchange), f"{prefix}_exchange.json")
        if doc["adsorption"]:
            atomic_dump_json(doc["adsorption"], f"{prefix}_adsorption.json")
        columns = " ".join(self.species)
        production = self.samples[:, 0] > self.params.equilibration_steps
        density = self.samples[:, 2:]/self.volume
        labels = " ".join(f"rho_{k}_A^-3" for k in self.species)
        table = np.column_stack([self.samples, production,
                                 np.full(len(production), self.volume), density])
        np.savetxt(f"{prefix}_samples.dat", table,
                   header=f"attempt energy_eV {columns} production volume_A3 {labels}")
        hist = np.column_stack([np.bincount(x.astype(int),
                               minlength=int(self.production[:, 2:].max())+1)
                               for x in self.production[:, 2:].T])
        np.savetxt(f"{prefix}_histogram.dat",
                   np.column_stack([np.arange(len(hist)), hist/len(self.production)]),
                   header="N "+columns)
        with open(f"{prefix}_summary.txt", "w") as out:
            print("GCMC production", len(self.production), "samples", file=out)
            print("Provenance", self.provenance, file=out)
            print("Temperature (K)", self.params.temperature_k, file=out)
            print("Exchange volume (A^3)", self.volume, file=out)
            if not self.params.equilibration_steps:
                print("Warning: no equilibration discarded", file=out)
            for name, record in doc["components"].items():
                print(name, record, file=out)
            print("Total mean energy (eV)", doc["mean_energy_ev"], file=out)
            for name in ("adsorption", "widom", "exchanges"):
                if doc[name]:
                    print(name, doc[name], file=out)
        with open(f"{prefix}_moves.dat", "w") as out:
            print("# operation attempts accepted null acceptance rejected wall", file=out)
            for key, trials in sorted(self.moves.items()):
                if key.endswith(".trials"):
                    k = key[:-7]
                    accepted = self.moves.get(k+".accepted", 0)
                    print(k, trials, accepted, self.moves.get(k+".null", 0),
                          accepted/trials,
                          trials-accepted-self.moves.get(k+".null", 0),
                          self.moves.get(k+".wall", 0), file=out)
        if self.params.auto_plot:
            self.plot()

    @classmethod
    def isotherm(cls, results, params):
        """Keep the last state accessible and all per-point summaries on disk."""
        result = results[-1]
        result.scan = [r.summary() for r in results]
        # A common log-activity shift couples to total guest count.
        # d<N_i>/d ln f = sum_j cov(N_i, N_j). Repeated points diagnose
        # path dependence but correlated warm starts are not replicas.
        grid = params.pressures or params.activity_factors
        label = ("Pressure ("+params.pressure_unit+")"
                 if params.pressures else "Activity factor")
        seen = {}
        for f, point in zip(grid, result.scan):
            response = np.sum(point["covariance"], axis=1)
            point["response"] = dict(zip(result.species, response))
            point["response_variable"] = "common_log_activity"
            point["scan_restart"] = params.scan_restart
            if f in seen:
                point["return_minus_first"] = {
                    k: v["mean"]-seen[f][k]["mean"]
                    for k, v in point["components"].items()
                }
            else:
                seen[f] = point["components"]
        rows = [[f]+[r["components"][s]["mean"] for s in result.species]
                for f, r in zip(grid, result.scan)]
        prefix = params.output_prefix
        errors = [[pt["components"][s]["standard_error"] for s in result.species]
                  for pt in result.scan]
        labels = " ".join(f"se_{s}" for s in result.species)
        np.savetxt(f"{prefix}_isotherm.dat",
                   np.column_stack([rows, np.asarray(errors, dtype=float)]),
                   header=(label.replace(" ", "_") if params.pressures else "activity_factor")
                   +" "+" ".join(result.species)+" "+labels)
        report = dict(factors=params.activity_factors, points=result.scan)
        if params.pressures:
            report.update(pressures=grid, unit=params.pressure_unit)
        if params.calculate_loading:
            first, last = result.scan[0], result.scan[-1]
            if "mmol_g" in first["adsorption"]:
                report["last_minus_first_mmol_g"] = {
                    k: last["adsorption"]["mmol_g"][k]-first["adsorption"]["mmol_g"][k]
                    for k in result.species
                }
        atomic_dump_json(report, f"{prefix}_isotherm.json")
        for key, ylabel in (("mmol_g", "Absolute loading (mmol/g)"),
                            ("qst_kj_mol", "Isosteric heat (kJ/mol)"),
                            ("selectivity", "Selectivity")):
            keys = sorted({k for pt in result.scan for k in pt["adsorption"].get(key, {})})
            if not keys:
                continue
            values = np.array([[x]+[pt["adsorption"].get(key, {}).get(k)
                                     for k in keys] for x, pt in zip(grid, result.scan)],
                              dtype=float)
            np.savetxt(f"{prefix}_{key}.dat", values, header=label+" "+" ".join(keys))
            if params.auto_plot and np.isfinite(values[:, 1:]).any():
                result._plot(values, label, ylabel, keys, f"{prefix}_{key}.pdf")
        if params.auto_plot:
            result._plot(np.array(rows), label, "Mean guest count",
                         result.species, f"{prefix}_isotherm.pdf")
        return result

    @staticmethod
    def _plot(data, xlabel, ylabel, names, filename):
        import matplotlib.pyplot as plt
        from canvas.io.plot_runtime import save_plot

        fig, ax = plt.subplots()
        try:
            for name, y in zip(names, data[:, 1:].T):
                ax.plot(data[:, 0], y, label=name,
                        marker="o" if len(data) == 1 else None)
            ax.set(xlabel=xlabel, ylabel=ylabel)
            ax.legend()
            return save_plot(fig, filename)
        finally:
            plt.close(fig)

    def plot(self):
        prefix = self.params.output_prefix
        keys = sorted(k[:-7] for k in self.moves if k.endswith(".trials"))
        rates = [self.moves.get(k+".accepted", 0)/self.moves[k+".trials"]
                 for k in keys]
        import matplotlib.pyplot as plt
        from canvas.io.plot_runtime import save_plot

        fig, ax = plt.subplots(layout="constrained")
        try:
            ax.barh(keys, rates)
            ax.set(xlim=(0, 1), xlabel="Acceptance fraction")
            acceptance = save_plot(fig, f"{prefix}_acceptance.pdf")
        finally:
            plt.close(fig)
        return [
            acceptance,
            self._plot(self.samples[:, [0, 1]], "Attempt", "Total energy (eV)",
                       ["Energy"], f"{prefix}_energy.pdf"),
            self._plot(self.samples[:, [0]+list(range(2, self.samples.shape[1]))],
                       "Attempt", "Guest count", self.species, f"{prefix}_count.pdf"),
            self._plot(np.loadtxt(f"{prefix}_histogram.dat", ndmin=2), "Guest count",
                       "Probability", self.species, f"{prefix}_histogram.pdf"),
        ]
