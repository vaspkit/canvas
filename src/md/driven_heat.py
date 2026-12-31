"""Fixed-cell driven heat transport. No electrical or magnetic fields."""

import numpy as np
from canvas.potentials import check_potential
from scipy.constants import elementary_charge

from .base import copy_md_structure
from .field_analysis import interface_windows
from .heat_spectrum import heat_spectrum
from .initialization import thermalize_velocities
from .nvt import BussiNVT
from .thermal_protocols import dual_bath


def heat_drive(energy, virial, velocity, mass, field):
    """Return forces (eV/Å) conjugate to extensive current (eV Å/fs).

    For COM-frame velocities v[N,3] in Å/fs and internal mass m[N,1],
    A_i = (U_i + m_i |v_i|²/2) I + W_i. The force is A_i.T F_e
    minus the mass-weighted mean acceleration term. Then sum_i f_i.v_i
    equals F_e.J even for unequal masses and nonsymmetric virials.
    """
    total = energy + 0.5 * mass[:, 0] * (velocity**2).sum(axis=1)
    current = total @ velocity + np.einsum("iab,ib->a", virial, velocity)
    force = total[:, None] * field + np.einsum("iab,a->ib", virial, field)
    return force - mass / mass.sum() * force.sum(axis=0), current


class _DrivenBussi(BussiNVT):
    """Split the velocity-dependent drive around the ordinary NVT step."""

    def _kick(self, sites, field):
        initial = self.velocities
        trial = initial
        for _ in range(20):
            force, _ = heat_drive(*sites, (initial + trial) / 2, self.masses, field)
            updated = initial + 0.5 * self.dt * force / self.masses
            if np.max(abs(updated - trial)) < 1e-14:
                self.velocities = updated
                return
            trial = updated
        raise RuntimeError("HNEMD midpoint did not converge. Reduce dt or drive.")

    def driven(self, field, steps):
        site_terms = getattr(
            self.potential, "atomic_heat_terms", self.potential.atomic_energy_virial
        )
        sites = site_terms(self.structure)
        for _ in range(steps):
            self._kick(sites, field)
            self.run(1)
            sites = site_terms(self.structure)
            self._kick(sites, field)
            _, current = heat_drive(*sites, self.velocities, self.masses, field)
            yield np.r_[current * 1000, self.get_temperature()], sites[1]


def hnemd(structure, potential, p):
    """Paired positive and negative drives with matched thermostat noise.

    Report the directional response only. A linearity screen on block
    errors is not a thermodynamic-limit or independent-replica estimate.
    """
    check_potential(potential, structure, heat=True)
    if not all(structure.pbc) or len(set(structure.elements)) != 1:
        raise ValueError("HNEMD requires a 3D one-component solid")
    u = np.array(p["heat_direction"], float)
    u /= np.linalg.norm(u)
    temp = p["temperature_k"]
    seed = p["sampling_seed"]
    cell = copy_md_structure(structure, structure.pbc)
    thermalize_velocities(cell, temp, seed=seed)
    rows = []
    tau = 1 / p["friction_per_fs"]
    for f in p["heat_drives_per_a"]:
        traces, spectra = [], []
        for sign in (1, -1):
            md = _DrivenBussi(
                copy_md_structure(cell),
                potential,
                p["timestep_fs"],
                temp,
                tau,
                seed=seed + 1,
            )
            md.run(0)
            samples = md.driven(
                sign * f * u, p["equilibration_steps"] + p["sampling_steps"]
            )
            trace, velocities, virials = [], [], []
            for step, (row, virial) in enumerate(samples):
                if step < p["equilibration_steps"]:
                    continue
                trace.append(row)
                if p["heat_spectral"]:
                    velocities.append(md.velocities * 1e5)
                    virials.append(virial)
            traces.append(trace)
            if p["heat_spectral"]:
                spectra.append(
                    heat_spectrum(
                        velocities,
                        virials,
                        p["timestep_fs"],
                        drive_per_a=sign * f * u,
                        temperature_k=temp,
                        volume_a3=cell.volume,
                    )
                )
        traces = np.asarray(traces)
        # eV Å/ps divided by K Å³ Å^-1 converts to W/(m K) via e * 10^22.
        currents = traces[:, :, :3] @ u
        k = (
            (currents[0] - currents[1])
            * 0.5
            * elementary_charge
            * 1e22
            / (cell.volume * temp * f)
        )
        means = np.array([block.mean() for block in np.array_split(k, 4)])
        se = means.std(ddof=1) / 2
        measured = traces[:, :, 3].mean(axis=1)
        ok = (
            k.mean() > 2 * se
            and np.all(abs(measured / temp - 1) <= 0.05)
            and currents[0].mean() > 0 > currents[1].mean()
        )
        rows.append(
            dict(
                drive_per_a=f,
                temperature_k=measured,
                signs=[1, -1],
                current_ev_a_ps=traces[:, :, :3],
                paired_w_m_k=k.mean(),
                block_means_w_m_k=means,
                block_se_w_m_k=se,
                screened=bool(ok),
            )
        )
        if spectra:
            rows[-1]["spectra_by_sign"] = spectra
            rows[-1]["paired_interaction_w_m_k_thz"] = np.mean(
                [s["interaction_w_m_k_thz"] for s in spectra], axis=0
            )
    estimates = np.array([row["paired_w_m_k"] for row in rows])
    linear = (
        len(rows) > 1
        and all(row["screened"] for row in rows)
        and np.ptp(estimates) <= 0.1 * estimates.mean()
    )
    return dict(
        direction=u,
        volume_a3=cell.volume,
        thermostat_time_fs=tau,
        status="linear_candidate" if linear else "unresolved",
        runs=rows,
    )


def _bath_run(structure, potential, p):
    """Fixed material layers with one hot-to-cold fit path and two OU baths."""
    cell = copy_md_structure(structure, structure.pbc)
    thermalize_velocities(cell, p["temperature_k"], seed=p["sampling_seed"])
    burn = p["equilibration_steps"]
    labels = p["heat_layers"]
    groups = [p["hot_atoms"], p["cold_atoms"], *labels]
    atoms = [j for group in groups for j in group]
    if (
        not all(groups)
        or len(set(atoms)) != len(atoms)
        or any(type(i) is not int or not 0 <= i < len(cell) for i in atoms)
    ):
        raise ValueError("Use disjoint nonempty zero-based layers and bath atoms")
    record = dual_bath(
        cell,
        potential,
        *groups[:2],
        p["bath_temperatures_k"],
        burn + p["sampling_steps"],
        p["timestep_fs"],
        p["friction_per_fs"],
        p["sampling_seed"] + 1,
        layers=labels,
    )
    record.pop("final_structure")
    data = {name: values[burn:] for name, values in record.items()}
    for key in ("time_fs", "heat_ev", "energy_ev", "balance_error_ev"):
        data[key] = data[key] - data[key][0]
    args = (
        p["layer_depths_a"],
        p["interface_a"],
        p["fit_windows_a"],
        p["area_a2"],
        p["heat_paths"],
        p["heat_tolerance"],
    )

    def fit(ids):
        return interface_windows(
            data["time_fs"][ids],
            data["heat_ev"][ids],
            args[0],
            data["layer_temperatures_k"][ids],
            *args[1:],
        )

    analysis = fit(slice(None))
    blocks = [fit(ids) for ids in np.array_split(np.arange(len(data["time_fs"])), 4)]
    scale = np.max(abs(data["heat_ev"]))
    balance = scale > 0 and max(abs(data["balance_error_ev"])) <= (
        p["heat_tolerance"] * scale
    )
    for i, row in enumerate(analysis["fits"]):
        g = [b["fits"][i]["conductance_w_m2_k"] for b in blocks]
        row["block_flux_w_m2"] = [b["fits"][i]["heat_flux_w_m2"] for b in blocks]
        row["block_se_w_m2_k"] = np.std(g, ddof=1) / 2 if all(g) else None
    ok = (
        balance
        and analysis["consistent"]
        and all(row["block_se_w_m2_k"] is not None for row in analysis["fits"])
    )
    return dict(
        data,
        analysis=analysis,
        energy_balance_ok=balance,
        geometry={
            k: p[k]
            for k in (
                "area_a2",
                "heat_paths",
                "interface_a",
                "layer_depths_a",
                "fit_windows_a",
                "heat_layers",
                "hot_atoms",
                "cold_atoms",
                "bath_temperatures_k",
            )
        },
        status="candidate" if ok else "unresolved",
    )


def _rectification(forward, reverse):
    """Report |J_forward|/|J_reverse| - 1 with paired delete-block error.

    Do not interpret a ratio unless *both* heat ledgers, fit windows and
    four paired blocks resolve steady transport under equal bias magnitudes.
    """
    if not all(r["status"] == "candidate" for r in (forward, reverse)):
        return dict(status="unresolved", ratio=None, block_se=None)
    a, b = [r["analysis"]["fits"][0] for r in (forward, reverse)]
    x, y = [np.asarray(r["block_flux_w_m2"]) for r in (a, b)]
    omit = (x.sum() - x) / (y.sum() - y) - 1
    return dict(
        status="candidate",
        ratio=a["heat_flux_w_m2"] / b["heat_flux_w_m2"] - 1,
        block_se=np.sqrt(0.75 * np.sum((omit - omit.mean()) ** 2)),
    )


def nemd(structure, potential, p):
    """Keep the forward output and optionally exchange the two bath groups.

    Reverse both the order and the depth coordinate about the interface so
    both estimates use exactly the same physical layers and fit windows.
    """
    result = _bath_run(structure, potential, p)
    if p["heat_reverse"]:
        mid = p["interface_a"]
        reverse = dict(
            p,
            hot_atoms=p["cold_atoms"],
            cold_atoms=p["hot_atoms"],
            heat_layers=p["heat_layers"][::-1],
            layer_depths_a=[2 * mid - z for z in p["layer_depths_a"][::-1]],
            fit_windows_a=[
                [2 * mid - z for z in row[::-1]] for row in p["fit_windows_a"]
            ],
        )
        other = _bath_run(structure, potential, reverse)
        result["rectification"] = _rectification(result, other)
        result["reverse"] = other
    return result
