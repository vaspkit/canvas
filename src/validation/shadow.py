"""Population uncertainty and redundancy of a committee at a single geometry."""

from concurrent.futures import ThreadPoolExecutor

import numpy as np

from canvas.potentials.ensemble import force_disagreement


def assess(members, cell, stress, workers):
    """One independent call per member. Never substitute mean forces in the driver."""

    def evaluate(model):
        return model.compute(cell.copy(), compute_forces=True, compute_stress=stress)

    if workers > 1:
        with ThreadPoolExecutor(max_workers=min(workers, len(members))) as pool:
            rows = list(pool.map(evaluate, members))
    else:
        rows = list(map(evaluate, members))
    energy, forces, tensors = zip(*rows)
    if not np.isfinite(energy).all():
        raise ValueError("Nonfinite shadow energy")
    f = np.stack(forces)
    if f.shape != (len(rows), len(cell), 3) or not np.isfinite(f).all():
        raise ValueError("Finite committee forces (M,N,3) required")
    result = dict(
        energy_std_eV_atom=float(np.std(energy) / len(cell)),
        force_std_eV_A=force_disagreement(f).tolist(),
    )
    # Participation ratio of singular-value powers of centered M x 3N
    # forces. Rank <= M-1. A zero spectrum carries no diversity evidence.
    x = (f - f.mean(0)).reshape(len(rows), -1)
    lam = np.linalg.eigvalsh(x @ x.T)
    result["effective_rank"] = (
        float(lam.sum() ** 2 / (lam @ lam)) if lam.sum() > 0 else 0.0
    )
    if stress:
        s = np.asarray(tensors, float)
        if s.shape != (len(rows), 3, 3) or not np.isfinite(s).all():
            raise ValueError("Full finite Cartesian stresses required")
        # Tension positive in eV/Å³. Take trace BEFORE std to preserve covariance.
        p = -np.trace(s, axis1=1, axis2=2) / 3
        result.update(
            stress_std_eV_A3=np.std(s, axis=0).tolist(),
            pressure_std_eV_A3=float(np.std(p)),
            shear_std_eV_A3=float(np.std(s[:, [1, 0, 0], [2, 2, 1]], axis=0).max()),
        )
    return result


def trend(state, distance, window):
    """Change between two adjacent nonoverlapping means, in descriptor units."""
    history = state.setdefault("distances", [])
    history.append(distance)
    del history[: -2 * window]
    if len(history) < 2 * window:
        return None
    return float(np.mean(history[window:]) - np.mean(history[:window]))


def render(events, folder):
    """Preserve all individual events. Each diagnostic has a separate PDF."""
    import matplotlib.pyplot as plt

    for quantity in ("ratio", "site", "triggers"):
        fig, ax = plt.subplots()
        try:
            for index in sorted({e["context"].get("image_index", 0) for e in events}):
                points = [
                    (
                        e["step"],
                        (
                            len(e["triggers"])
                            if quantity == "triggers"
                            else e.get(quantity)
                        ),
                    )
                    for e in events
                    if e["context"].get("image_index", 0) == index
                ]
                observed = [p for p in points if p[1] is not None]
                if observed:
                    ax.plot(*zip(*observed), ".-", label=str(index))
            if ax.lines:
                ax.set(
                    xlabel="Step or evaluation",
                    ylabel=dict(
                        ratio="Risk / limit",
                        site="Site index",
                        triggers="Triggered limits (count)",
                    )[quantity],
                )
                if len(ax.lines) > 1:
                    ax.legend(title="Image")
                fig.savefig(folder / f"online_{quantity}.pdf", bbox_inches="tight")
        finally:
            plt.close(fig)
