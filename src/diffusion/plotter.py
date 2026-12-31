"""Plot displacement moments at their true lag times."""


def plot_transport(data, prefix):
    """Compare single-particle and collective traces in Å² per particle."""
    import matplotlib.pyplot as plt
    import numpy as np

    from canvas.io.plot_runtime import save_plot

    fig, ax = plt.subplots(layout="constrained")
    try:
        for kind in ("tracer", "collective"):
            trace = np.trace(data[kind+"_A2"], axis1=1, axis2=2)
            ax.plot(data["lags_s"], trace, label=kind)
        ax.set(xlabel="Lag (s)", ylabel="Mean squared displacement (Å²)")
        ax.legend()
        return save_plot(fig, f"{prefix}_msd.pdf")
    finally:
        plt.close(fig)


def plot_network(data, prefix, *, axes=(0, 1), settings=None):
    """Project unwrapped bonds onto two Cartesian axes including periodic images."""
    import matplotlib.pyplot as plt
    import numpy as np

    from canvas.io.plot_config import load_plot_config
    from canvas.io.plot_runtime import save_plot

    if len(axes) != 2 or len(set(axes)) != 2 or not set(axes) <= {0, 1, 2}:
        raise ValueError("Use two distinct Cartesian axes")
    sites = np.asarray(data["sites"]) @ data["lattice_A"]
    fig, ax = plt.subplots(layout="constrained")
    try:
        for edge in data.get("edges", data.get("paths", [])):
            start = sites[edge.get("initial_site", edge.get("start"))-1]
            pair = np.stack([start, start+edge["displacement_A"]])
            ax.plot(*pair[:, axes].T, "o-")
        ax.set(xlabel="xyz"[axes[0]]+" (Å)", ylabel="xyz"[axes[1]]+" (Å)",
               aspect="equal")
        return save_plot(fig, f"{prefix}_network.pdf",
                         plot_config=load_plot_config(settings) if settings else None)
    finally:
        plt.close(fig)


def plot_tensors(data, prefix, *, settings=None):
    """Show all six Cartesian components, including signed off-diagonal entries."""
    import matplotlib.pyplot as plt
    import numpy as np

    from canvas.io.plot_config import load_plot_config
    from canvas.io.plot_runtime import save_plot

    labels = ["xx", "yy", "zz", "yz", "xz", "xy"]
    paths = []
    for name, unit, fields in (
        ("diffusion", "Diffusion (m²/s)", ("tracer_m2_s", "collective_m2_s")),
        ("sheet", "Sheet conductance (S)",
         ("nernst_einstein_sheet_S", "einstein_sheet_S")),
        ("conductivity", "Conductivity (S/m)", ("nernst_einstein_S_m", "einstein_S_m")),
    ):
        if not all(k in data for k in fields):
            continue
        fig, ax = plt.subplots(layout="constrained")
        try:
            for key in fields:
                matrix = np.asarray(data[key])
                values = matrix[[0, 1, 2, 1, 0, 0], [0, 1, 2, 2, 2, 1]]
                ax.plot(range(6), values, "o", label=key.rsplit("_", 2)[0])
            ax.set_xticks(range(6), labels)
            ax.set(xlabel="Component", ylabel=unit)
            ax.legend()
            paths.append(save_plot(fig, f"{prefix}_{name}.pdf",
                                   plot_config=load_plot_config(settings)
                                   if settings else None))
        finally:
            plt.close(fig)
    return paths


def plot_arrhenius(temperatures, values, prefix, *, errors=None, power=0, settings=None):
    """Plot log numerical values in the same units as the regression input."""
    import matplotlib.pyplot as plt
    import numpy as np

    from canvas.constants import KB_EV_PER_KELVIN
    from canvas.io.plot_config import load_plot_config
    from canvas.io.plot_runtime import save_plot

    from .transport import arrhenius

    fit = arrhenius(temperatures, values, errors, power)
    x = 1/(KB_EV_PER_KELVIN*np.asarray(temperatures))
    fig, ax = plt.subplots(layout="constrained")
    try:
        ax.plot(x, np.log(values)+power*np.log(temperatures), "o", label="Samples")
        ends = np.array([min(x), max(x)])
        ax.plot(ends, np.log(fit["prefactor"])-fit["activation_eV"]*ends, label="Fit")
        ax.set(xlabel="1/(kBT) (eV⁻¹)", ylabel=f"ln(y T^{power})")
        ax.legend()
        return save_plot(fig, f"{prefix}_arrhenius.pdf",
                         plot_config=load_plot_config(settings) if settings else None)
    finally:
        plt.close(fig)
