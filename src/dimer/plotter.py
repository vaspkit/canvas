"""Render final saddle-search residuals, including unconverged starts."""


def plot_searches(rows, prefix):
    """Keep one final force norm per start in input order."""
    import matplotlib.pyplot as plt

    from canvas.io.plot_runtime import save_plot

    fig, ax = plt.subplots(layout="constrained")
    try:
        ax.plot(range(1, len(rows)+1), [r["force_eV_A"] for r in rows], "o")
        ax.set(xlabel="Search index", ylabel="Maximum force (eV/Å)")
        return save_plot(fig, f"{prefix}_forces.pdf")
    finally:
        plt.close(fig)
