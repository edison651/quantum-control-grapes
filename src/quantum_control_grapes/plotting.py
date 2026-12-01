"""Plotting helpers for pulse schedules."""

from __future__ import annotations

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from jax import Array
from matplotlib.axes import Axes

CMAP = plt.cm.Spectral


def plot_pulses(
    params: dict[str, Array],
    energy_scale: float | None = None,
    ax: plt.Axes | None = None,
) -> tuple[plt.Figure, plt.Axes]:
    """Plot piecewise-constant detuning and Rabi-frequency controls."""
    delta = params["delta"]
    omega = params["sqrt_omega"] ** 2

    times = jnp.concatenate([jnp.array([0.0]), jnp.cumsum(params["sqrt_time"] ** 2)])

    delta_step = jnp.append(delta, delta[-1])
    omega_step = jnp.append(omega, omega[-1])

    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 2))
    else:
        fig = ax.figure

    ax.step(times, delta_step, where="post", color=CMAP(1.0))
    ax.step(times, omega_step, where="post", color=CMAP(0.7))

    ax.fill_between(
        times,
        delta_step,
        step="post",
        color=CMAP(1.0),
        alpha=0.5,
        label=r"$\Delta$",
    )
    ax.fill_between(
        times,
        omega_step,
        step="post",
        color=CMAP(0.7),
        alpha=0.5,
        label=r"$\Omega$",
    )

    ax.set_xlabel(r"$Jt$", fontsize=10)
    ax.set_ylabel("Normalized", fontsize=10)
    ax.tick_params(axis="both", labelsize=10)
    ax.legend(fontsize=10)
    ax.set_xlim(float(times.min()), float(times.max()))

    if energy_scale is not None:
        secax_x = ax.secondary_xaxis(
            "top",
            functions=(
                lambda x: x / (energy_scale / 1e3),
                lambda x: x * (energy_scale / 1e3),
            ),
        )
        secax_x.set_xlabel(r"Time [ns]")

        secax_y = ax.secondary_yaxis(
            "right",
            functions=(
                lambda y: y * energy_scale,
                lambda y: y / energy_scale,
            ),
        )
        secax_y.set_ylabel(r"rad/$\mu$s")

    return fig, ax


def plot_lattice(
    coords: Array,
    sites_a: Array | None = None,
    ax: Axes | None = None,
    show: bool = True,
) -> tuple[plt.Figure, Axes]:
    """Plot a two-dimensional atom array.

    Parameters
    ----------
    coords:
        Atom coordinates with shape ``(n_sites, 2)``.
    sites_a:
        Optional indices of sites to highlight, for example one side of a
        bipartition. These sites are shown in red.
    ax:
        Optional Matplotlib axis. If ``None``, a new figure and axis are created.
    show:
        Whether to call ``plt.show()``.

    Returns
    -------
    fig, ax:
        Matplotlib figure and axis containing the plot.
    """
    coords_np = np.asarray(coords)

    if coords_np.ndim != 2 or coords_np.shape[1] != 2:
        raise ValueError(f"coords must have shape (n_sites, 2), got {coords_np.shape}.")

    if ax is None:
        fig, ax = plt.subplots(figsize=(3, 3))
    else:
        fig = ax.figure

    x = coords_np[:, 0]
    y = coords_np[:, 1]

    colors = np.full(len(coords_np), "C0", dtype=object)

    if sites_a is not None:
        sites_a = np.asarray(sites_a, dtype=int)
        colors[sites_a] = "red"

    ax.scatter(
        x,
        y,
        s=250,
        c=colors,
        edgecolors="black",
        zorder=1,
    )

    for site, (xi, yi) in enumerate(coords_np):
        ax.text(
            xi,
            yi,
            str(site),
            fontsize=10,
            ha="center",
            va="center",
            color="white",
            zorder=2,
        )

    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])

    if show:
        fig.tight_layout()
        plt.show()

    return fig, ax
