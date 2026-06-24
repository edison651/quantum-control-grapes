import jax.numpy as jnp
import matplotlib.pyplot as plt

from quantum_control_grapes.plotting import plot_lattice


def test_plot_lattice_returns_figure_and_axis_without_showing():
    coords = jnp.array([[0.0, 0.0], [1.0, 0.0]])

    fig, ax = plot_lattice(coords, show=False)

    assert fig is ax.figure
    plt.close(fig)


def test_plot_lattice_with_sites_a_does_not_error():
    coords = jnp.array([[0.0, 0.0], [1.0, 0.0], [0.5, 1.0]])

    fig, ax = plot_lattice(coords, sites_a=jnp.array([0, 2]), show=False)

    assert fig is ax.figure
    plt.close(fig)
