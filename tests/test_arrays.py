import pytest
import jax.numpy as jnp
import matplotlib.pyplot as plt

from quantum_control_grapes import AtomArray2D, TrivialOrbitBasis, ReducedOperators


def test_atom_array_validates_coordinate_shape():
    with pytest.raises(ValueError, match="coords must have shape"):
        AtomArray2D.from_coords(jnp.array([0.0, 1.0]))


def test_square_constructor_and_edges_match_existing_lattice_convention():
    array = AtomArray2D.square(2, 2)

    expected = jnp.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
        ],
    )
    u, v = array.edges_by_distance()
    edges = set(zip(map(int, u), map(int, v)))

    assert array.n_sites == 4
    assert jnp.allclose(array.coords, expected)
    assert edges == {(0, 1), (0, 2), (1, 3), (2, 3)}


def test_triangular_constructor_returns_expected_shape_and_spacing():
    spacing = 1.5
    array = AtomArray2D.triangular(2, 3, spacing=spacing)

    assert array.coords.shape == (6, 2)
    assert jnp.allclose(array.nn_distance, spacing)
    assert array.hilbert_space_size == 2**array.n_sites


def test_automorphisms_and_trivial_orbit_basis_wrap_existing_functions():
    array = AtomArray2D.square(2, 2)

    permutations = array.automorphisms()
    orbit_basis = array.trivial_orbit_basis()

    assert permutations.shape == (8, 4)
    assert isinstance(orbit_basis, TrivialOrbitBasis)
    assert orbit_basis.heads.shape == orbit_basis.sizes.shape
    assert orbit_basis.head_of_x.shape == (1 << array.n_sites,)
    assert orbit_basis.orbit_size_by_head.shape == (1 << array.n_sites,)
    assert orbit_basis.denom.shape == (
        orbit_basis.heads.shape[0],
        orbit_basis.heads.shape[0],
    )


def test_two_site_ring_trivial_orbit_basis_sizes():
    array = AtomArray2D.from_coords(jnp.array([[0.0, 0.0], [1.0, 0.0]]))
    orbit_basis = array.trivial_orbit_basis()

    assert isinstance(orbit_basis, TrivialOrbitBasis)
    assert orbit_basis.full_size == 4
    assert orbit_basis.size == 3


def test_project_reduced_to_full_uses_existing_basis_expansion():
    array = AtomArray2D.from_coords(jnp.array([[0.0, 0.0], [1.0, 0.0]]))
    orbit_basis = array.trivial_orbit_basis()
    reduced_state = jnp.array([0.0, 1.0, 0.0], dtype=jnp.complex64)

    full_state = orbit_basis.project_reduced_to_full(reduced_state)

    expected = jnp.array([0.0, 1 / jnp.sqrt(2.0), 1 / jnp.sqrt(2.0), 0.0])
    assert jnp.allclose(jnp.linalg.norm(full_state), 1.0)
    assert jnp.allclose(full_state.real, expected)


def test_atom_array_ring_has_correct_nearest_neighbor_distance():
    nn_distance = 1.0
    array = AtomArray2D.ring(n_sites=8, nn_distance=nn_distance)

    coords = array.coords

    distances = jnp.linalg.norm(
        jnp.roll(coords, shift=-1, axis=0) - coords,
        axis=1,
    )

    assert jnp.allclose(distances, nn_distance)
    assert jnp.allclose(array.nn_distance, nn_distance)


def test_atom_array_plot_returns_figure_and_axis_without_showing():
    array = AtomArray2D.square(1, 2)

    fig, ax = array.plot(show=False)

    assert fig is ax.figure
    plt.close(fig)


def test_ring_reduced_hilbert_space_size_is_smaller_than_full_size():
    array = AtomArray2D.ring(n_sites=4, nn_distance=1.0)

    reduced_size = array.reduced_hilbert_space_size()

    assert reduced_size <= array.hilbert_space_size
    assert reduced_size > 0


def test_reduced_operators_two_site_ring_shapes():
    array = AtomArray2D.ring(n_sites=3, nn_distance=1.0)
    basis = array.trivial_orbit_basis()

    ops = ReducedOperators.from_basis(basis, n_sites=array.n_sites)

    assert ops.dim == 4
    assert ops.x.shape == (4, 4)
    assert ops.y.shape == (4, 4)
    assert ops.z.shape == (4, 4)
    assert ops.number.shape == (4, 4)


def test_reduced_operators_are_hermitian():
    array = AtomArray2D.ring(n_sites=3, nn_distance=1.0)
    basis = array.trivial_orbit_basis()

    ops = ReducedOperators.from_basis(basis, n_sites=array.n_sites)

    assert jnp.allclose(ops.x, ops.x.conj().T)
    assert jnp.allclose(ops.y, ops.y.conj().T)
    assert jnp.allclose(ops.z, ops.z.conj().T)
    assert jnp.allclose(ops.number, ops.number.conj().T)
