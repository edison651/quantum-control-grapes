import jax.numpy as jnp
from quantum_control_grapes.lattice import lattice_coords_2d
from quantum_control_grapes.lattice import edges_by_distance


def test_lattice_coords_2d_values_and_shape():
    a1 = jnp.array([1.0, 0.0])
    a2 = jnp.array([0.0, 1.0])
    basis = jnp.array(
        [
            [0.0, 0.0],
            [0.5, 0.0],
        ],
    )

    coords = lattice_coords_2d(a1, a2, basis, l1=1, l2=2)

    expected = jnp.array(
        [
            [0.0, 0.0],
            [0.5, 0.0],
            [0.0, 1.0],
            [0.5, 1.0],
        ],
    )

    assert coords.shape == (4, 2)
    assert jnp.allclose(coords, expected)


def test_edges_by_distance_square_lattice_nearest_neighbors():
    coords = jnp.array(
        [
            [0.0, 0.0],
            [0.0, 1.0],
            [1.0, 0.0],
            [1.0, 1.0],
        ],
    )

    u, v = edges_by_distance(coords, neigh=1)

    edges = set(zip(map(int, u), map(int, v)))

    assert edges == {
        (0, 1),
        (0, 2),
        (1, 3),
        (2, 3),
    }
