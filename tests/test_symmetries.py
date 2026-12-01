import jax.numpy as jnp
import networkx as nx

from quantum_control_grapes.symmetries import (
    apply_permutation_to_int,
    build_trivial_orbit_basis,
    canonical_representative,
    graph_automorphisms,
)


def test_apply_permutation_to_int_identity():
    x = jnp.uint32(0b1010)
    permutation = jnp.array([0, 1, 2, 3], dtype=jnp.int32)

    y = apply_permutation_to_int(x, permutation, n_sites=4)

    assert int(y) == 0b1010


def test_apply_permutation_to_int_swaps_sites():
    # x = 0b0001 means that only site 0 is occupied.
    x = jnp.uint32(0b0001)

    # Move the bit at site 0 to site 1, and the bit at site 1 to site 0.
    permutation = jnp.array([1, 0, 2, 3], dtype=jnp.int32)

    y = apply_permutation_to_int(x, permutation, n_sites=4)

    assert int(y) == 0b0010


def test_canonical_representative_is_minimum_orbit_image():
    x = jnp.uint32(0b1000)

    permutations = jnp.array(
        [
            [0, 1, 2, 3],  # identity: 0b1000
            [3, 2, 1, 0],  # reflection: 0b0001
        ],
        dtype=jnp.int32,
    )

    representative = canonical_representative(x, permutations, n_sites=4)

    assert int(representative) == 0b0001


def test_square_graph_has_eight_automorphisms():
    graph = nx.Graph()
    graph.add_edges_from(
        [
            (0, 1),
            (1, 3),
            (3, 2),
            (2, 0),
        ],
    )

    permutations = graph_automorphisms(graph)

    assert permutations.shape == (8, 4)


def test_build_trivial_orbit_basis_two_site_swap():
    permutations = jnp.array(
        [
            [0, 1],  # identity
            [1, 0],  # site swap
        ],
        dtype=jnp.int32,
    )

    heads, head_of_x, orbit_size_by_head, sizes_heads, denom = (
        build_trivial_orbit_basis(permutations, n_sites=2)
    )

    expected_heads = jnp.array([0b00, 0b01, 0b11], dtype=jnp.uint32)
    expected_head_of_x = jnp.array(
        [
            0b00,  # 00 -> 00
            0b01,  # 01 -> 01
            0b01,  # 10 -> 01
            0b11,  # 11 -> 11
        ],
        dtype=jnp.uint32,
    )
    expected_sizes_heads = jnp.array([1.0, 2.0, 1.0], dtype=jnp.float32)

    assert jnp.array_equal(heads, expected_heads)
    assert jnp.array_equal(head_of_x, expected_head_of_x)
    assert orbit_size_by_head[0b00] == 1
    assert orbit_size_by_head[0b01] == 2
    assert orbit_size_by_head[0b11] == 1
    assert jnp.allclose(sizes_heads, expected_sizes_heads)
    assert denom.shape == (3, 3)
