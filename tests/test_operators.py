import jax.numpy as jnp

from quantum_control_grapes import AtomArray2D, ReducedOperators
from quantum_control_grapes.operators import (
    collective_operator,
    reduce_operator_from_action,
    single_site_action,
)
from quantum_control_grapes.symmetries import build_trivial_orbit_basis


def test_single_site_action_preserves_projector_n_convention():
    xs = jnp.array([0b0, 0b1], dtype=jnp.uint32)

    ys, amp = single_site_action(xs, 0, "n")

    assert jnp.array_equal(ys, xs)
    assert jnp.allclose(amp, jnp.array([1.0, 0.0], dtype=jnp.complex64))


def test_reduced_identity_operator_is_identity():
    permutations = jnp.array([[0, 1], [1, 0]], dtype=jnp.int32)
    heads, head_of_x, _, _, denom = build_trivial_orbit_basis(permutations, n_sites=2)
    xs = jnp.arange(4, dtype=jnp.uint32)
    ys, amp = single_site_action(xs, 0, "I")

    identity = reduce_operator_from_action(heads, head_of_x, denom, ys, amp)

    assert jnp.allclose(identity, jnp.eye(3, dtype=jnp.complex64))


def test_collective_z_operator_is_hermitian():
    permutations = jnp.array([[0, 1], [1, 0]], dtype=jnp.int32)
    heads, head_of_x, _, _, denom = build_trivial_orbit_basis(permutations, n_sites=2)

    operator = collective_operator(2, "Z", heads, head_of_x, denom)

    assert jnp.allclose(operator, operator.conj().T)


def test_reduced_operators_from_basis_shapes_and_hermiticity():
    array = AtomArray2D.ring(n_sites=3)
    basis = array.trivial_orbit_basis()

    ops = ReducedOperators.from_basis(basis, n_sites=array.n_sites)

    assert ops.dim == basis.size
    for operator in (ops.x, ops.y, ops.z, ops.number):
        assert operator.shape == (basis.size, basis.size)
        assert jnp.allclose(operator, operator.conj().T)


def test_reduced_operators_one_site_and_two_site_shapes():
    array = AtomArray2D.ring(n_sites=3)
    ops = array.reduced_operators()

    one_site = ops.one_site(0, "X")
    two_site = ops.two_site(0, "Z", 1, "Z")

    assert one_site.shape == (ops.dim, ops.dim)
    assert two_site.shape == (ops.dim, ops.dim)


def test_reduced_operators_collective_x_and_z_are_site_sums():
    array = AtomArray2D.ring(n_sites=3)
    ops = array.reduced_operators()

    x_sum = sum(ops.one_site(site, "X") for site in range(array.n_sites))
    z_sum = sum(ops.one_site(site, "Z") for site in range(array.n_sites))

    assert jnp.allclose(ops.x, x_sum)
    assert jnp.allclose(ops.z, z_sum)
