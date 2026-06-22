import dynamiqs as dq
import jax.numpy as jnp
import jax

# from functools import partial
import optax

# from tqdm import tqdm
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

# from concurrent.futures import ProcessPoolExecutor
from jax.scipy.linalg import expm

# plt.rcParams["font.family"] = "Times New Roman"
# plt.rcParams["mathtext.fontset"] = 'dejavuserif'
cmap = plt.cm.Spectral  # colors
# from itertools import product

# import scipy as sc


def lattice_coords_2d(a1, a2, basis, L1, L2):
    """
    2D Bravais lattice with a basis (motif).
    a1, a2: (2,) lattice vectors
    basis: (B,2) basis offsets inside the unit cell
    Returns coords: (N,2) with N=L1*L2*B
    Index convention:
      i = ((n1*L2 + n2)*B + alpha)
    """
    a1 = jnp.asarray(a1, dtype=jnp.float32)
    a2 = jnp.asarray(a2, dtype=jnp.float32)
    basis = jnp.asarray(basis, dtype=jnp.float32)  # (B,2)

    n1 = jnp.repeat(jnp.arange(L1, dtype=jnp.float32), L2)  # (L1*L2,)
    n2 = jnp.tile(jnp.arange(L2, dtype=jnp.float32), L1)  # (L1*L2,)

    R = n1[:, None] * a1[None, :] + n2[:, None] * a2[None, :]  # (L1*L2,2)

    # Broadcast add basis: (cells,1,2) + (1,B,2) -> (cells,B,2)
    coords = (R[:, None, :] + basis[None, :, :]).reshape(-1, 2)  # (N,2)
    return coords


def edges_by_distance_jax(coords, neigh=1, tol=1e-3):
    """
    Returns undirected edges (u,v) where |r_ij - r_target| <= tol and u<v.
    """
    coords = jnp.asarray(coords, dtype=jnp.float32)
    r = jnp.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    ojn = jnp.triu(r, k=1)
    r_target = jnp.sort(ojn[0, :])[neigh]
    u, v = jnp.where(jnp.abs(ojn - r_target) <= tol)
    return u.astype(jnp.int32), v.astype(jnp.int32)


def coords_to_networkx_graph(coords):
    """
    coords: (N,2) jnp or np
    edges: tuple (u,v) arrays/lists or None
    """
    u, v = edges_by_distance_jax(coords)
    coords_np = np.array(coords)
    N = coords_np.shape[0]

    G = nx.Graph()
    G.add_nodes_from(range(N))
    nx.set_node_attributes(
        G,
        {i: (float(coords_np[i, 0]), float(coords_np[i, 1])) for i in range(N)},
        "pos",
    )

    G.add_edges_from(list(zip(u.tolist(), v.tolist())))
    return G


def get_permus(G):
    GM = nx.algorithms.isomorphism.GraphMatcher(G, G)
    automorphisms = list(GM.isomorphisms_iter())
    N = G.number_of_nodes()
    perms = jnp.array(
        [[d[i] for i in range(N)] for d in automorphisms], dtype=jnp.int32
    )
    return perms


def apply_perm_int_jax(x: jnp.ndarray, p: jnp.ndarray, N: int) -> jnp.ndarray:
    """
    Apply site permutation p to bitstring-integer x.
    Convention: p[i] = new position of bit originally at site i.
    """
    idx = jnp.arange(N, dtype=jnp.uint32)
    bits = (x >> idx) & jnp.uint32(1)  # (N,)
    new_bits = jnp.zeros((N,), dtype=jnp.uint32).at[p].set(bits)  # scatter
    y = jnp.sum(new_bits << idx)  # pack back to int
    return y.astype(jnp.uint32)


def canonical_int_jax(x: jnp.ndarray, perms: jnp.ndarray, N: int) -> jnp.ndarray:
    """
    perms: (G, N) int32/uint32 permutations. Returns min over orbit images.
    """
    images = jax.vmap(lambda p: apply_perm_int_jax(x, p, N))(perms)  # (G,)
    return jnp.min(images)


def build_trivial_orbit_basis_jax(perms: jnp.ndarray, N: int):
    """
    perms: (G,N) int32 permutations.
    Returns:
      heads: (D,) uint32 (canonical orbit reps), sorted
      head_of_x: (M,) uint32 map full basis x -> head(x)
      orbit_size_by_head: (M,) int32, size of orbit for each head (0 otherwise)
      sizes_heads: (D,) float32 orbit sizes aligned with heads
      denom: (D,D) float32 sqrt(|Ob||Oa|)
    """
    M = 1 << N
    xs = jnp.arange(M, dtype=jnp.uint32)

    head_of_x = jax.vmap(lambda x: canonical_int_jax(x, perms, N))(xs)  # (M,)
    orbit_size_by_head = jnp.bincount(head_of_x, length=M).astype(jnp.int32)

    is_head = (orbit_size_by_head > 0) & (head_of_x == xs)
    heads = xs[is_head]  # sorted

    sizes_heads = orbit_size_by_head[heads].astype(jnp.float32)
    denom = jnp.sqrt(sizes_heads[:, None] * sizes_heads[None, :])  # (D,D)

    return heads, head_of_x, orbit_size_by_head, sizes_heads, denom


def single_site_action(xs: jnp.ndarray, i: int, op: str):

    bit = ((xs >> jnp.uint32(i)) & jnp.uint32(1)).astype(
        jnp.float32
    )  # (M,) at the site i, gives the values of all the basis elements
    z_eig = (1.0 - 2.0 * bit).astype(
        jnp.float32
    )  # +1 for 0, -1 for 1. for those, we compute the value of Z_i
    # Here O|x> = amp |x'>
    if op == "I":
        ys = xs  # no action, it is the id
        amp = jnp.ones(xs.shape, dtype=jnp.complex64)  # that is why the amp are ones.

    elif op == "X":
        ys = (
            xs ^ (jnp.uint32(1) << jnp.uint32(i))
        )  # As we said before, 1<<i is equiv to an array of zeros with a 1 at site i. ^ is mod2 sum
        amp = jnp.ones(
            xs.shape, dtype=jnp.complex64
        )  # X, only flips the bits, so there is no phase

    elif op == "Y":
        ys = xs ^ (jnp.uint32(1) << jnp.uint32(i))  # we flip the bits as we did with X
        amp = (1j * z_eig).astype(
            jnp.complex64
        )  # +i for bit=0, -i for bit=1. But now where are phases.

    elif op == "Z":
        ys = xs  # the bits do not change
        amp = z_eig.astype(jnp.complex64)  # but there is a phase

    elif op == "n":
        ys = xs  # same as with z
        amp = (1.0 - bit).astype(jnp.complex64)  # 0 or 1. n|0> = 0

    else:
        raise ValueError(f"Unknown op '{op}'. Use I,X,Y,Z,n.")

    return (
        ys,
        amp,
    )  # ys: an array of all the basis elements after we apply the operator, |x'>. Amp: the amplitude


def reduce_operator_from_action(heads, head_of_x, denom, ys, amp):
    M = head_of_x.shape[0]
    D = heads.shape[0]

    # map head value -> reduced index
    head_to_idx = -jnp.ones((M,), dtype=jnp.int32)
    head_to_idx = head_to_idx.at[heads].set(jnp.arange(D, dtype=jnp.int32))

    head_a = head_of_x  # (M,)
    head_b = head_of_x[ys]  # (M,)

    ia = head_to_idx[head_a]  # (M,)
    ib = head_to_idx[head_b]  # (M,)

    S_red = jnp.zeros((D, D), dtype=jnp.complex64)
    S_red = S_red.at[ib, ia].add(amp)

    return S_red / denom.astype(jnp.complex64)


def two_body_operator_trivial(xs, i: int, op_i: str, j: int, op_j: str):

    y1, a1 = single_site_action(xs, i, op_i)
    y2, a2 = single_site_action(y1, j, op_j)

    ys = y2
    amp = a1 * a2
    return ys, amp


def op_coll(N, o, heads, head_of_x, denom):
    # heads, head_of_x, _, _, denom = build_trivial_orbit_basis_jax(perms, N)
    def one_site(i):
        xs = jnp.arange(1 << N, dtype=jnp.uint32)
        ys, amps = single_site_action(xs, i, o)

        redux = reduce_operator_from_action(heads, head_of_x, denom, ys, amps)
        return redux

    out = jnp.sum(jax.vmap(one_site)(jnp.arange(N)), axis=0)
    return out


def euclidean_distance(int2node, i, j):

    return jnp.linalg.norm(jnp.array(int2node[i]) - jnp.array(int2node[j]))


def rydberg_inte(int2node, heads, head_of_x, denom, N):
    dists = jnp.linalg.norm((int2node[0] - int2node[None, 1:]), axis=-1)
    min_dis = jnp.min(dists)
    xs = jnp.arange(1 << N, dtype=jnp.uint32)
    # heads, head_of_x, _, _, denom = build_trivial_orbit_basis_jax(perms, N)
    D = heads.shape[0]
    inte = jnp.zeros((D, D), dtype=jnp.complex64)
    for i in range(N - 1):
        for j in range(i + 1, N):
            ys, amp = two_body_operator_trivial(xs, i, "n", j, "n")
            redux = reduce_operator_from_action(heads, head_of_x, denom, ys, amp)
            v_ij = (min_dis / euclidean_distance(int2node, i, j)) ** 6.0
            inte += v_ij * redux
    return inte


def two_site(i, o_i, j, o_j, heads, head_of_x, denom, N):
    xs = jnp.arange(1 << N, dtype=jnp.uint32)
    ys, amp = two_body_operator_trivial(xs, i, o_i, j, o_j)
    redux = reduce_operator_from_action(heads, head_of_x, denom, ys, amp)
    return redux


def ring(N, nn_dis=1.0):
    """Generate N points forming a regular ring with nearest-neighbor distance nn_dis."""
    r = nn_dis * 0.5 / jnp.sin(jnp.pi / N)
    m = jnp.arange(N)
    x = r * jnp.sin(2.0 * jnp.pi * m / N)
    y = r * jnp.cos(2.0 * jnp.pi * m / N)
    return jnp.stack([x, y], axis=1)  # shape (N, 2)


def reduced_to_full_state(c_red, heads, head_of_x, orbit_size_by_head):
    """
    c_red: (D,) complex amplitudes in reduced orbit-sum basis
    heads: (D,) uint32 canonical reps, sorted
    head_of_x: (M,) uint32 head label for each full basis state x
    orbit_size_by_head: (M,) int32 orbit sizes for head labels
    returns psi_full: (M,) complex
    """
    M = head_of_x.shape[0]
    # map head value -> reduced index
    head_to_idx = -jnp.ones((M,), dtype=jnp.int32)
    head_to_idx = head_to_idx.at[heads].set(jnp.arange(heads.shape[0], dtype=jnp.int32))

    idx = head_to_idx[head_of_x]  # (M,)
    sizes = orbit_size_by_head[head_of_x].astype(jnp.float32)  # (M,)
    psi_full = c_red[idx] / jnp.sqrt(sizes)
    return psi_full


def entropy_A_from_full(psi_full, N, A_sites):
    p = entanglement_spectrum(psi_full, N, A_sites)

    return -jnp.sum(p * jnp.log(p + 1e-20))


def entropy_half(psi, a, b):  # shape m,2**n
    # n = int(jnp.log2(psi.shape[-1]))
    # a = 2**(n - int(n/2))
    ma = psi.reshape((a, b))
    u, s, vd = jnp.linalg.svd(ma, full_matrices=False)
    s2 = s * s
    return -jnp.sum(s2 * jnp.where(s2 != 0, jnp.log(s2), 0.0))


def entanglement_spectrum(psi_full, N, A_sites):
    Psi = schmidt_matrix(psi_full, N, A_sites)

    s = jnp.linalg.svd(Psi, compute_uv=False)
    lam = (s**2).real
    lam = lam / jnp.sum(lam)

    # sort
    lam = jnp.sort(lam, descending=True)

    return lam


def schmidt_matrix(psi_full, N, A_sites):
    psi_full = psi_full / jnp.linalg.norm(psi_full)

    A_sites = tuple(int(s) for s in A_sites)
    B_sites = tuple(s for s in range(N) if s not in A_sites)

    order = A_sites + B_sites
    perm_axes = tuple(N - 1 - s for s in order)

    NA = len(A_sites)
    NB = N - NA

    psi_tensor = psi_full.reshape((2,) * N)
    psi_perm = jnp.transpose(psi_tensor, axes=perm_axes)
    Psi = psi_perm.reshape((1 << NA, 1 << NB))
    return Psi


@jax.jit
def vOv(op_m, states_t):
    return jnp.real(jnp.einsum("bij,bij->b", jnp.conjugate(states_t), op_m @ states_t))


@jax.jit
def varO(op, states_t):
    oket = op @ states_t
    return jnp.real(
        jnp.einsum("bij,bij->b", jnp.conjugate(oket), oket)
        - jnp.einsum("bij,bij->b", jnp.conjugate(states_t), oket) ** 2
    )


@jax.jit
def infidelity(target, actual):
    return -jnp.log(jnp.abs(jnp.vdot(target, actual)) ** 2)


@jax.jit
def time_evo(params, H_int, control, vec, target):

    delta_ps = params["delta"]
    omega_ps = params["sqrt_omega"] ** 2
    tau = params["sqrt_time"] ** 2

    def loop_body(i, carry):
        new_vec = carry
        ups = expm(
            -1.0j
            * tau[i]
            * (H_int - delta_ps[i] * control[1] + 0.5 * omega_ps[i] * control[0])
        )
        return ups @ new_vec

    fin = jax.lax.fori_loop(0, delta_ps.shape[-1], loop_body, vec)

    # fin = jnp.expand_dims(fin/jnp.linalg.norm(fin),axis=0)
    return infidelity(target, fin)


@jax.jit
def only_evo(params, H_int, control, vec):

    delta_ps = params["delta"]
    omega_ps = params["sqrt_omega"] ** 2
    tau = params["sqrt_time"] ** 2

    def loop_body(i, carry):
        new_vec = carry
        ups = expm(
            -1.0j
            * tau[i]
            * (H_int - delta_ps[i] * control[1] + 0.5 * omega_ps[i] * control[0])
        )
        return ups @ new_vec

    return jax.lax.fori_loop(0, delta_ps.shape[-1], loop_body, vec)


@jax.jit
def only_evo_op(params, H_int, control, vec, op):
    delta_ps = params["delta"]
    omega_ps = params["sqrt_omega"] ** 2
    tau = params["sqrt_time"] ** 2

    T = delta_ps.shape[-1]

    # Compute one sample to infer output shape/dtype for history
    # (Assumes vec and op shapes are consistent with vOv)
    def one_step_expect(state, i):
        U = expm(
            -1j
            * tau[i]
            * (H_int - delta_ps[i] * control[1] + 0.5 * omega_ps[i] * control[0])
        )
        state = U @ state
        expval = jax.vmap(lambda x: vOv(x, jnp.expand_dims(state, (0, 2))))(
            op
        )  # whatever shape this returns
        return state, expval.flatten()

    _, exp0 = one_step_expect(vec, 0)
    history0 = jnp.zeros((T,) + exp0.shape, dtype=exp0.dtype)

    def loop_body(i, carry):
        state, history = carry

        U = expm(
            -1j
            * tau[i]
            * (H_int - delta_ps[i] * control[1] + 0.5 * omega_ps[i] * control[0])
        )
        state = U @ state

        expval = vOv(op, jnp.expand_dims(state, (0, 2)))
        history = history.at[i].set(expval)

        return (state, history)

    final_state, history = jax.lax.fori_loop(0, T, loop_body, (vec, history0))
    return final_state, history


@jax.jit
def penalties(
    params, lim
):  # 2.e-3/params.shape[-1], 6.e-2/params.shape[-1] a, b,c, lim
    def first_derivative(a, time):
        return jnp.nan_to_num(
            jnp.mean(((a[1:] - a[:-1]) ** 2 / time[:-1])), nan=0.0
        )  # jnp.sum((a[2:]-2*a[1:-1]+a[:-2])**2)/M)

    def second_derivative(a, time):
        return jnp.nan_to_num(
            jnp.mean(
                (
                    (
                        (a[2:] - a[1:-1]) / (time[2:]) * (time[:-2])
                        + (a[:-2] - a[1:-1]) / (time[:-2]) ** 2
                    )
                    ** 2
                )
                * time[2:]
            ),
            nan=0.0,
        )

    def derivative_penalty(a, time, c):
        da_dt = (a[1:] - a[:-1]) / (time[:-1])
        # penalize only when |da/dt| > c
        over_limit = jnp.maximum(0.0, jnp.abs(da_dt) - c)
        return jnp.mean(over_limit**2)

    xpa = params["sqrt_omega"] ** 2
    zpa = params["delta"]
    tau = params["sqrt_time"] ** 2

    smoothness1 = first_derivative(xpa / lim[1], tau) + first_derivative(
        zpa / lim[0], tau
    )
    # smoothness2 = second_derivative(xpa/lim[1],tau) + second_derivative(zpa/lim[0],tau)
    # fluctuations = jnp.std(xpa/xpa_norm) + jnp.std(zpa/zpa_norm)

    amplitud_x = jnp.mean(jnp.maximum(0.0, xpa - lim[1]) ** 2) / lim[1]
    amplitud_t = jnp.exp((jnp.sum(tau) / lim[2]) ** 6)
    amplitud_z = (
        jnp.mean(jnp.maximum(0.0, zpa - lim[0]) ** 2) / lim[0]
        + jnp.mean(jnp.maximum(0.0, -lim[0] - zpa) ** 2) / lim[0]
    )
    # duration = jnp.maximum(0.,jnp.sum(tau) - lim[2]) #total time/num_params
    # slope = derivative_penalty(xpa,tau, lim[2])/lim[1]
    all = jnp.array([smoothness1, amplitud_t, amplitud_x + amplitud_z])
    return all


@jax.jit
def control_tevol(params, control, h0, ini_state):
    simu_steps = 500
    time_steps = jnp.concatenate(
        [jnp.array([0.0]), jnp.cumsum(params["sqrt_time"] ** 2)]
    )
    simu_time = jnp.linspace(0.0, time_steps[-1], simu_steps)
    hcx = dq.pwc(time_steps, 0.5 * params["sqrt_omega"] ** 2, control[0])
    hcn = dq.pwc(time_steps, params["delta"], control[1])

    going = dq.sesolve(
        h0 - hcn + hcx,
        ini_state,
        simu_time,
        options=dq.Options(progress_meter=None, save_states=True),
        solver=dq.solver.Kvaerno3(rtol=1e-6, atol=1e-6, max_steps=int(1e8)),
    )
    return going


def ready_to_use_lattices(atom_distace, geom, Lx=None, Ly=None, N=None):
    if geom == "ring":
        if N is None:
            raise ValueError("For geom='ring', you must pass N.")
        return ring(N, atom_distace)

    if geom in ("square", "triangular"):
        if Lx is None or Ly is None:
            raise ValueError(
                f"For geom='{geom}', you must pass Lx and Ly (got Lx={Lx}, Ly={Ly})."
            )

        th = jnp.pi / 2 if geom == "square" else jnp.pi / 3

        a1 = atom_distace * np.array([1, 0])
        a2 = atom_distace * np.array([jnp.cos(th), jnp.sin(th)])
        inner_basis = np.array([[0, 0]])
        return lattice_coords_2d(a2, a1, inner_basis, int(Lx), int(Ly))

    raise ValueError(f"Unknown geom: {geom}")


def ratio_spacing_normal(p):
    gaps = jnp.diff(p)
    d1 = gaps[:-1]
    d2 = gaps[1:]
    rr = jnp.minimum(d1, d2) / jnp.maximum(d1, d2)
    return rr


def entropy(p):
    return -jnp.sum(p * jnp.log(p + 1e-20))


###############################################################################################################################


class quantum_control_infi:
    def __init__(self, lattice, ini_state=None, properties=None, symm=None):

        # self.c6 =  # um6 rad/us AQUILA
        self.n = lattice.shape[0]
        default_properties = {
            "c6": 865723.02,  # Pasqal
            "learning_steps": 10000,
            "ini_learning_rate": 0.06,
            "num_params": 30,
            "div": 6,
            "patience": 300,
            "first_smooth": 1e-2,
            "duration": 0.05,  # 5e-3
            "max_duration": 6,  # us
            "power": 10.0,
            "max_Omega": 12.0,  # rad/us
            "max_Delta": 20,  # rad/us
        }
        self.lattice = lattice
        if properties is None:
            self.properties = default_properties
        else:
            self.properties = properties

        self.graph = coords_to_networkx_graph(lattice)
        self.perms = get_permus(self.graph)
        (
            self.heads,
            self.head_of_x,
            self.orbit_size_by_head,
            self.sizes_heads,
            self.denom,
        ) = build_trivial_orbit_basis_jax(self.perms, self.n)
        self.group_order = self.perms.shape[0]
        self.operators = {}
        self.operators["X"] = op_coll(
            self.n, "X", self.heads, self.head_of_x, self.denom
        )
        self.operators["Y"] = op_coll(
            self.n, "Y", self.heads, self.head_of_x, self.denom
        )
        self.operators["Z"] = op_coll(
            self.n, "Z", self.heads, self.head_of_x, self.denom
        )
        self.operators["n"] = op_coll(
            self.n, "n", self.heads, self.head_of_x, self.denom
        )
        self.interaction_h = rydberg_inte(
            lattice, self.heads, self.head_of_x, self.denom, self.n
        )
        self.space_size = self.operators["X"].shape[0]

        self.best_params = None
        self.best_cost = None
        self.best_fide = None
        self.best_infi = None
        self.ini_state = ini_state
        self.cost_in_jax = jax.jit(self.cost_in)
        self.train_step_jax = jax.jit(self.train_step)
        # we make them unitless
        self.max_omega_hat = self.properties["max_Omega"] / self.get_energy()
        self.max_delta_hat = self.properties["max_Delta"] / self.get_energy()
        # self.max_slope_hat = self.properties['max_slope']/self.get_energy()**2
        self.max_duration_hat = self.properties["max_duration"] * self.get_energy()
        # Build optimizer
        self.opt = optax.chain(
            optax.adam(self.properties["ini_learning_rate"]),
            optax.contrib.reduce_on_plateau(
                patience=self.properties["patience"],
                factor=0.5,
                rtol=1e-3,
                cooldown=10,
                min_scale=1e-3,
            ),
        )

    def two_site_op(self, i, o_i, j, o_j):
        return two_site(i, o_i, j, o_j, self.heads, self.head_of_x, self.denom, self.n)

    def get_energy(self):
        # returns the energy in units of rad/us

        diss = self.get_atom_distance()
        return self.properties["c6"] / diss**6

    def entropy_A_from_reduced(self, state, A_sites):
        N = self.n

        psi_full = reduced_to_full_state(
            state, self.heads, self.head_of_x, self.orbit_size_by_head
        )
        return entropy_A_from_full(psi_full, N, A_sites)

    def ee_spectr(self, state, A_sites):
        N = self.n
        psi_full = reduced_to_full_state(
            state, self.heads, self.head_of_x, self.orbit_size_by_head
        )
        return entanglement_spectrum(psi_full, N, A_sites)

    def gen_random_state(
        self,
        key,
        from_pulse=False,
        random_time=False,
        frac_max_duration=None,
        frac_amp=1.0,
    ):
        if from_pulse:
            controls = jnp.array([self.operators["X"], self.operators["n"]])
            params = self.random_params(
                key, False, random_time, frac_max_duration, frac_amp
            )
            state = only_evo(params, self.interaction_h, controls, self.ini_state)
            # d_omega =jnp.diff(params['sqrt_omega']**2)
            # d_delta =jnp.diff(params['delta'])
            # work = jnp.sum( jnp.abs(d_omega*obs[:-1, 0] -d_delta*obs[:-1, 1]))
            return state  # , work*self.get_energy()
        else:
            D = self.ini_state.shape[0]
            key_re, key_im = jax.random.split(key)
            re = jax.random.normal(key_re, (D,)) / jnp.sqrt(2.0)
            im = jax.random.normal(key_im, (D,)) / jnp.sqrt(2.0)
            psi = re + 1j * im
            psi = psi / jnp.linalg.norm(psi)
        return psi

    def get_atom_distance(self):
        dists = jnp.linalg.norm((self.lattice[0] - self.lattice[None, 1:]), axis=-1)
        return jnp.min(dists)

    def random_params(
        self, key, divisions, inter_random=False, frac_max_duration=0.6, frac_amp=1.0
    ):

        if divisions:
            div = self.properties["div"]
        else:
            div = self.properties["num_params"]

        c_omega = frac_amp * self.max_omega_hat
        c_delta = frac_amp * self.max_delta_hat
        inter_val = jnp.sqrt(
            frac_max_duration * self.max_duration_hat / self.properties["num_params"]
        )
        if inter_random:
            constrain_lower = jnp.array([0.0, -c_delta, 0.0])
            constrain_upper = jnp.array([inter_val, c_delta, jnp.sqrt(c_omega)])
            ini_params = jax.random.uniform(
                key,
                minval=constrain_lower[:, None],
                maxval=constrain_upper[:, None],
                shape=(3, div),
            )
            params = jnp.repeat(
                ini_params, int(self.properties["num_params"] / div), axis=-1
            )
            out_params = {
                "sqrt_time": params[0],
                "delta": params[1],
                "sqrt_omega": params[2],
            }
        else:
            constrain_lower = jnp.array([-c_delta, 0.0])
            constrain_upper = jnp.array([c_delta, jnp.sqrt(c_omega)])
            ini_params = jax.random.uniform(
                key,
                minval=constrain_lower[:, None],
                maxval=constrain_upper[:, None],
                shape=(2, div),
            )
            params = jnp.repeat(
                ini_params, int(self.properties["num_params"] / div), axis=-1
            )
            out_params = {
                "sqrt_time": inter_val * jnp.ones(self.properties["num_params"]),
                "delta": params[0],
                "sqrt_omega": params[1],
            }
        return out_params

    def cost_in(self, params, target):
        hypers = jnp.array(
            [
                self.properties["first_smooth"],
                self.properties["duration"],
                self.properties["power"],
            ]
        )
        lims = jnp.array(
            [self.max_delta_hat, self.max_omega_hat, self.max_duration_hat]
        )
        physical = time_evo(
            params,
            self.interaction_h,
            [self.operators["X"], self.operators["n"]],
            self.ini_state,
            target,
        )
        pulse_ch = jnp.dot(penalties(params, lims), hypers)

        return physical + pulse_ch, physical

    def train_step(self, params, opt_state, target):
        (value, aux), grad = jax.value_and_grad(
            lambda x: self.cost_in_jax(x, target), has_aux=True
        )(params)
        updates, opt_state = self.opt.update(grad, opt_state, params, value=value)
        params = optax.apply_updates(params, updates)
        # params = optax.projections.projection_box(params, lower=constrain_lower[:, None], upper=constrain_upper[:, None])
        return params, opt_state, value, aux

    def train(self, params0, target):

        opt_state = self.opt.init(params0)
        best_loss = jnp.inf
        best_params = params0
        best_ii = 0.0
        counter = 0
        dif = 1.0

        for ss in range(self.properties["learning_steps"]):
            params0["sqrt_omega"] = params0["sqrt_omega"].at[0].set(0.0)
            params0["sqrt_omega"] = params0["sqrt_omega"].at[-1].set(0.0)

            params0, opt_state, cost_val, aux_val = self.train_step_jax(
                params0, opt_state, target
            )
            if cost_val < best_loss:
                dif = best_loss - cost_val
                best_loss = cost_val
                best_params = params0
                best_ii = aux_val
                counter = 0
            else:
                counter += 1
            # pela = penalties(params0,jnp.array([self.max_delta_hat,self.max_omega_hat]))
            # pela_sc = jnp.dot(pela, hypers)

            if dif < 1e-8 or counter >= 15000:
                break

        self.best_params = best_params
        self.total_used_steps = ss
        self.best_cost = best_loss
        self.best_fide = jnp.exp(-best_ii)
        self.best_infi = 1.0 - self.best_fide
        self.output_state = only_evo(
            self.best_params,
            self.interaction_h,
            [self.operators["X"], self.operators["n"]],
            self.ini_state,
        )

    def states_dynamiqs(self):
        if self.ini_state.shape[-1] == 1:
            res1 = control_tevol(
                self.best_params,
                [self.operators["X"], self.operators["n"]],
                self.interaction_h,
                self.ini_state,
            )
        else:
            ini_d = jnp.reshape(self.ini_state, (self.ini_state.shape[0], 1))
            res1 = control_tevol(
                self.best_params,
                [self.operators["X"], self.operators["n"]],
                self.interaction_h,
                ini_d,
            )
        return res1

    def show_best_pulses(self, only_one=True):

        pznew = self.best_params["delta"]
        pxnew = self.best_params["sqrt_omega"] ** 2
        n_time = jnp.concatenate(
            [jnp.array([0.0]), jnp.cumsum(self.best_params["sqrt_time"] ** 2)]
        )
        pzf_0 = jnp.append(np.array(pznew), pznew[-1])
        pxf_0 = jnp.append(np.array(pxnew), pxnew[-1])
        fig, ax1 = plt.subplots(figsize=(6, 2))
        ax1.step(n_time, pzf_0, where="post", color=cmap(1.0))
        ax1.step(n_time, pxf_0, where="post", color=cmap(0.7))
        ax1.fill_between(
            n_time, pzf_0, step="post", color=cmap(1.0), alpha=0.5, label=r"$\Delta$"
        )
        ax1.fill_between(
            n_time, pxf_0, step="post", color=cmap(0.7), alpha=0.5, label=r"$\Omega$"
        )
        ax1.set_xlabel("Jt", fontsize=10)
        ax1.set_ylabel("Normalized", fontsize=10)
        ax1.tick_params("both", labelsize=10)
        ax1.legend(fontsize=10)
        ax1.set_xlim(np.min(n_time), np.max(n_time))
        if only_one:
            plt.show()
        else:
            J = self.get_energy()
            secax1_x = ax1.secondary_xaxis(
                "top", functions=(lambda x: x / (J / 1e3), lambda y: y * (J / 1e3))
            )
            secax1_x.set_xlabel(r"Time $[n s]$ ")
            secax1_y = ax1.secondary_yaxis(
                "right", functions=(lambda x: x * J, lambda y: y / J)
            )
            secax1_y.set_ylabel(r"rad/$\mu s$")
            plt.show()
