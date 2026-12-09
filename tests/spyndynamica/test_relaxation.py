"""Symbolic Redfield relaxation: closed forms, stored reference matrices, tensor norms and Spynach.

The closed forms are those of Kuprov, Wagner-Rundell and Hore, J. Magn. Reson. 184 (2007) 196, and of the
textbooks. ``relaxation_reference.json`` holds the numerical 16 × 16 relaxation matrices stored in the worked
examples of that paper's engine (dipolar 13C-1H, two rhombic shielding tensors, dipolar with shielding,
electron-1H dipolar). The singlet-order rates in terms of tensor norms are those of Pileio et al., J. Am. Chem.
Soc. 134 (2012) 17494, as verified in a SpinDynamica notebook by M. H. Levitt.
"""

import json
import math
import time
from pathlib import Path

import numpy as np
import pytest
import sympy as sp

import spyndynamica as sd
from spyndynamica import Relaxation, SpinSystem

REFERENCE = json.loads((Path(__file__).parent / "relaxation_reference.json").read_text(encoding="utf-8"))
HBAR, MU0, GAMMA_H, GAMMA_C, GAMMA_E, FIELD = (
    1.054571628e-34,
    4e-7 * math.pi,
    2.67522212e8,
    6.728286e7,
    -1.7609e11,
    14.1,
)
b, a, w = sp.symbols("b a omega", real=True)
J = sp.Function("J", real=True)


def same(x, y):
    return sp.simplify(sp.expand(x - y)) == 0


def pair(**frame):
    s = SpinSystem({"L": 1 / 2, "S": 1 / 2})
    return s, Relaxation(s, **frame)


# ---------------------------------------------------------------------------------- dipolar coupling
def test_unlike_spins_give_the_solomon_equations():
    s, rx = pair()
    rx.add(sd.dipolar("L", "S", b))
    wl, ws = sp.symbols("omega_L omega_S", real=True)
    assert same(rx.R1("L"), b**2 / 10 * (J(wl - ws) + 3 * J(wl) + 6 * J(wl + ws)))
    assert same(rx.cross_relaxation("L", "S"), b**2 / 10 * (6 * J(wl + ws) - J(wl - ws)))
    assert same(rx.R2("L"), b**2 / 20 * (4 * J(0) + 3 * J(wl) + 6 * J(ws) + J(wl - ws) + 6 * J(wl + ws)))
    assert rx.rate(s.unity()) == 0


def test_like_spins_keep_the_flip_flop_term_secular():
    s, rx = pair(zeeman={"L": w, "S": w})
    rx.add(sd.dipolar("L", "S", b))
    assert same(rx.R1(), sp.Rational(3, 10) * b**2 * (J(w) + 4 * J(2 * w)))
    assert same(rx.R2(), sp.Rational(3, 20) * b**2 * (3 * J(0) + 5 * J(w) + 2 * J(2 * w)))
    assert same(rx.cross_relaxation("L", "S"), b**2 / 10 * (6 * J(2 * w) - J(0)))
    # selective against non-selective inversion in extreme narrowing: 3/2
    tau = sp.Symbol("tau_2", positive=True)
    selective = rx.R1("L", extreme_narrowing=True)
    assert same(rx.R1(extreme_narrowing=True) / selective, sp.Rational(3, 2)) and selective.has(tau)
    # the dipolar coupling within the pair does not relax its singlet order
    assert rx.rate(s.dot("L", "S")) == 0


def test_nearly_like_spins_keep_the_difference_frequency():
    delta = sp.Symbol("delta", real=True)
    s, rx = pair(zeeman={"L": w, "S": w + delta})
    rx.add(sd.dipolar("L", "S", b))
    assert rx.cross_relaxation("L", "S").has(J(delta))


def test_weak_coupling_in_the_frame_splits_the_frequencies():
    s, rx = pair(couplings={("L", "S"): a})
    rx.add(sd.dipolar("L", "S", b))
    wl, ws = sp.symbols("omega_L omega_S", real=True)
    parts = rx.frequency_components(s.I("L", "+"))
    assert set(parts) == {wl + a / 2, wl - a / 2}
    expected = b**2 / 20 * (3 * J(wl - a / 2) + 3 * J(wl + a / 2) + 2 * J(wl - ws) + 12 * J(wl + ws))
    assert same(rx.R1("L"), expected)
    assert same(rx.R1("L").subs(a, 0), Relaxation(s).add(sd.dipolar("L", "S", b)).R1("L"))
    h0 = rx.static_hamiltonian()
    for frequency, part in parts.items():
        assert (h0.commutator(part) - frequency * part).simplify().terms == {}


def test_dynamic_frequency_shifts_keep_both_signs():
    s, rx = pair(dfs=True)
    rx.add(sd.dipolar("L", "S", b))
    rate = rx.R2("L")
    arguments = {f.args[0] for f in rate.atoms(sp.Function)}
    ws = sp.Symbol("omega_S", real=True)
    assert ws in arguments and -ws in arguments
    assert not rx.rate(s.I("L", "z")).atoms(sp.Function) & {sp.Function("J")(ws)}


# ---------------------------------------------------------------------------------- reference matrices
def reference_states(s):
    i = s.I
    lz, sz, lp, sp_, lm, sm = i("L", "z"), i("S", "z"), i("L", "+"), i("S", "+"), i("L", "-"), i("S", "-")
    return [
        s.unity(), -lp, lz, lm, -sp_, sp_ @ lp, -sp_ @ lz, -sp_ @ lm,
        sz, -sz @ lp, sz @ lz, sz @ lm, sm, -sm @ lp, sm @ lz, sm @ lm,
    ]  # fmt: skip


def oriented(principal, angles):
    r = sd.euler_matrix(*reversed(angles))
    return (r * sp.diag(*principal) * r.T).evalf()


def dipolar_constant(gamma_1, gamma_2, r):
    return -MU0 / (4 * math.pi) * gamma_1 * gamma_2 * HBAR / r**3


def reference_case(name):
    s = SpinSystem({"L": 1 / 2, "S": 1 / 2})
    w_h, w_c, pi = -GAMMA_H * FIELD, -GAMMA_C * FIELD, sp.pi
    if name == "dd":
        rx = Relaxation(s, {"L": w_c, "S": w_h}, J=sd.rotational_diffusion(5e-9))
        return s, rx.add(sd.dipolar("L", "S", dipolar_constant(GAMMA_H, GAMMA_C, 1.02e-10)))
    if name == "hfc":
        rx = Relaxation(s, {"L": -GAMMA_E * FIELD, "S": w_h}, J=sd.rotational_diffusion(10e-12))
        return s, rx.add(sd.dipolar("L", "S", dipolar_constant(GAMMA_H, GAMMA_E, 1.5e-10)))
    angles = {
        "csa": ((pi / 6, pi / 7, pi / 15), (pi / 5, pi / 3, pi / 11), 2e-9),
        "ddcsa": ((pi / 6, pi / 7, pi / 8), (pi / 3, pi / 4, pi / 5), 1e-9),
    }
    angles_l, angles_s, tau = angles[name]
    rx = Relaxation(s, {"L": w_c, "S": w_h}, J=sd.rotational_diffusion(tau))
    rx.add(
        sd.csa("L", oriented([c * 1e-6 * w_c for c in (11, 18, -29)], angles_l)),
        sd.csa("S", oriented([c * 1e-6 * w_h for c in (7, 15, -22)], angles_s)),
    )
    if name == "ddcsa":
        rx.add(sd.dipolar("L", "S", dipolar_constant(GAMMA_H, GAMMA_C, 1.02e-10)))
    return s, rx


@pytest.mark.parametrize("name", ["dd", "hfc", "csa", "ddcsa"])
def test_stored_relaxation_matrices_are_reproduced(name):
    """All 256 elements, the non-secular ones included, to rounding."""
    s, rx = reference_case(name)
    start = time.perf_counter()
    matrix = np.array(rx.matrix(reference_states(s)).evalf().tolist(), dtype=complex)
    assert time.perf_counter() - start < 30
    stored = np.array(REFERENCE[name])
    assert np.abs(matrix - stored).max() < 1e-12 * np.abs(stored).max()


# ---------------------------------------------------------------------------------- shielding
def test_axial_shielding_anisotropy():
    s = SpinSystem(1)
    delta, w0 = sp.symbols("delta omega_0", real=True)
    w1 = sp.Symbol("omega_1", real=True)
    rx = Relaxation(s).add(sd.csa(1, delta=delta, field=w0))
    # (2/15) (ω0 Δσ)² J(ω) with Δσ = 3δ/2
    assert same(rx.R1(1), sp.Rational(3, 10) * delta**2 * w0**2 * J(w1))
    assert same(rx.R2(1), delta**2 * w0**2 / 20 * (4 * J(0) + 3 * J(w1)))
    # the orientation of one tensor alone does not matter
    theta, phi = sp.symbols("theta phi", real=True)
    assert same(Relaxation(s).add(sd.csa(1, delta=delta, field=w0, axis=(theta, phi))).R1(1), rx.R1(1))
    eta, al, be, ga = sp.symbols("eta alpha beta gamma", real=True)
    rhombic = Relaxation(s).add(sd.csa(1, delta=delta, eta=eta, euler=(al, be, ga), field=w0)).R1(1)
    assert same(rhombic, sp.Rational(3, 10) * delta**2 * w0**2 * (1 + eta**2 / 3) * J(w1))


def test_antisymmetric_shielding_has_its_own_rank_and_no_j0():
    s = SpinSystem(1)
    x, y, z = sp.symbols("x y z", real=True)
    w1 = sp.Symbol("omega_1", real=True)
    j1 = sp.Function("J_1", real=True)
    rx = Relaxation(s).add(sd.csa(1, antisymmetric=(x, y, z)))
    norm2 = x**2 + y**2 + z**2  # half the squared Frobenius norm of the antisymmetric part
    assert same(rx.R1(1), sp.Rational(2, 3) * norm2 * j1(w1))
    assert same(rx.R2(1), sp.Rational(1, 3) * norm2 * j1(w1))
    tensor = sd.symbolic_tensor("sigma")
    anti = sd.antisymmetric_part(tensor)
    assert sd.isotropic_part(tensor) + anti + sd.symmetric_part(tensor) == tensor
    general = Relaxation(s).add(sd.csa(1, anti)).R1(1)
    assert same(general, sp.Rational(1, 3) * sd.frobenius_norm(anti) ** 2 * j1(w1))


def test_shielding_hamiltonian_and_spherical_components():
    s = SpinSystem(1)
    tensor = sd.symbolic_tensor("sigma")
    anisotropic = tensor - sd.isotropic_part(tensor)
    expected = sum((anisotropic[i, 2] * s.I(1, "xyz"[i]) for i in range(3)), s.zero())
    item = sd.csa(1, tensor)
    assert item.hamiltonian(s).equals(expected) and item.ranks == [1, 2]
    numbers = {c: k + 1.5 for k, c in enumerate(tensor)}
    for rank in (1, 2):
        ours = [complex(item.spatial[rank][m].subs(numbers)) for m in range(rank, -rank - 1, -1)]
        part = np.array((sd.antisymmetric_part if rank == 1 else sd.symmetric_part)(tensor).subs(numbers), dtype=float)
        assert np.allclose(ours, sd.cartesian_to_spherical(rank, part))


def test_singlet_order_relaxes_by_the_norms_of_the_tensor_difference():
    s = SpinSystem(2)
    gamma, field = sp.symbols("gamma B0", real=True)
    tau_1, tau_2 = sp.symbols("tau_1 tau_2", positive=True)
    sigma_1, sigma_2 = sd.symbolic_tensor("sigma", 1), sd.symbolic_tensor("sigma", 2)
    rx = Relaxation(s, {1: w, 2: w}, extreme_narrowing=True)
    rx.add(sd.csa(1, sigma_1, field=gamma * field), sd.csa(2, sigma_2, field=gamma * field))
    singlet = s.dot(1, 2)
    difference = sigma_1 - sigma_2
    antisymmetric = sd.frobenius_norm(sd.antisymmetric_part(difference)) ** 2
    symmetric = sd.frobenius_norm(sd.symmetric_part(difference)) ** 2
    prefactor = sp.Rational(2, 9) * gamma**2 * field**2
    rate = rx.rate(singlet)
    assert same(rate, prefactor * (tau_1 * antisymmetric + tau_2 * symmetric))
    assert same(rate.subs(tau_2, 0), prefactor * tau_1 * antisymmetric)
    assert same(rate.subs(tau_1, 0), prefactor * tau_2 * symmetric)
    assert rate.subs(dict(zip(sigma_2, sigma_1))) == 0  # equal tensors do not relax singlet order
    # the dipolar coupling adds nothing to the singlet rate; its cross term with the shielding is of rank 2
    rx.add(sd.dipolar(1, 2, b))
    assert same(rx.rate(singlet), rate)
    cross = rx.by_interaction(s.I(1, "z"), 2 * s.I(1, "z") @ s.I(2, "z"))
    assert set(cross) == {("CSA(1)", "DD(1,2)")}
    factor = sigma_1[0, 0] + sigma_1[1, 1] - 2 * sigma_1[2, 2]
    assert same(cross[("CSA(1)", "DD(1,2)")], -gamma * field * b * tau_2 * factor / 5)


def test_cross_correlation_of_two_axial_tensors_follows_the_legendre_polynomial():
    theta = sp.Symbol("theta", real=True)
    first, second = sd.dipolar(1, 2, b), sd.dipolar(1, 3, a, axis=(theta, 0))
    assert same(first.strength(second), 6 * a * b * sp.Rational(1, 2) * (3 * sp.cos(theta) ** 2 - 1))
    assert first.strength() == 6 * b**2 and first.strength(sd.random_field(1, 1), rank=1) == 0


# ---------------------------------------------------------------------------------- quadrupolar, ZFS
def test_quadrupolar_relaxation_of_spin_one():
    s = SpinSystem({"D": 1})
    cq, eta = sp.symbols("C_q eta", real=True)
    wd = sp.Symbol("omega_D", real=True)
    item = sd.quadrupolar("D", cq, eta)
    rx = Relaxation(s).add(item)
    assert same(rx.R1("D"), sp.Rational(3, 40) * (1 + eta**2 / 3) * cq**2 * (J(wd) + 4 * J(2 * wd)))
    assert same(rx.R2("D"), sp.Rational(3, 80) * (1 + eta**2 / 3) * cq**2 * (3 * J(0) + 5 * J(wd) + 2 * J(2 * wd)))
    iz, ix, iy = s.I("D", "z"), s.I("D", "x"), s.I("D", "y")
    expected = cq / 4 * (3 * iz @ iz - 2 * s.unity() + eta * (ix @ ix - iy @ iy))
    assert rx.interactions["Q(D)"].hamiltonian(s).equals(expected)
    # quadrupolar order and double-quantum coherence
    assert same(rx.rate(s.T("D", 2, 0)), sp.Rational(9, 40) * (1 + eta**2 / 3) * cq**2 * J(wd))
    assert rx.rate(s.T("D", 2, 2)).has(J(wd)) and not rx.rate(s.T("D", 2, 2)).has(J(0))
    with pytest.raises(ValueError, match="no quadrupolar"):
        Relaxation(SpinSystem({"D": 1 / 2})).add(item)


def test_spin_three_halves_has_two_rates_and_the_zfs_closed_forms():
    s = SpinSystem({"S": sp.Rational(3, 2)})
    d, e = sp.symbols("D E", real=True)
    ws = sp.Symbol("omega_S", real=True)
    rx = Relaxation(s).add(sd.zfs("S", d, e))
    strength = d**2 + 3 * e**2  # (Ax² + 3 Rh²)/4 of the paper
    assert same(rx.R1("S"), sp.Rational(8, 25) * strength * (J(ws) + 4 * J(2 * ws)))
    assert same(rx.R2("S"), sp.Rational(4, 25) * strength * (3 * J(0) + 5 * J(ws) + 2 * J(2 * ws)))
    # Iz and the octupolar order T(3, 0) relax together: two longitudinal rates
    block = rx.matrix([s.T("S", 1, 0), s.T("S", 3, 0)], extreme_narrowing=False)
    assert block[0, 1] != 0 and same(block[0, 1], block[1, 0])
    numbers = {J(ws): 1.0, J(2 * ws): 0.3, d: 1.0, e: 0.0}
    rates = np.linalg.eigvals(-np.array(block.subs(numbers), dtype=float)).real
    assert np.allclose(sorted(rates), sorted([1.6 * 1.0, 1.6 * 0.3]))
    # the quadrupolar coupling of the same spin is the same operator
    cq = sp.Symbol("C_q", real=True)
    quadrupolar = Relaxation(s).add(sd.quadrupolar("S", cq)).R1("S")
    assert same(quadrupolar, rx.R1("S").subs({d: cq / 4, e: 0}))


# ---------------------------------------------------------------------------------- rank 1 and rank 0
def test_spin_rotation_and_random_fields():
    s = SpinSystem(2)
    c = sp.Symbol("C", real=True)
    w1 = sp.Symbol("omega_1", real=True)
    jsr = sp.Function("J_sr_1", real=True)
    rx = Relaxation(s).add(sd.spin_rotation(1, c))
    assert same(rx.R1(1), sp.Rational(2, 3) * c**2 * jsr(w1))
    assert same(rx.R2(1), sp.Rational(1, 3) * c**2 * (jsr(0) + jsr(w1)))
    assert same(rx.R1(1, extreme_narrowing=True), rx.R2(1, extreme_narrowing=True))
    # correlated random fields at two like spins do not relax their singlet order; uncorrelated ones do
    like = Relaxation(s, {1: w, 2: w}, extreme_narrowing=True)
    like.add(sd.random_field(1, c, motion="field"), sd.random_field(2, c, motion="field"))
    assert like.rate(s.dot(1, 2)) == 0
    like.cross(False)
    assert same(like.rate(s.dot(1, 2)), 2 * like.R1(1))
    assert same(like.cross(True).rate(s.dot(1, 2)), 0)


def test_scalar_relaxation_of_the_first_kind():
    s, rx = pair()
    wl, ws = sp.symbols("omega_L omega_S", real=True)
    je = sp.Function("J_exchange_0", real=True)
    item = sd.scalar("L", "S", a)
    rx.add(item)
    assert item.hamiltonian(s).equals(a * s.dot("L", "S"))
    assert same(rx.R1("L"), a**2 / 2 * je(wl - ws))
    assert same(rx.R2("L"), a**2 / 4 * (je(0) + je(wl - ws)))
    # rotation does not modulate a scalar coupling
    with pytest.raises(ValueError, match="rank-0"):
        rx.R1("L", J=sd.rotational_diffusion(1e-9))


def test_motions_do_not_cross_correlate_and_have_their_own_densities():
    s, rx = pair()
    delta = sp.Symbol("delta", real=True)
    rx.add(sd.dipolar("L", "S", b), sd.csa("L", delta=delta, motion="local"))
    longitudinal, two_spin = s.I("L", "z"), 2 * s.I("L", "z") @ s.I("S", "z")
    assert rx.rate(longitudinal, two_spin) == 0
    assert rx.R1("L").has(sp.Function("J_local", real=True)(sp.Symbol("omega_L", real=True)))
    numbers = rx.R1("L", J={"rotation": sd.rotational_diffusion(1e-9), "local": lambda rank, omega: 1e-12})
    assert not numbers.atoms(sp.Function)
    same_motion = Relaxation(s).add(sd.dipolar("L", "S", b), sd.csa("L", delta=delta))
    assert same_motion.rate(longitudinal, two_spin) != 0


# ---------------------------------------------------------------------------------- electrons
def test_electron_interactions():
    s = SpinSystem({"e": 1 / 2, "n": 1 / 2})
    we, wn = sp.symbols("omega_e omega_n", real=True)
    g, field, d = sp.symbols("g beta D", real=True)
    rx = Relaxation(s).add(sd.g_anisotropy("e", delta=g, field=field))
    assert same(rx.R1("e"), sp.Rational(3, 10) * g**2 * field**2 * J(we))
    # a hyperfine tensor of dipolar form is the dipolar coupling
    tensor = d * sp.diag(-1, -1, 2)
    hyperfine = Relaxation(s).add(sd.hyperfine("e", "n", tensor))
    dipolar = Relaxation(s).add(sd.dipolar("e", "n", d))
    assert same(hyperfine.R1("n"), dipolar.R1("n")) and same(hyperfine.R2("e"), dipolar.R2("e"))
    assert sd.hyperfine("e", "n", sp.eye(3)).ranks == []  # an isotropic coupling does not relax by rotation
    # Curie relaxation has the form of a shielding anisotropy and cross-correlates with the dipolar coupling
    c = sp.Symbol("c", real=True)
    three = SpinSystem({"H": 1 / 2, "N": 1 / 2})
    both = Relaxation(three).add(sd.dipolar("H", "N", b), sd.curie("H", c))
    wh = sp.Symbol("omega_H", real=True)
    assert same(both.only("Curie(H)").R1("H"), sp.Rational(6, 5) * c**2 * J(wh))
    both.on()
    assert both.rate(three.I("H", "z"), 2 * three.I("H", "z") @ three.I("N", "z")) != 0
    assert wn != we


# ---------------------------------------------------------------------------------- the engine
def test_switching_interactions_and_reading_contributions():
    s, rx = pair()
    delta = sp.Symbol("delta", real=True)
    rx.add(sd.dipolar("L", "S", b), sd.csa("L", delta=delta))
    full = rx.R1("L")
    parts = rx.by_interaction(s.I("L", "z"))
    assert set(parts) == {("DD(L,S)", "DD(L,S)"), ("CSA(L)", "CSA(L)")} and same(sum(parts.values()), full)
    assert same(rx.off("CSA(L)").R1("L"), parts[("DD(L,S)", "DD(L,S)")])
    assert list(rx.interactions) == ["DD(L,S)"] and "(off)" in repr(rx)
    assert same(rx.only("CSA(L)").R1("L"), parts[("CSA(L)", "CSA(L)")])
    assert rx.off().R1("L") == 0 and same(rx.on().R1("L"), full)
    with pytest.raises(ValueError, match="no interaction"):
        rx.off("CSA(S)")
    # the cross-correlated rate vanishes without the cross terms; replacing an interaction keeps its name
    two_spin = 2 * s.I("L", "z") @ s.I("S", "z")
    assert rx.rate(s.I("L", "z"), two_spin) != 0 and rx.cross(False).rate(s.I("L", "z"), two_spin) == 0
    rx.cross(True).add(sd.csa("L", delta=2 * delta))
    assert same(rx.only("CSA(L)").R1("L"), 4 * parts[("CSA(L)", "CSA(L)")])


def test_normalisations_and_the_secular_option():
    s = SpinSystem(3)
    rx = Relaxation(s, {1: w, 2: w, 3: w}).add(sd.dipolar(1, 2, b), sd.dipolar(2, 3, b, axis=(sp.pi / 3, 0)))
    one, total = s.I(1, "z"), s.I(None, "z")
    bare = rx.element(one, total, normalize=False)
    assert same(rx.element(one, total), bare / sp.sqrt(one.bracket(one) * total.bracket(total)))
    assert same(rx.element(one, total, normalize="source"), bare / one.bracket(one))
    assert same(rx.rate(one, total), -rx.element(one, total))
    with pytest.raises(ValueError, match="normalize"):
        rx.element(one, total, normalize="target")
    # R keeps the coherence order (it is invariant under rotation about the field), also without the option
    plus, minus = s.I(1, "+"), s.I(1, "-")
    assert rx.rate(plus, minus) == 0 and same(rx.rate(s.I(1, "x")), rx.rate(plus))
    # elements between operators of the same order and different frequency are dropped by secular=True
    unlike, pair_rx = pair()
    pair_rx.add(sd.dipolar("L", "S", b))
    lp, sp_ = unlike.I("L", "+"), unlike.I("S", "+")
    assert pair_rx.rate(lp, sp_) != 0 and pair_rx.rate(lp, sp_, secular=True) == 0
    assert not same(pair_rx.rate(lp + sp_), pair_rx.rate(lp + sp_, secular=True))
    assert same(pair_rx.rate(lp + sp_, secular=True), (pair_rx.rate(lp) + pair_rx.rate(sp_)) / 2)


def test_the_relaxation_matrix_agrees_with_the_superoperator():
    s, rx = pair()
    delta = sp.Symbol("delta", real=True)
    rx.add(sd.dipolar("L", "S", b), sd.csa("L", delta=delta, axis=(sp.pi / 5, 0)))
    basis = sd.cartesian_product_basis(s)
    numbers = {b: 1.3, delta: 0.7}
    tau = sd.rotational_diffusion(sp.Rational(1, 2))
    frame = {sp.Symbol("omega_L", real=True): 1.0, sp.Symbol("omega_S", real=True): 3.7}
    matrix = np.array(rx.matrix(basis, J=tau).subs(numbers).subs(frame), dtype=complex)
    assert np.allclose(matrix[0], 0) and np.allclose(matrix[:, 0], 0)  # the unit operator does not relax
    direct = rx.superoperator(J=tau).numeric({**numbers, **frame}, basis)
    assert np.allclose(direct, matrix)
    # the secular part is Hermitian for real spectral densities, and nothing grows under it
    secular = np.array(rx.matrix(basis, J=tau, secular=True).subs(numbers).subs(frame), dtype=complex)
    assert np.allclose(secular, secular.T.conj()) and not np.allclose(matrix, matrix.T.conj())
    assert np.all(np.linalg.eigvalsh(secular) < 1e-12)


def test_tables_of_rates_between_named_operators():
    s = SpinSystem({"H1": 1 / 2, "H2": 1 / 2, "H3": 1 / 2})
    wh = sp.Symbol("omega_H", real=True)
    rx = Relaxation(s, dict.fromkeys(("H1", "H2", "H3"), wh))
    corners = {"H1": 0, "H2": 2 * sp.pi / 3, "H3": 4 * sp.pi / 3}
    for first, second in (("H1", "H2"), ("H2", "H3"), ("H1", "H3")):
        chord = sp.Matrix(
            [sp.cos(corners[second]) - sp.cos(corners[first]), sp.sin(corners[second]) - sp.sin(corners[first]), 0]
        )
        rx.add(sd.dipolar(first, second, b, axis=tuple(chord)))
    table = rx.table({"Fz": s.I(None, "z"), "S12": s.dot("H1", "H2"), "S23": s.dot("H2", "H3")})
    assert table.names == ["Fz", "S12", "S23"] and table.matrix.shape == (3, 3)
    assert same(table[0, 0], sp.Rational(3, 5) * b**2 * (J(wh) + 4 * J(2 * wh)))  # twice the rate of a pair
    assert table[0, 1] == 0 and table[1, 2] != 0 and same(table[1, 2], table[2, 1])
    assert "Fz <- Fz" in repr(table) and r"\leftarrow" in table._repr_latex_()
    unnamed = rx.table([s.I("H1", "z"), s.I("H2", "z")])
    assert same(unnamed[0, 1], rx.cross_relaxation("H1", "H2")) and "I_{H1z}" in unnamed._repr_latex_()
    assert same(rx.cross_relaxation("H1", ["H2", "H3"]), rx.rate(s.I("H1", "z"), s.I(["H2", "H3"], "z")))


def test_a_general_interaction_from_its_parts():
    s = SpinSystem(1)
    c = sp.Symbol("c", real=True)
    item = sd.interaction(
        "field", lambda system: {1: {m: system.T(1, 1, m) for m in (1, 0, -1)}}, {1: {0: c}}, motion="m"
    )
    rx = Relaxation(s).add(item)
    assert same(rx.R1(1), Relaxation(s).add(sd.random_field(1, c, motion="m")).R1(1))
    assert item.hamiltonian(s).equals(c * s.I(1, "z")) and "ranks=[1]" in repr(item)
    parts = sd.frequency_components(s.I(1, "x"), {1: w})
    assert set(parts) == {w, -w} and (parts[w] - s.I(1, "+") / 2).terms == {}


# ---------------------------------------------------------------------------------- Spynach
def test_three_protons_agree_with_the_numerical_redfield_superoperator_of_spynach():
    """An independent numerical implementation: rates of a triangle of protons, cross-correlation included."""
    spynach = pytest.importorskip("spynach")
    coordinates = np.array([[0.0, 0.0, 0.0], [1.8, 0.0, 0.0], [0.7, 1.5, 0.4]])
    tau_c = 2e-9
    inter = {
        "zeeman": {"scalar": [0.0, 0.0, 0.0]},
        "coordinates": coordinates.tolist(),
        "relaxation": ["redfield"],
        "equilibrium": "zero",
        "rlx_keep": "labframe",
        "temperature": 298,
        "tau_c": [[tau_c]],
    }
    system = spynach.create({"isotopes": ["1H", "1H", "1H"], "magnet": 14.1}, inter)
    system = spynach.basis(system, {"formalism": "sphten-liouv", "approximation": "none"})
    dense = spynach.relaxation(system)
    dense = dense.toarray() if hasattr(dense, "toarray") else np.asarray(dense)

    def numeric(bra, ket):
        return -np.vdot(bra, dense @ ket).real / np.sqrt(np.vdot(bra, bra).real * np.vdot(ket, ket).real)

    def state(names, spins):
        return spynach.state(system, list(names), list(spins))

    s = SpinSystem(3)
    larmor = abs(system.basefrqs[0])
    rx = Relaxation(s, {1: larmor, 2: larmor, 3: larmor}, J=sd.rotational_diffusion(tau_c))
    for i, j in ((0, 1), (1, 2), (0, 2)):
        vector = coordinates[j] - coordinates[i]
        r = float(np.linalg.norm(vector)) * 1e-10
        constant = -system.tols.mu0 / (4 * np.pi) * system.gammas[i] * system.gammas[j] * system.tols.hbar / r**3
        rx.add(sd.dipolar(i + 1, j + 1, constant, axis=tuple(vector)))
    z = [s.I(k, "z") for k in (1, 2, 3)]
    three = z[0] @ z[1] @ z[2]
    cases = [
        (z[0], z[0], state(["Lz"], [0]), state(["Lz"], [0])),
        (z[0], z[1], state(["Lz"], [0]), state(["Lz"], [1])),
        (
            z[0] + z[1] + z[2],
            z[0] + z[1] + z[2],
            sum(state(["Lz"], [k]) for k in range(3)),
        )
        * 1,
        (z[0], three, state(["Lz"], [0]), state(["Lz", "Lz", "Lz"], [0, 1, 2])),
        (three, three, state(["Lz", "Lz", "Lz"], [0, 1, 2]), state(["Lz", "Lz", "Lz"], [0, 1, 2])),
        (s.I(1, "+"), s.I(1, "+"), state(["L+"], [0]), state(["L+"], [0])),
    ]
    for case in cases:
        if len(case) == 3:
            case = (*case, case[2])
        ours = float(rx.rate(case[0], case[1]))
        assert ours == pytest.approx(numeric(case[2], case[3]), rel=2e-4, abs=1e-9), case[:2]
    assert abs(float(rx.rate(z[0], three))) > 1e-3  # the cross-correlated rate is not a trivial zero


# ------------------------------------------------------------------ thermal relaxation, equations of motion
def test_thermal_relaxation_keeps_the_gibbs_state():
    beta = sp.Symbol("beta", positive=True)
    w_i, w_s = sp.symbols("omega_I omega_S", positive=True)
    s = sd.SpinSystem(2)
    rx = Relaxation(s, zeeman={1: w_i, 2: w_s}, thermal=True).add(sd.dipolar(1, 2, b), sd.random_field(1, a))

    def gibbs(spin, w):  # exp(−β ω Iz) of one spin-1/2
        return sp.cosh(beta * w / 2) * s.unity() - 2 * sp.sinh(beta * w / 2) * s.I(spin, "z")

    state = gibbs(1, w_i) @ gibbs(2, w_s)
    for observable in (s.I(1, "z"), s.I(2, "z"), 2 * s.I(1, "z") @ s.I(2, "z"), s.unity()):
        element = rx.element(observable, state, normalize=False, secular=True)
        assert sp.simplify(sp.expand(element.rewrite(sp.exp))) == 0
    # the semiclassical superoperator does not keep it, and relaxes the unit operator nowhere
    assert sp.simplify(rx.element(s.I(1, "z"), state, normalize=False, thermal=False)) != 0
    assert rx.element(s.I(1, "z"), s.unity(), thermal=False) == 0


def test_thermal_rates_obey_detailed_balance_and_reduce_to_the_semiclassical_ones():
    beta = sp.Symbol("beta", positive=True)
    s = sd.SpinSystem(1)
    rx = Relaxation(s, zeeman={1: w}, thermal=True).add(sd.random_field(1, a))
    up, down = s.unity() / 2 + s.I(1, "z"), s.unity() / 2 - s.I(1, "z")
    # with H = ω Iz the state m = −1/2 is the lower one: the rate into it is larger by exp(β ω)
    into_lower = rx.element(down, up, normalize=False)
    into_upper = rx.element(up, down, normalize=False)
    assert sp.simplify(into_lower / into_upper - sp.exp(beta * w)) == 0
    plain = Relaxation(s, zeeman={1: w}).add(sd.random_field(1, a))
    for operator in (s.I(1, "z"), s.I(1, "+")):
        assert sp.simplify(rx.rate(operator).subs(beta, 0) - plain.rate(operator)) == 0
    assert (
        sp.simplify(
            rx.rate(s.I(1, "z"), thermal=sp.Rational(1, 3)) - rx.rate(s.I(1, "z")).subs(beta, sp.Rational(1, 3))
        )
        == 0
    )
    with pytest.raises(ValueError, match="dfs"):
        rx.rate(s.I(1, "z"), dfs=True)


def test_thermal_superoperator_agrees_with_the_elements():
    s = sd.SpinSystem(2)
    rx = Relaxation(s, zeeman={1: w, 2: 3 * w}, thermal=True).add(sd.dipolar(1, 2, b))
    superoperator = rx.superoperator()
    for a, source in ((s.I(1, "z"), s.I(2, "z")), (s.I(1, "z"), s.unity()), (s.I(1, "+"), s.I(1, "+"))):
        direct = rx.element(a, source, normalize=False)
        assert sp.simplify(sp.expand(a.bracket(superoperator(source)) - direct)) == 0


def test_equations_of_motion_are_the_solomon_equations():
    s = sd.SpinSystem({"I": sp.Rational(1, 2), "S": sp.Rational(1, 2)})
    w_i, w_s = sp.symbols("omega_I omega_S", positive=True)
    rx = Relaxation(s, zeeman={"I": w_i, "S": w_s}).add(sd.dipolar("I", "S", b))
    equations = rx.equations({"Iz": s.I("I", "z"), "Sz": s.I("S", "z")})
    t = sp.Symbol("t", real=True)
    iz, sz = sp.Function("Iz")(t), sp.Function("Sz")(t)
    rho, sigma = rx.R1("I"), rx.cross_relaxation("I", "S")
    assert equations[0].lhs == sp.Derivative(iz, t)
    assert sp.simplify(equations[0].rhs - (-rho * iz - sigma * sz)) == 0
    assert sp.simplify(equations[1].rhs.coeff(iz) + sigma) == 0
    # operators of different norm: the coefficient is the growth of <A> per unit of <B>
    pair = rx.equations([s.I("I", "z"), 2 * s.I("I", "z") @ s.I("S", "z"), 4 * s.I("S", "z")])
    assert sp.simplify(pair[0].rhs.coeff(sp.Function(str(4 * s.I("S", "z")))(t)) + sigma / 4) == 0
    with pytest.raises(ValueError, match="orthogonal"):
        rx.equations([s.I("I", "z"), s.I("I", "z") + s.I("S", "z")])


def test_slow_motion_limit():
    tau = sp.Symbol("tau_c", positive=True)
    density = sd.rotational_diffusion(tau, slow_motion=True)
    assert density(2, 0) == tau
    assert sp.simplify(density(2, w) - 1 / (w**2 * tau)) == 0
    assert sp.simplify(density(1, w) - 1 / (3 * w**2 * tau)) == 0
    full = sd.rotational_diffusion(tau)(2, w)
    assert sp.limit(full / density(2, w), tau, sp.oo) == 1


def test_tensors_placed_by_numbers_are_fast():
    # trigonometric functions of numbers were simplified for minutes before
    r = sp.Rational
    s = sd.SpinSystem({"H": r(1, 2), "N": 1})
    rx = Relaxation(s, zeeman={"H": w, "N": 2 * w})
    start = time.perf_counter()
    rx.add(
        sd.dipolar("H", "N", r(7, 5), axis=(r(3, 10), r(1, 5))),
        sd.csa("N", delta=r(9, 10), eta=r(2, 5), euler=(r(1, 2), r(7, 10), r(1, 3)), field=w),
        sd.quadrupolar("N", r(23, 10), r(3, 10), euler=(r(1, 5), r(2, 5), r(3, 5))),
    )
    rate = rx.R1("N")
    assert time.perf_counter() - start < 30
    assert not rate.atoms(sp.Dummy)
    axial = Relaxation(s, zeeman={"H": w, "N": 2 * w}).add(sd.quadrupolar("N", r(23, 10), r(3, 10)))
    rx.only("Q(N)")
    # the orientation of a single tensor does not change its rate
    difference = sp.expand(rx.R1("N") - axial.R1("N"))
    densities = [f for f in difference.atoms(sp.Function) if f.func.__name__ == "J"]
    assert len(densities) == 2
    assert all(abs(sp.N(difference.coeff(f).subs(w, 1))) < 1e-12 for f in densities)


def test_transfers_list_what_relaxation_makes_of_an_operator():
    """transfers(a, basis) lists the operators of a basis that a relaxes into, with the rates rate(b, a)."""
    import spyndynamica as sd

    b, delta = sp.symbols("b delta", real=True)
    s = sd.SpinSystem({"H": sp.Rational(1, 2), "C": sp.Rational(1, 2)})
    rx = sd.Relaxation(s).add(sd.dipolar("H", "C", b), sd.csa("C", delta=delta))
    Cz, Hz = s.I("C", "z"), s.I("H", "z")  # noqa: N806
    listed = rx.transfers(Cz)  # the Cartesian product basis for spins-1/2
    assert isinstance(listed, sd.RateList) and listed.source is Cz
    assert sorted(map(str, listed.targets)) == sorted(["ICz", "IHz", "2*IHx ICx", "2*IHy ICy", "2*IHz ICz"])
    basis = sd.cartesian_product_basis(s)
    for operator in basis.operators:
        rate = rx.rate(operator, Cz)
        found = [value for target, value in listed if str(target) == str(operator)]
        assert found == ([] if rate == 0 else [rate])
    rates = {str(target): rate for target, rate in listed}
    assert sp.simplify(rates["ICz"] - rx.R1("C")) == 0
    assert sp.simplify(rates["IHz"] - rx.cross_relaxation("C", "H")) == 0
    assert len(listed) == 5 and listed[0][0] is listed.targets[0] and listed.rates[0] == listed[0][1]
    assert "<-" in repr(listed) and listed._repr_latex_().startswith("$") and r"\leftarrow" in listed._repr_latex_()

    # Without the shielding there is no cross-correlation: only the two magnetisations are left
    rx.off("CSA(C)")
    assert sorted(map(str, rx.transfers(Cz).targets)) == ["ICz", "IHz"]
    # A list of operators in place of a basis; nothing comes of the unit operator
    assert [str(target) for target in rx.transfers(Cz, [Hz, s.I("H", "x")]).targets] == ["IHz"]
    assert len(rx.transfers(s.unity())) == 0 and repr(rx.transfers(s.unity())) == "all rates vanish"
    # Spins above 1/2: the spherical tensor basis
    one = sd.SpinSystem({"D": 1})
    assert len(sd.Relaxation(one).add(sd.quadrupolar("D")).transfers(one.I("D", "z"))) == 1
