"""Coupled manifolds (spynach.manifolds): unitary evolution, decay between manifolds of different size, rate
operators, conservation of the trace and positivity, the generator that cannot be diagonalised, input checks."""

import numpy as np
import pytest
import scipy.linalg as sla

from spynach.manifolds import CoupledManifolds, coupled_manifolds


def random_hermitian(n, rng):
    a = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    return a + a.conj().T


def random_state(n, rng):
    a = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    rho = a @ a.conj().T
    return rho / np.trace(rho).real


def test_one_manifold_without_jumps_is_unitary_evolution():
    rng = np.random.default_rng(1)
    H, rho0 = random_hermitian(4, rng), random_state(4, rng)
    times = np.linspace(0, 2, 7)
    cm = coupled_manifolds({"only": H})
    assert isinstance(cm, CoupledManifolds) and cm.names == ("only",) and cm.dims == (4,)
    rho = cm.evolve({"only": rho0}, times)["only"]
    for t, r in zip(times, rho):
        U = sla.expm(-1j * H * t)
        assert np.allclose(r, U @ rho0 @ U.conj().T, atol=1e-10)


def test_decay_into_a_smaller_manifold():
    """Two excited levels that decay at k into a ground state of one level: exp(-k t) and 1 - exp(-k t)."""
    k = 0.7
    H_e = np.diag([1.0, -1.0])
    jumps = [
        ("excited", "ground", np.sqrt(k) * np.array([[1.0, 0.0]])),
        ("excited", "ground", np.sqrt(k) * np.array([[0.0, 1.0]])),
    ]
    cm = coupled_manifolds({"excited": H_e, "ground": np.zeros((1, 1))}, jumps)
    assert cm.generator.shape == (5, 5)
    times = np.linspace(0, 5, 11)
    plus = np.full((2, 2), 0.5)  # a coherent superposition: its coherence decays at k as well, and oscillates
    rho = cm.evolve({"excited": plus}, times)
    population = cm.population(rho)
    assert np.allclose(population["excited"], np.exp(-k * times))
    assert np.allclose(population["ground"], 1 - np.exp(-k * times))
    assert np.allclose(rho["excited"][:, 0, 1], 0.5 * np.exp(-k * times) * np.exp(-2j * times))
    cm.check(rho)


def test_rate_operator_selects_what_leaves():
    """K^+ K = k P: the states under P leave at k, the others stay, and what arrives is where K puts it."""
    k = 2.0
    K = np.sqrt(k) * np.array([[0, 0, 0], [0, 0, 0], [1, 0, 0]], dtype=complex)  # level 0 -> level 2, same manifold
    cm = coupled_manifolds({"m": np.zeros((3, 3))}, [("m", "m", K)])
    rho0 = np.diag([0.5, 0.3, 0.2])
    times = np.array([0.0, 0.4, 3.0])
    rho = cm.evolve({"m": rho0}, times)["m"]
    assert np.allclose(rho[:, 0, 0], 0.5 * np.exp(-k * times))
    assert np.allclose(rho[:, 1, 1], 0.3)
    assert np.allclose(rho[:, 2, 2], 0.2 + 0.5 * (1 - np.exp(-k * times)))


def test_trace_hermiticity_and_positivity_with_rectangular_jumps():
    rng = np.random.default_rng(7)
    H = {"a": random_hermitian(4, rng), "b": random_hermitian(2, rng), "c": random_hermitian(3, rng)}
    jumps = [
        ("a", "a", rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))),
        ("a", "b", rng.normal(size=(2, 4)) + 1j * rng.normal(size=(2, 4))),
        ("b", "c", rng.normal(size=(3, 2))),
        ("c", "a", 0.5 * rng.normal(size=(4, 3))),
    ]
    cm = coupled_manifolds(H, jumps)
    start = {"a": 0.6 * random_state(4, rng), "c": 0.4 * random_state(3, rng)}
    rho = cm.evolve(start, np.linspace(0, 3, 40))
    cm.check(rho)
    assert np.allclose(sum(cm.population(rho).values()), 1)
    assert set(rho) == {"a", "b", "c"} and rho["b"].shape == (40, 2, 2)
    assert np.allclose(rho["a"][0], start["a"]) and np.allclose(rho["b"][0], 0)
    # the trace functional is a left null vector of the generator
    trace = np.concatenate([np.eye(n).reshape(-1) for n in cm.dims])
    assert np.allclose(trace @ cm.generator, 0, atol=1e-10)


def test_generator_that_cannot_be_diagonalised():
    """A cascade 0 -> 1 -> 2 with equal rates has a Jordan block: populations k t exp(-k t) in the middle."""
    k = 1.3
    cm = coupled_manifolds(
        {"x": np.zeros((1, 1)), "y": np.zeros((1, 1)), "z": np.zeros((1, 1))},
        [("x", "y", np.sqrt(k) * np.ones((1, 1))), ("y", "z", np.sqrt(k) * np.ones((1, 1)))],
    )
    times = np.linspace(0, 4, 9)
    population = cm.population(cm.evolve({"x": np.ones((1, 1))}, times))
    assert np.allclose(population["x"], np.exp(-k * times))
    assert np.allclose(population["y"], k * times * np.exp(-k * times), atol=1e-9)
    assert np.allclose(population["z"], 1 - (1 + k * times) * np.exp(-k * times), atol=1e-9)


def test_stack_and_split_are_inverse():
    rng = np.random.default_rng(3)
    cm = coupled_manifolds({"a": random_hermitian(3, rng), "b": random_hermitian(2, rng)})
    rho = {"a": random_state(3, rng), "b": random_state(2, rng)}
    back = cm.split(cm.stack(rho))
    assert all(np.allclose(back[name], rho[name]) for name in rho)


def test_input_checks():
    H = {"a": np.zeros((2, 2)), "b": np.zeros((1, 1))}
    with pytest.raises(ValueError, match="at least one"):
        coupled_manifolds({})
    with pytest.raises(ValueError, match="square"):
        coupled_manifolds({"a": np.zeros((2, 3))})
    with pytest.raises(ValueError, match="not Hermitian"):
        coupled_manifolds({"a": np.array([[0, 1], [0, 0]])})
    with pytest.raises(ValueError, match="unknown manifold"):
        coupled_manifolds(H, [("a", "c", np.zeros((1, 2)))])
    with pytest.raises(ValueError, match="expected \\(1, 2\\)"):
        coupled_manifolds(H, [("a", "b", np.zeros((2, 1)))])
    with pytest.raises(ValueError, match="source, target, K"):
        coupled_manifolds(H, [("a", "b")])
    cm = coupled_manifolds(H)
    with pytest.raises(ValueError, match="unknown manifolds"):
        cm.stack({"c": np.zeros((1, 1))})
    with pytest.raises(ValueError, match="has shape"):
        cm.stack({"a": np.zeros((3, 3))})
    with pytest.raises(ValueError, match="add up"):
        cm.check({"a": np.eye(2), "b": np.zeros((1, 1))})
    with pytest.raises(ValueError, match="not Hermitian"):
        cm.check({"a": np.array([[1, 1], [0, 0]]), "b": np.zeros((1, 1))})
    with pytest.raises(ValueError, match="negative population"):
        cm.check({"a": np.diag([1.5, -0.5]), "b": np.zeros((1, 1))})
