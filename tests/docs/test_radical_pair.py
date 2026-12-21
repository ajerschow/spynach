"""The model of docs/radical-pair.md: what its blocks compute, against the predictions the text makes.

The guide's blocks are run as they stand (without the plotting blocks) and the names they define are checked here,
since guides carry no assert statements.
"""

import re
from pathlib import Path

import numpy as np
import pytest

GUIDE = Path(__file__).resolve().parents[2] / "docs" / "radical-pair.md"
PLOTS = re.compile(r"\bplot_\w+\(")


@pytest.fixture(scope="module")
def model() -> dict:
    ns: dict = {}
    for block in re.findall(r"^```python\n(.*?)^```$", GUIDE.read_text(encoding="utf-8"), flags=re.S | re.M):
        if not PLOTS.search(block):
            exec(compile(block, str(GUIDE), "exec"), ns)
    return ns


def test_projectors_and_jump_operators(model):
    P_S, P_T = model["P_S"], model["P_T"]
    assert np.allclose(P_S @ P_S, P_S) and np.isclose(np.trace(P_S), 2) and np.isclose(np.trace(P_T), 6)
    assert np.allclose(P_S, np.eye(8) / 4 - model["S_A_dot_S_B"])
    rate = model["rate_operator"]
    assert np.allclose(rate(model["singlet_channel"]) + rate(model["triplet_channel"]), 0.7 * P_S + 0.2 * P_T)
    # Inside the pair the jumps are the Haberkorn term, and nothing else.
    H = model["H_earth"]
    G = model["reaction"](H, 0.7, 0.2).generator[:64, :64]
    rho = np.random.default_rng(1).normal(size=(8, 8)) + 0j
    rho = rho + rho.T
    rate_operator = 0.7 * P_S + 0.2 * P_T
    expected = -1j * (H @ rho - rho @ H) - 0.5 * (rate_operator @ rho + rho @ rate_operator)
    assert np.allclose((G @ rho.reshape(-1, order="F")).reshape(8, 8, order="F"), expected)


def test_dephasing_rate(model):
    """The jump sqrt(k/2) (P_S - P_T) lets the singlet-triplet coherence decay at k and keeps the populations."""
    P_S, P_T = model["P_S"], model["P_T"]
    k = 3.0
    cm = model["spynach"].coupled_manifolds(
        {"pair": np.zeros((8, 8))}, [("pair", "pair", np.sqrt(k / 2) * (P_S - P_T))]
    )
    rho0 = np.full((8, 8), 1 / 8, dtype=complex)
    rho = cm.evolve({"pair": rho0}, [0.0, 0.4])["pair"][-1]
    assert np.allclose(P_S @ rho @ P_T, np.exp(-k * 0.4) * P_S @ rho0 @ P_T)
    assert np.allclose(P_S @ rho @ P_S, P_S @ rho0 @ P_S) and np.allclose(P_T @ rho @ P_T, P_T @ rho0 @ P_T)


def test_beats_have_their_closed_forms(model):
    beats = model["beats"]
    assert np.abs(beats["zero"] - model["closed_zero"]).max() < 1e-10
    assert np.abs(beats["strong"] - model["closed_strong"]).max() < 1e-4  # 1 T is not infinite
    assert beats["earth"].mean() < 0.45  # below both limits, 5/8 and 1/2
    assert np.all(np.diff(model["product"]) > -1e-12) and 0.2 < model["product"][-1] < model["yield_solved"][0]


def test_yields(model):
    k, a = model["K"], model["OMEGA_A"]
    assert np.isclose(sum(model["yield_solved"]), 1, atol=1e-12)
    assert np.isclose(model["yield_solved"][0], model["yield_evolved"], atol=1e-9)
    assert np.isclose(model["yield_zero"], 5 / 8 + 3 / 8 * k**2 / (k**2 + a**2), atol=1e-12)
    assert np.isclose(model["yield_field"][-1], 1 / 2 + 1 / 2 * k**2 / (k**2 + a**2 / 4), atol=1e-4)
    # Equal rate constants: the yield is k times the integral of p_S(t) exp(-k t) of the pair that does not react.
    H = model["H_earth"]
    w, V = np.linalg.eigh(H)
    c = V.conj().T @ model["SINGLET_BORN"] @ V
    q = V.conj().T @ model["P_S"] @ V
    gaps = w[:, None] - w[None, :]
    integral = (c * q.T * k / (k + 1j * gaps)).sum().real
    assert np.isclose(model["yield_solved"][0], integral, atol=1e-6)
    # A triplet-born pair: the yields of the two starts are tied by the maximally mixed state.
    singlet_born = model["singlet_yield"](0.05)
    triplet_born = model["singlet_yield"](0.05, start=model["TRIPLET_BORN"])
    assert np.isclose(singlet_born / 4 + 3 * triplet_born / 4, 1 / 4, atol=1e-10)


def test_field_dependence(model):
    fields, curve = model["field_axis"], model["yield_field"]
    dip = int(np.argmin(curve))
    assert 0.03 < fields[dip] < 0.3 and curve[dip] < curve[-1] - 0.05 < model["yield_zero"] - 0.1  # low-field effect
    assert abs(curve[-1] - curve[-10]) < 2e-3  # saturated
    short = model["yield_field_short"]
    assert abs(short[model["at_earth"]] - model["singlet_yield"](0.0, k=20.0)) < 0.02  # too short-lived for 50 uT
    exchange = model["yield_field_exchange"]
    assert exchange[0] > 0.95 and abs(model["exchange_dip"] - 2.0) < 0.2 and exchange.min() < 0.8  # dip at 2J
    # Without a hyperfine coupling the field does nothing.
    flat = [model["singlet_yield"](B0, a=0.0) for B0 in (0.0, 0.05, 5.0)]
    assert np.allclose(flat, 1.0)


def test_compass(model):
    curves, angles = model["compass_curves"], model["angle_axis"]
    assert np.ptp(curves["isotropic"]) < 1e-10
    full = curves["1 us"]
    assert np.ptp(full) > 0.1
    assert np.allclose(full, full[::-1], atol=1e-10)  # a field and its reverse give the same yield
    assert angles[0] == 0 and angles[-1] == 180
    assert np.ptp(curves["0.1 us"]) < 0.5 * np.ptp(full) and np.ptp(curves["1 us, dephasing 100 /us"]) < 0.5 * np.ptp(
        full
    )


def test_radiofrequency(model):
    rf, H, static = model["radiofrequency_yield"], model["H_earth"], model["static_yield"]
    k, V = model["K_SLOW"], model["V_perpendicular"]
    assert np.isclose(rf(H, 1e-9 * V, 1.4, k, k), static, atol=1e-9)  # no field, no change
    assert abs(model["resonance"] - model["GAMMA"] * model["B_EARTH"]) <= 0.05  # at the Larmor frequency
    assert np.abs(model["rf_perpendicular"] - static).max() > 0.05
    half = int(np.argmin(np.abs(model["frequency_axis"] - 0.7)))  # radical A: total spin 1 of electron and nucleus
    assert static - model["rf_perpendicular"][half] > 0.03 > static - model["rf_perpendicular"][half + 6]
    assert np.abs(model["rf_parallel"] - static).max() < 0.01
    assert abs(rf(H, V, 1.4, k, k, slices=32) - rf(H, V, 1.4, k, k, slices=128)) < 2e-4  # converged in the slices
    # Against a direct integration with a pair born at the start of the cycle (no average over the time of birth).
    from scipy.integrate import solve_ivp

    static_model = model["reaction"](H, 1.0, 1.0)
    v0 = static_model.stack({"pair": model["SINGLET_BORN"]})

    G0 = static_model.generator
    G1 = model["reaction"](H + V, 1.0, 1.0).generator - G0  # the generator is linear in the Hamiltonian

    def rhs(t, v):
        return (G0 + np.cos(2 * np.pi * 1.4 * t) * G1) @ v

    end = solve_ivp(rhs, (0.0, 30.0), v0, rtol=1e-8, atol=1e-10).y[:, -1]
    direct = np.trace(static_model.split(end)["singlet product"]).real
    mean = rf(H, V, 1.4, 1.0, 1.0, slices=128)
    assert abs(direct - mean) < 0.02 and abs(direct - model["yields"](static_model)[0]) > 0.01
