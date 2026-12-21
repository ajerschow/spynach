"""The model of docs/eisc.md: what its blocks compute, against the predictions the text makes.

The guide's blocks are run as they stand (without the plotting blocks) and the names they define are checked here,
since guides carry no assert statements.
"""

import re
from pathlib import Path

import numpy as np
import pytest

GUIDE = Path(__file__).resolve().parents[2] / "docs" / "eisc.md"
PLOTS = re.compile(r"\bplot_\w+\(")


@pytest.fixture(scope="module")
def model() -> dict:
    ns: dict = {}
    for block in re.findall(r"^```python\n(.*?)^```$", GUIDE.read_text(encoding="utf-8"), flags=re.S | re.M):
        if not PLOTS.search(block):
            exec(compile(block, str(GUIDE), "exec"), ns)
    return ns


def test_states_and_exchange(model):
    U, labels = model["U"], model["LABELS"]
    assert np.allclose(U.conj().T @ U, np.eye(8))
    total = np.diag(U.conj().T @ model["total_spin_squared"] @ U).real
    assert np.allclose(total, [0.75] * 4 + [3.75] * 4)
    J = model["J_TR"]
    assert np.allclose(np.diag(model["symmetric"]).real, [0, 0, 2 * J, 2 * J, -J, -J, -J, -J])
    assert np.isclose(model["V"], np.sqrt(3) / 2 * model["dJ"])
    assert np.allclose(model["antisymmetric"][4:, :2], 0)  # the exchange difference never reaches the quartet
    assert labels[2].startswith("D_T") and labels[4].startswith("Q")


def test_jump_operators(model):
    rate = model["rate_operator"]
    assert np.allclose(rate(model["K_EISC"]), model["P_DS"] / model["TAU_EISC"])
    assert np.allclose(model["P_Q"] @ model["K_EISC"], 0)
    assert np.allclose(rate(model["K_S1"]), model["K_S"] * model["P_DS"])
    assert np.allclose(rate(model["K_RETURN"]), model["K_TD"] * model["P_DT"])
    assert np.allclose(sum(rate(K) for K in model["K_SO"]), model["P_DS"] / model["TAU_EISC"])


def test_levels_against_the_exchange(model):
    levels, share, J = model["levels"], model["quartet_share"], model["J_axis"]
    D, E = model["D_ZFS"], model["E_ZFS"]
    assert np.allclose(levels[0], sorted([-2 * D / 3, D / 3 + E, D / 3 - E]))  # the triplet levels at J_TR = 0
    assert np.allclose(share[0], 2 / 3)  # none of them is a doublet
    assert share[-1][:2].min() > 0.99 and share[-1][2] < 0.01  # sorted into quartet and doublet
    assert abs(levels[-1][2] - 2 * J[-1]) < 0.1 and abs(levels[-1][:2].mean() + J[-1]) < 0.1


def test_the_whole_sequence(model):
    populations, times = model["populations"], model["times"]
    total = sum(populations.values())
    assert np.allclose(total, 1, atol=1e-8)
    assert populations["D_0"][-1] > 0.999
    assert 0.01 < populations["Q"].max() < 0.1  # only what the ZFS mixes in
    assert 1 / model["slow"][0] > 20 / model["K_TD"]  # the quartet is trapped
    sz = model["sz_ground"]
    assert np.abs(sz).max() > 1e-3 and abs(sz[-1]) < 0.02 * np.abs(sz).max()  # a transient polarisation only
    assert 5 < times[np.argmax(np.abs(sz))] < 100


def test_spin_orbit_control(model):
    expectation, newborn = model["expectation"], model["newborn"]
    assert np.isclose(expectation(model["P_Q"], newborn), 2 / 3, atol=1e-6)
    assert np.isclose(expectation(model["P_DT"], newborn), 1 / 3, atol=1e-6)
    assert model["quartet_so"].max() > 10 * model["populations"]["Q"].max()
    final = model["final"]
    assert abs(final(model["control"])) > 100 * abs(final(model["cascade"]))  # a lasting polarisation
