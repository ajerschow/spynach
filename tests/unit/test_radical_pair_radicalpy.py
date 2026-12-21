"""The radical pair of docs/radical-pair.md against RadicalPy (Antill and Vatai, doi:10.1021/acs.jctc.4c00887).

The stored probabilities come from RadicalPy (``radicalpy_reference.py`` says how and lists the conventions);
ours are computed here with the functions of the guide, whose blocks are run as they stand.
"""

import re
from pathlib import Path

import numpy as np
import pytest

from tests.unit import radicalpy_reference as reference

GUIDE = Path(__file__).resolve().parents[2] / "docs" / "radical-pair.md"
STORED = reference.stored()


@pytest.fixture(scope="module")
def guide() -> dict:
    ns: dict = {}
    blocks = re.findall(r"^```python\n(.*?)^```$", GUIDE.read_text(encoding="utf-8"), flags=re.S | re.M)
    for block in blocks[:3]:  # the spin system, the states, the reaction
        exec(compile(block, str(GUIDE), "exec"), ns)
    return ns


def ours(guide: dict, B0, J=0.0, T=0.0, theta=0.0, k_S=0.0, k_T=0.0, k_STD=0.0, start="singlet"):
    _, H = guide["pair"](B0=B0, J=J, T=T, theta=np.radians(theta))
    model = guide["reaction"](H, k_S, k_T, k_STD)
    rho0 = guide["SINGLET_BORN"] if start == "singlet" else guide["TRIPLET_BORN"]
    rho = model.evolve({"pair": rho0}, STORED["times_us"])["pair"]
    return [np.einsum("ij,tji->t", guide[P], rho).real for P in ("P_S", "P_T")]


def test_every_case_is_stored():
    assert set(STORED["cases"]) == set(reference.CASES)
    assert STORED["radicalpy"]
    assert all(STORED["cases"][name]["parameters"] == reference.CASES[name] for name in reference.CASES)


@pytest.mark.parametrize("name", sorted(reference.CASES))
def test_probabilities_agree_with_radicalpy(guide, name):
    entry = STORED["cases"][name]
    expected = np.array([entry["singlet"], entry["triplet"]])
    assert np.ptp(expected[0]) > 0.2  # the case has dynamics
    singlet, triplet = ours(guide, **entry["parameters"])
    np.testing.assert_allclose([singlet, triplet], expected, atol=2e-6)
