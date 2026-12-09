"""``spyndynamica.relaxation`` against Rela2x (Hilla and Vaara, J. Magn. Reson. 372 (2025) 107828).

The stored matrices come from Rela2x 0.0.5 (``rela2x_reference.py`` says how); the last test runs Rela2x itself
when it is installed and is skipped otherwise.
"""

import numpy as np
import pytest

from tests.spyndynamica import rela2x_reference as reference

STORED = reference.stored()


def _matrix(entry: dict) -> np.ndarray:
    return np.array(entry["real"]) + 1j * np.array(entry["imag"])


def test_every_case_is_stored():
    assert set(STORED["cases"]) == set(reference.CASES)
    assert STORED["rela2x"]


@pytest.mark.parametrize("name", sorted(reference.CASES))
def test_matrix_agrees_with_rela2x(name):
    entry = STORED["cases"][name]
    expected = _matrix(entry)
    assert np.abs(expected).max() > 0.1 and np.count_nonzero(np.abs(expected) > 1e-9) > len(expected)
    ours = reference.ours(reference.CASES[name](), entry["indices"])
    np.testing.assert_allclose(ours, expected, atol=1e-12, rtol=1e-12)


def test_the_cases_differ_from_each_other():
    # the non-secular, thermal and Euler-angle cases test something the plain case does not
    plain = STORED["cases"]["pair_dd_csa_q"]
    position = {tuple(map(tuple, index)): i for i, index in enumerate(plain["indices"])}
    for name in ("pair_dd_csa_q_nonsecular", "pair_dd_csa_q_thermal", "pair_dd_csa_q_euler"):
        entry = STORED["cases"][name]
        rows = [position[tuple(map(tuple, index))] for index in entry["indices"]]
        assert not np.allclose(_matrix(entry), _matrix(plain)[np.ix_(rows, rows)], atol=1e-6), name


def test_installed_rela2x_gives_the_stored_matrices():
    pytest.importorskip("rela2x")
    name = "pair_dd_csa_q"
    indices, matrix = reference.theirs(reference.CASES[name]())
    assert indices == STORED["cases"][name]["indices"]
    np.testing.assert_allclose(matrix, _matrix(STORED["cases"][name]), atol=1e-12)
