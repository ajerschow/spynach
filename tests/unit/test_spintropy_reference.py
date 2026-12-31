"""``iserstep`` against Spintropy, an independent Python translation of Spinach (A. J. Robertson, MIT licence).

The stored vectors come from Spintropy (``spintropy_reference.py`` says how and defines the two problems); ours are
computed here. This is a check that does not go through our own reading of ``iserstep.m``. Spintropy's ``LG4A`` is
the printed formula of Casas and Iserles, which is ``CI4`` in Spynach; Spynach's ``LG4A`` is the line of Spinach.
"""

import numpy as np
import pytest

import spynach
from spynach.propagation import iserstep
from tests.unit import spintropy_reference as reference

STORED = reference.stored()


@pytest.fixture(scope="module")
def one_step():
    spin_system = spynach.create({"isotopes": ["1H"], "magnet": 0.0}, {})
    spin_system = spynach.basis(spin_system, {"formalism": "sphten-liouv", "approximation": "none"})
    return lambda generator, t, method, state, dt: iserstep(spin_system, generator, t, method, state, dt)


def test_every_case_is_stored():
    expected = {f"{p}/{m}/{n}" for p in reference.PROBLEMS for m in reference.METHODS for n in reference.STEPS}
    assert set(STORED["results"]) == expected
    assert STORED["spintropy"]


@pytest.mark.parametrize("problem", list(reference.PROBLEMS))
@pytest.mark.parametrize("method", reference.METHODS)
def test_final_vector_agrees_with_spintropy(one_step, problem, method):
    for nsteps in reference.STEPS:
        entry = STORED["results"][f"{problem}/{method}/{nsteps}"]
        theirs = np.array(entry["real"]) + 1j * np.array(entry["imag"])
        ours = reference.integrate(one_step, problem, reference.SPYNACH_NAME.get(method, method), nsteps)
        assert np.linalg.norm(ours - theirs) <= 1e-12 * np.linalg.norm(theirs), (problem, method, nsteps)
