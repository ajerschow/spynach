"""Reference numbers for ``iserstep``, computed with Spintropy.

Spintropy (A. J. Robertson, https://github.com/angusRobertson/spintropy, MIT licence, ``spintropy-lite`` on PyPI)
is an independent Python translation of Spinach. This script integrates two small problems with its ``iserstep``
and stores the final vectors in ``spynach_spintropy.json``, so that the tests need no Spintropy. It is run with
Spintropy installed, and needs nothing of Spynach:

    python tests/unit/spintropy_reference.py

No Spintropy code is in this repository. The problems are defined here once and used by both sides:

- ``curved``: spin-1 matrices, ``L(t) = Sz + sin(3t) Sx + t cos(5t) Sy``, ``d psi/dt = -1j L psi`` from
  ``(1, 0, 0)`` over 2 s, a Hermitian generator with a curved time dependence;
- ``bloch_maxwell``: the radiation-damped chirped magnetisation of Spinach's ``product_quadratures_2.m``, whose
  generator depends on the state.

The names are Spintropy's. Its ``LG4A`` ends with the commutator of formula (A.1) of Casas and Iserles (J. Phys. A
39, 5445 (2006)), where Spinach 2.13 has another last line; in Spynach ``LG4A`` is Spinach's line and the printed
formula is ``CI4``. ``SPYNACH_NAME`` maps one to the other (see ``docs/spintropy.md``).
"""

from __future__ import annotations

import json
from importlib.metadata import version
from pathlib import Path

import numpy as np

DATA = Path(__file__).parent / "spynach_spintropy.json"
METHODS = ("LG2", "LG4", "LG4A", "RKMK4", "RKMK-DP5")
STEPS = (50, 100)
SPYNACH_NAME = {"LG4A": "CI4"}  # Spintropy's name -> the method of Spynach with the same formula

S1X = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]]) / np.sqrt(2)
S1Y = np.array([[0, -1j, 0], [1j, 0, -1j], [0, 1j, 0]]) / np.sqrt(2)
S1Z = np.diag([1.0, 0.0, -1.0])
CHIRP, R1, R2, RRD = 2 * np.pi * 400, 10.0, 10.0, 40.0
TILT = np.pi * 178 / 180


def curved(t, psi):
    return S1Z + np.sin(3 * t) * S1X + t * np.cos(5 * t) * S1Y


def bloch_maxwell(t, mu):
    linear = np.array([[R2, CHIRP * t, 0], [-CHIRP * t, R2, 0], [0, 0, R1]])
    damping = RRD * np.array([[mu[2], 0, 0], [0, mu[2], 0], [-mu[0], -mu[1], 0]])
    return -1j * (linear + damping)


PROBLEMS = {
    "curved": {"generator": curved, "start": np.array([1.0, 0.0, 0.0], dtype=complex), "duration": 2.0},
    "bloch_maxwell": {
        "generator": bloch_maxwell,
        "start": np.array([np.sin(TILT), 0.0, np.cos(TILT)], dtype=complex),
        "duration": 0.05,
    },
}


def integrate(one_step, problem: str, method: str, nsteps: int) -> np.ndarray:
    """``one_step(generator, t, method, state, dt)`` applied ``nsteps`` times over the duration of the problem."""
    p = PROBLEMS[problem]
    dt, state = p["duration"] / nsteps, p["start"]
    for k in range(nsteps):
        state = np.asarray(one_step(p["generator"], k * dt, method, state, dt)).ravel()
    return state


def stored() -> dict:
    return json.loads(DATA.read_text(encoding="utf-8"))


def main() -> None:
    from spintropy import basis, create, iserstep

    sys = {"magnet": 0, "isotopes": ["G"], "disable": ["hygiene"], "output": "hush"}
    spin_system = create(sys, {"zeeman": {"matrix": [None]}, "coupling": {"matrix": [[None]]}})
    spin_system = basis(spin_system, {"formalism": "sphten-liouv", "approximation": "none"})

    def one_step(generator, t, method, state, dt):
        return iserstep(spin_system, [generator, t, method], state, dt)

    results = {}
    for problem in PROBLEMS:
        for method in METHODS:
            for nsteps in STEPS:
                v = integrate(one_step, problem, method, nsteps)
                results[f"{problem}/{method}/{nsteps}"] = {"real": v.real.tolist(), "imag": v.imag.tolist()}
    out = {"spintropy": version("spintropy-lite"), "numpy": np.__version__, "results": results}
    DATA.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {DATA} ({len(results)} vectors)")


if __name__ == "__main__":
    main()
