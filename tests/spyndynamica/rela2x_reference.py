"""Reference cases for ``spyndynamica.relaxation`` computed with Rela2x.

Rela2x (P. Hilla, J. Vaara, J. Magn. Reson. 372 (2025) 107828, https://github.com/hillaper/Rela2x, MIT
licence) derives the relaxation superoperator symbolically by another route: matrices of the spherical tensor
operators in Liouville space. This module defines a few spin systems once, builds them in both programs and
compares numbers. ``relaxation_rela2x.json`` holds the Rela2x results, so the tests need no Rela2x; it is
written by

    RELA2X_SRC=<clone of Rela2x>/src PYTHONPATH=src python -m tests.spyndynamica.rela2x_reference 0.0.5

(the argument is the Rela2x version, stored with the data; ``RELA2X_SRC`` is not needed when the package is
installed). No Rela2x code is in this repository.

Conventions that connect the two: an element of Rela2x's matrix between its basis operators ``a_i``, ``a_j`` is
``−(a_i|R|a_j)/(a_j|a_j)`` of ours; its ``substitute_G0`` takes the Cartesian tensors that our interactions
hold; its basis index ``(spin, l, q)`` is our ``T(spin, l, q)``. Its quantum-mechanical theory agrees with our
``thermal`` relaxation for the opposite sign of ``β``: it relaxes a spin with a positive frequency symbol towards
positive ``⟨Sz⟩`` (the Hamiltonian ``−ω Sz``), where ours takes ``Σ ω_i I_iz`` (checked in ``test_relaxation.py``
by the Gibbs state being stationary).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import sympy as sp

import spyndynamica as sd

DATA = Path(__file__).parent / "relaxation_rela2x.json"
R = sp.Rational
TAU = sp.Symbol("tau_c", positive=True)
FREQUENCY = {"1H": R(5, 2), "13C": R(7, 10), "14N": R(3, 10)}
SPIN = {"1H": R(1, 2), "13C": R(1, 2), "14N": sp.Integer(1)}
TAU_VALUE = R(4, 5)
BETA_VALUE = R(3, 5)
SHIELDING_N = sp.Matrix([[R(3, 10), R(1, 5), R(-2, 5)], [R(1, 2), R(-7, 10), R(1, 10)], [R(3, 5), R(-1, 5), R(2, 5)]])
SHIELDING_C = sp.Matrix([[R(1, 5), R(-3, 10), R(1, 10)], [R(1, 10), R(2, 5), R(-1, 5)], [R(-1, 2), R(3, 10), R(-3, 5)]])


def _pair(theory: str = "sc", secular: bool = True, euler: bool = False, subset: str = "all") -> dict:
    """1H and 14N: dipolar coupling, a general shielding tensor and the quadrupolar coupling of the nitrogen."""
    if euler:
        shielding = dict(
            delta=R(9, 10),
            eta=R(2, 5),
            euler=(R(1, 2), R(7, 10), R(1, 3)),
            antisymmetric=(R(1, 5), R(-3, 10), R(1, 2)),
        )
    else:
        shielding = dict(tensor=SHIELDING_N)
    return dict(
        isotopes=["1H", "14N"],
        like=False,
        build=lambda w: [
            sd.dipolar(1, 2, R(7, 5), axis=(R(3, 10), R(1, 5))),
            sd.csa(2, field=w[1], **shielding),
            sd.quadrupolar(2, R(23, 10), R(3, 10), euler=(R(1, 5), R(2, 5), R(3, 5))),
        ],
        mechanisms={"CSA": ("1L", [0, 1], [1, 2]), "Q": ("1Q", [0, 1], [2]), "DD": ("2", [[0, 1], [0, 0]], [2])},
        tensors={"DD12": "DD(1,2)", "CSA2": "CSA(2)", "Q2": "Q(2)"},
        theory=theory,
        secular=secular,
        subset=subset,
    )


def _like_pair() -> dict:
    """Two protons with the same frequency and their dipolar coupling."""
    return dict(
        isotopes=["1H", "1H"],
        like=True,
        build=lambda w: [sd.dipolar(1, 2, R(7, 5), axis=(R(2, 5), R(1, 10)))],
        mechanisms={"DD": ("2", [[0, 1], [0, 0]], [2])},
        tensors={"DD12": "DD(1,2)"},
        theory="sc",
        secular=True,
        subset="all",
    )


def _three() -> dict:
    """1H, 13C and 14N: three dipolar couplings, two shielding tensors, one quadrupolar coupling."""
    return dict(
        isotopes=["1H", "13C", "14N"],
        like=False,
        build=lambda w: [
            sd.dipolar(1, 2, R(7, 5), axis=(R(3, 10), R(1, 5))),
            sd.dipolar(1, 3, R(3, 5), axis=(R(6, 5), R(-2, 5))),
            sd.dipolar(2, 3, R(-4, 5), axis=(R(1, 2), R(7, 5))),
            sd.csa(2, SHIELDING_C, field=w[1]),
            sd.csa(3, SHIELDING_N, field=w[2]),
            sd.quadrupolar(3, R(23, 10), R(3, 10), euler=(R(1, 5), R(2, 5), R(3, 5))),
        ],
        mechanisms={
            "CSA": ("1L", [0, 1, 1], [1, 2]),
            "Q": ("1Q", [0, 0, 1], [2]),
            "DD": ("2", [[0, 1, 1], [0, 0, 1], [0, 0, 0]], [2]),
        },
        tensors={
            "DD12": "DD(1,2)",
            "DD13": "DD(1,3)",
            "DD23": "DD(2,3)",
            "CSA2": "CSA(2)",
            "CSA3": "CSA(3)",
            "Q3": "Q(3)",
        },
        theory="sc",
        secular=True,
        subset="longitudinal",
    )


CASES = {
    "like_pair_dd": _like_pair,
    "pair_dd_csa_q": _pair,
    "pair_dd_csa_q_nonsecular": lambda: _pair(secular=False, subset="zero_quantum"),
    "pair_dd_csa_q_euler": lambda: _pair(euler=True, subset="zero_quantum"),
    "pair_dd_csa_q_thermal": lambda: _pair(theory="qm", subset="zero_quantum"),
    "three_spins_longitudinal": _three,
}


def _keep(index: list, subset: str) -> bool:
    """Whether a basis operator, a list of ``(spin, l, q)``, belongs to the subset that is compared."""
    if subset == "all":
        return True
    if subset == "zero_quantum":
        return sum(q for _, _, q in index) == 0
    return all(q == 0 for _, _, q in index)  # "longitudinal"


def frequencies(case: dict) -> list[sp.Symbol]:
    """One frequency symbol per spin; like spins share theirs."""
    names = ["H"] * len(case["isotopes"]) if case["like"] else [f"{i + 1}" for i in range(len(case["isotopes"]))]
    return [sp.Symbol(f"omega_{name}", positive=True) for name in names]


def build(case: dict) -> tuple[sd.SpinSystem, sd.Relaxation, dict]:
    """The spin system, our relaxation object and the values of its symbols."""
    isotopes = case["isotopes"]
    system = sd.SpinSystem({i + 1: SPIN[isotope] for i, isotope in enumerate(isotopes)})
    w = frequencies(case)
    thermal = -BETA_VALUE if case["theory"] == "qm" else False  # the sign: see the module docstring
    relaxation = sd.Relaxation(
        system, zeeman={i + 1: w[i] for i in range(len(w))}, J=sd.rotational_diffusion(TAU), thermal=thermal
    )
    relaxation.add(*case["build"](w))
    values = {w[i]: FREQUENCY[isotope] for i, isotope in enumerate(isotopes)}
    values[TAU] = TAU_VALUE
    return system, relaxation, values


def ours(case: dict, indices: list) -> np.ndarray:
    """Our matrix in Rela2x's form, ``−(a_i|R|a_j)/(a_j|a_j)``, between the operators of ``indices``."""
    system, relaxation, values = build(case)
    operators = []
    for index in indices:
        operator = system.unity()
        for spin, rank, q in index:
            operator = operator @ system.T(spin, rank, q)
        operators.append(operator)
    matrix = relaxation.matrix(operators, normalize=False, secular=case["secular"])
    elements = np.array(matrix.subs(values).evalf(30), dtype=complex)
    norms = np.array([complex(sp.N(op.bracket(op))) for op in operators]).real
    return -elements / norms[None, :]


def theirs(case: dict) -> tuple[list, np.ndarray]:
    """The basis indices and the matrix of Rela2x for a case (needs Rela2x)."""
    import matplotlib

    matplotlib.use("Agg")
    import rela2x

    _, relaxation, values = build(case)
    rela2x.set_verbose(False)
    rela2x.set_relaxation_theory(case["theory"])
    try:
        result = rela2x.relaxation_superoperator(
            case["isotopes"], case["mechanisms"], keep_non_secular=not case["secular"]
        )
        result.to_isotropic_rotational_diffusion()
        tensors = {}
        for label, name in case["tensors"].items():
            parts = relaxation._interactions[name].cartesian
            tensors[label] = sum(parts.values(), sp.zeros(3, 3)).subs(values)
        result.substitute_G0(tensors)
        numbers = {}
        for symbol in result.symbols_in:
            text = str(symbol)
            if text == "\\tau_c":
                numbers[symbol] = TAU_VALUE
            elif text in ("hbar", "T"):
                numbers[symbol] = {"hbar": BETA_VALUE, "T": 1}[text]
            elif text == "k_B":
                numbers[symbol] = 1
            else:
                isotope = text.removeprefix("\\omega_{").removesuffix("}")
                numbers[symbol] = FREQUENCY[isotope]
        matrix = np.array(result.op.subs(numbers).evalf(30), dtype=complex)
        indices = [[list(map(int, item)) for item in index] for index in result.basis_indices]
    finally:
        rela2x.set_relaxation_theory("sc")
    keep = [i for i, index in enumerate(indices) if _keep(index, case["subset"])]
    return [indices[i] for i in keep], matrix[np.ix_(keep, keep)]


def stored() -> dict:
    return json.loads(DATA.read_text(encoding="utf-8"))


def main(version: str) -> None:
    if os.environ.get("RELA2X_SRC"):
        sys.path.insert(0, os.environ["RELA2X_SRC"])
    out = {"rela2x": version, "cases": {}}
    for name, make in CASES.items():
        indices, matrix = theirs(make())
        out["cases"][name] = {
            "indices": indices,
            "real": [[float(f"{x:.15g}") for x in row] for row in matrix.real],
            "imag": [[float(f"{x:.15g}") for x in row] for row in matrix.imag],
        }
        print(f"{name}: {len(indices)} operators")
    DATA.write_text(json.dumps(out, separators=(",", ":")) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
