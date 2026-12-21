"""Reference numbers for the radical pair of ``docs/radical-pair.md``, computed with RadicalPy.

RadicalPy (L. M. Antill and E. Vatai, J. Chem. Theory Comput. 2024, doi:10.1021/acs.jctc.4c00887,
https://github.com/lmantill/radicalpy, MIT licence) is a Python package for the spin dynamics of radical pairs.
This script builds the pair of the guide (two electrons, one proton on the first radical) in RadicalPy and stores
the singlet probability of the pair at a few times in ``radical_pair_radicalpy.json``, so that the tests need no
RadicalPy. It is run with RadicalPy installed, and needs nothing of Spynach:

    python tests/unit/radicalpy_reference.py

No RadicalPy code is in this repository.

Conventions that connect the two: RadicalPy takes couplings and fields in mT and times in s; its exchange term is
``-J (2 S_A.S_B + 1/2)``, the ``-2 J S_A.S_B`` of the guide up to a constant; its Haberkorn term with rate ``k``
for the singlet is ``-(k/2) {P_S, rho}``; its singlet-triplet dephasing with rate ``k`` lets the coherence
between singlet and triplet decay at ``k``; with ``theta`` it turns the field in the frame of the hyperfine
tensor, where the guide turns the molecule.
"""

from __future__ import annotations

import json
from importlib.metadata import version
from pathlib import Path

import numpy as np

DATA = Path(__file__).parent / "radical_pair_radicalpy.json"
TIMES = np.arange(0.0, 1.0e-6 + 1e-12, 5e-9)  # s
KEEP = slice(0, None, 8)

# Couplings and fields in mT, rate constants in 1/us, the angle in degrees.
CASES = {
    "no field": {"B0": 0.0},
    "earth field": {"B0": 0.05},
    "intermediate field": {"B0": 0.5},
    "exchange": {"B0": 0.05, "J": 0.3},
    "axial hyperfine, field at 40 degrees": {"B0": 0.05, "T": 0.3, "theta": 40.0},
    "equal rates": {"B0": 0.05, "k_S": 1.0, "k_T": 1.0},
    "unequal rates": {"B0": 0.05, "k_S": 2.0, "k_T": 0.5},
    "dephasing": {"B0": 0.05, "k_S": 1.0, "k_T": 1.0, "k_STD": 5.0},
    "axial hyperfine with reaction": {"B0": 0.05, "T": 0.3, "theta": 70.0, "k_S": 2.0, "k_T": 0.5},
    "triplet born": {"B0": 0.05, "k_S": 2.0, "k_T": 0.5, "start": "triplet"},
}
A_ISO = 0.5


def radicalpy_case(B0, J=0.0, T=0.0, theta=None, k_S=0.0, k_T=0.0, k_STD=0.0, start="singlet") -> dict:
    """Singlet and triplet probability of the pair at ``TIMES[KEEP]``, from RadicalPy."""
    import radicalpy as rp
    from radicalpy.data import Hfc, Isotope, Nucleus
    from radicalpy.simulation import State

    tensor = A_ISO * np.eye(3) + T * np.diag([-1.0, -1.0, 2.0])
    proton = Isotope("1H")
    nucleus = Nucleus(proton.gamma_mT, proton.multiplicity, Hfc(tensor.tolist()), "1H")
    molecules = [rp.simulation.Molecule("A", [nucleus]), rp.simulation.Molecule("B")]
    reacting = bool(k_S or k_T or k_STD)
    sim = (rp.simulation.LiouvilleSimulation if reacting else rp.simulation.HilbertSimulation)(molecules)
    angles = {} if theta is None else {"theta": np.radians(theta), "phi": 0.0}
    H = sim.total_hamiltonian(B0=B0, J=J, D=0, hfc_anisotropy=bool(T), **angles)
    if reacting:
        processes = [rp.kinetics.Haberkorn(1e6 * k_S, State.SINGLET), rp.kinetics.Haberkorn(1e6 * k_T, State.TRIPLET)]
        if k_STD:
            processes.append(rp.relaxation.SingletTripletDephasing(1e6 * k_STD))
        sim.apply_liouville_hamiltonian_modifiers(H, processes)
    state = State.SINGLET if start == "singlet" else State.TRIPLET
    rhos = sim.time_evolution(state, TIMES, H)
    return {
        "singlet": sim.product_probability(State.SINGLET, rhos)[KEEP].tolist(),
        "triplet": sim.product_probability(State.TRIPLET, rhos)[KEEP].tolist(),
    }


def stored() -> dict:
    return json.loads(DATA.read_text(encoding="utf-8"))


def main() -> None:
    cases = {name: {"parameters": parameters, **radicalpy_case(**parameters)} for name, parameters in CASES.items()}
    data = {"radicalpy": version("radicalpy"), "times_us": (1e6 * TIMES[KEEP]).tolist(), "cases": cases}
    DATA.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {DATA.name}: {len(cases)} cases, RadicalPy {data['radicalpy']}")


if __name__ == "__main__":
    main()
