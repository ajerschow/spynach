"""'LG4A' (the last line of Spinach's iserstep.m) and 'CI4' (the last line printed by Casas and Iserles) of
Spynach's iserstep on the model of Spinach's product_quadratures_2.m, a chirped magnetisation with radiation
damping, from the grids of that example down to much finer ones. Error at the end of 0.5 s against an adaptive
Runge-Kutta reference, relative; the signed error of the z component shows where the error of 'LG4A' changes sign.

    PYTHONPATH=src python comparison/spintropy/lg4a_ci4_benchmark.py          (repository root; a few minutes)

Writes lg4a_ci4_benchmark.json next to this file."""

import json
import pathlib

import numpy as np
from scipy.integrate import solve_ivp

import spynach
from spynach.propagation import iserstep

CHIRP, R1, R2, RRD = 2 * np.pi * 400, 10.0, 10.0, 40.0
TILT = np.pi * 178 / 180
MU0 = np.array([np.sin(TILT), 0.0, np.cos(TILT)], dtype=complex)
DURATION = 0.5
STEPS = [256, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536]


def generator(t, mu):
    linear = np.array([[R2, CHIRP * t, 0], [-CHIRP * t, R2, 0], [0, 0, R1]])
    damping = RRD * np.array([[mu[2], 0, 0], [0, mu[2], 0], [-mu[0], -mu[1], 0]])
    return -1j * (linear + damping)


def main():
    spin_system = spynach.create({"isotopes": ["1H"], "magnet": 0.0}, {})
    spin_system = spynach.basis(spin_system, {"formalism": "sphten-liouv", "approximation": "none"})
    solution = solve_ivp(
        lambda t, mu: -1j * generator(t, mu) @ mu, (0, DURATION), MU0, method="DOP853", rtol=3e-14, atol=1e-16
    )
    reference = solution.y[:, -1]
    out = {"spynach": spynach.__version__, "steps": STEPS, "methods": {}}
    for method in ("LG4A", "CI4"):
        errors, signed = [], []
        for n in STEPS:
            dt, mu = DURATION / n, MU0
            for k in range(n):
                mu = iserstep(spin_system, generator, k * dt, method, mu, dt)
            errors.append(float(np.linalg.norm(mu - reference) / np.linalg.norm(reference)))
            signed.append(float((mu - reference)[2].real))
        orders = [None] + [float(np.log2(a / b)) for a, b in zip(errors, errors[1:])]
        out["methods"][method] = {"error": errors, "order": orders, "z_error": signed}
        print(f"\n{method}\n  steps      error   order   z error")
        for n, e, o, z in zip(STEPS, errors, orders, signed):
            print(f"  {n:5d}  {e:.3e}  {'' if o is None else format(o, '5.2f'):>5}   {z:+.1e}")
    path = pathlib.Path(__file__).parent / "lg4a_ci4_benchmark.json"
    path.write_text(json.dumps(out, indent=1) + "\n")


if __name__ == "__main__":
    main()
