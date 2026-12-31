"""Convergence order and norm conservation of iserstep's LG4A, LG4 and RKMK4 on a generator with curved time
dependence: spin-1 matrices, L(t) = Sz + sin(3t) Sx + t cos(5t) Sy, d psi/dt = -1j L(t) psi from (1, 0, 0) over
2 s, against an adaptive Runge-Kutta reference. lg4a_order_spinach.m is the same for Spinach's own function.

    PYTHONPATH=src python comparison/spintropy/lg4a_order.py spynach          (repository root)
    SPINTROPY_CACHE=$PWD/cache .venv/bin/python lg4a_order.py spintropy       (this folder)
    ... lg4a_order.py forms       the last line of formula (A.1) of Casas and Iserles (2006) and the form
                                  of Spinach 2.13's iserstep.m, written out here with scipy.linalg.expm

Results go to lg4a_order-<side>.json next to this file. In Spynach 'LG4A' is the form of Spinach and 'CI4' the
form of the paper; in Spintropy 'LG4A' is the form of the paper."""

import json
import pathlib
import sys

import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import expm

SX = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]]) / np.sqrt(2)
SY = np.array([[0, -1j, 0], [1j, 0, -1j], [0, 1j, 0]]) / np.sqrt(2)
SZ = np.diag([1.0, 0.0, -1.0])
T, Y0 = 2.0, np.array([1, 0, 0], complex)
GRIDS = [25, 50, 100, 200, 400, 800, 1600]


def L(t, rho=None):
    return SZ + np.sin(3 * t) * SX + t * np.cos(5 * t) * SY


def form_step(paper):
    def one(method, t, y, h):
        def A(t, y):
            return -1j * L(t)

        k1 = h * A(t, y)
        Q1 = k1
        k2 = h * A(t + h / 2, expm(0.5 * Q1) @ y)
        Q2 = k2 - k1
        k3 = h * A(t + h / 2, expm(0.5 * Q1 + 0.25 * Q2) @ y)
        Q3 = k3 - k2
        k4 = h * A(t + h, expm(Q1 + Q2) @ y)
        Q4 = k4 - 2 * k2 + k1
        c = Q1 @ Q2 - Q2 @ Q1
        k5 = h * A(t + h / 2, expm(0.5 * Q1 + 0.25 * Q2 + Q3 / 3 - Q4 / 24 - c / 48) @ y)
        Q5 = k5 - k2
        k6 = h * A(t + h, expm(Q1 + Q2 + 2 * Q3 / 3 + Q4 / 6 - c / 6) @ y)
        Q6 = k6 - 2 * k2 + k1
        X = Q2 - Q3 + Q5 + 0.5 * Q6
        last = (Q1 @ X - X @ Q1) if paper else (Q1 @ Q2 - X @ Q1)
        return expm(Q1 + Q2 + 2 * Q5 / 3 + Q6 / 6 - last / 6) @ y

    return one


def main(side):
    if side == "spynach":
        import spynach
        from spynach.propagation import iserstep

        ss = spynach.basis(
            spynach.create({"isotopes": ["1H"], "magnet": 0.0}, {}),
            {"formalism": "sphten-liouv", "approximation": "none"},
        )
        columns = {
            m: (lambda method, t, y, h: np.asarray(iserstep(ss, L, t, method, y, h)).ravel())
            for m in ("LG4A", "CI4", "RKMK4", "LG4")
        }
        version = spynach.__version__
    elif side == "spintropy":
        import spintropy
        from spintropy import basis, create, iserstep

        ss = create(
            {"magnet": 0, "isotopes": ["G"], "disable": ["hygiene"], "output": "hush"},
            {"zeeman": {"matrix": [None]}, "coupling": {"matrix": [[None]]}},
        )
        ss = basis(ss, {"formalism": "sphten-liouv", "approximation": "none"})
        columns = {
            m: (lambda method, t, y, h: np.asarray(iserstep(ss, [L, t, method], y, h)).ravel())
            for m in ("LG4A", "RKMK4", "LG4")
        }
        version = spintropy.__version__
    else:
        columns = {"paper form (A.1)": form_step(True), "Spinach form": form_step(False)}
        version = "own transcription"
    ref = solve_ivp(lambda t, y: -1j * L(t) @ y, (0, T), Y0, method="DOP853", rtol=1e-13, atol=1e-15).y[:, -1]
    out = {"side": side, "version": version, "grids": GRIDS, "methods": {}}
    for name, fn in columns.items():
        errs, norms = [], []
        for n in GRIDS:
            h, y = T / n, Y0.copy()
            for i in range(n):
                y = fn(name, i * h, y, h)
            errs.append(float(np.linalg.norm(y - ref)))
            norms.append(float(abs(np.linalg.norm(y) - 1)))
        orders = [None] + [float(np.log2(a / b)) for a, b in zip(errs, errs[1:])]
        out["methods"][name] = {"error": errs, "order": orders, "norm_error": norms}
        print(f"\n{side} {version}: {name}\n  steps      error   order   | |rho| - 1")
        for n, e, o, d in zip(GRIDS, errs, orders, norms):
            print(f"  {n:5d}  {e:.3e}  {'' if o is None else format(o, '5.2f'):>5}   {d:.1e}")
    (pathlib.Path(__file__).parent / f"lg4a_order-{side}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
