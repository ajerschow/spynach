"""Product quadratures on a radiation-damped chirped oscillator in Spintropy:
comparison/cases/product_quadratures_2/product_quadratures_2_spinach.m, statement by statement.
Stages: reference, benchmark."""

import numpy as np
from spintropy import basis, create, euler2dcm, iserstep


def run(timer, np_ref=2**12, grids=10):
    np_ref, grids = int(np_ref), int(grids)
    cr = 2 * np.pi * 400
    r1 = r2 = 10
    rrd = 40

    # The ghost spin of the MATLAB case file, which carries the tolerances
    sys = {"magnet": 0, "isotopes": ["G"], "disable": ["hygiene"]}
    inter = {"zeeman": {"matrix": [None]}, "coupling": {"matrix": [[None]]}}
    spin_system = create(sys, inter)
    spin_system = basis(spin_system, {"formalism": "sphten-liouv", "approximation": "none"})

    def G(t, mu):
        return -1j * np.array([[r2, cr * t, 0], [-cr * t, r2, 0], [0, 0, r1]]) - 1j * rrd * np.array(
            [[mu[2], 0, 0], [0, mu[2], 0], [-mu[0], -mu[1], 0]]
        )

    mu0 = np.asarray(euler2dcm(0, np.pi * 178 / 180, 0)) @ np.array([0.0, 0.0, 1.0])

    with timer.stage("reference"):
        dt_ref = 0.5 / (np_ref - 1)
        mu_traj = np.zeros((3, np_ref), dtype=complex)
        mu_traj[:, 0] = mu0
        for n in range(1, np_ref):
            mu_traj[:, n] = np.asarray(
                iserstep(spin_system, [G, (n - 1) * dt_ref, "RKMK-DP8"], mu_traj[:, n - 1], dt_ref)
            ).ravel()
        mu_ref = mu_traj[:, -1]

    points = np.ceil(2 ** np.linspace(8, 11, grids)).astype(int)
    methods = ["PWCL", "LG2", "LG4", "LG4A", "RKMK4", "RKMK-DP5", "RKMK-DP8"]
    bench = np.zeros((len(points), len(methods)))
    with timer.stage("benchmark"):
        for k, count in enumerate(points):
            dt = 0.5 / (count - 1)
            for m, method in enumerate(methods):
                mu = mu0.astype(complex)
                for n in range(1, count):
                    mu = np.asarray(iserstep(spin_system, [G, (n - 1) * dt, method], mu, dt)).ravel()
                bench[k, m] = np.linalg.norm(mu - mu_ref) / np.linalg.norm(mu_ref)

    if not np.any(mu_traj.imag):
        mu_traj = mu_traj.real
    return {"mu_traj": mu_traj, "np": points, "bench": bench}
