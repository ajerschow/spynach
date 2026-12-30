"""7Li two-site exchange at equilibrium in Spintropy:
comparison/cases/li_exchange_equilibrium/li_exchange_equilibrium_spinach.m, statement by statement (spin
numbers from zero). Stages: create, basis, hamiltonian, equilibrium, relaxation, trajectory, analysis."""

import numpy as np
import scipy.sparse as sps
from spintropy import (
    assume,
    basis,
    create,
    eeqq2nqi,
    equilibrate,
    equilibrium,
    evolution,
    hamiltonian,
    kinetics,
    lin2lm,
    operator,
    relaxation,
    state,
    step,
    thermalize,
    unit_state,
)


def dense(x):
    return x.toarray() if sps.issparse(x) else np.asarray(x)


def trajan_data(spin_system, traj, prop):
    """The amplitudes that trajan plots, one row per class (the helper of the MATLAB case file)."""
    unit = dense(unit_state(spin_system)).reshape(-1, 1)
    traj = traj - unit @ (unit.conj().T @ traj)
    table = dense(spin_system["bas"]["basis"])
    if prop == "correlation_order":
        orders = (table != 0).sum(axis=1)
        classes = np.setdiff1d(np.unique(orders), [0])
    elif prop == "coherence_order":
        _, m = lin2lm(table)
        orders = np.asarray(m).sum(axis=1)
        classes = np.unique(orders)
    else:
        orders, classes = None, np.arange(spin_system["comp"]["nspins"])
    result = np.zeros((len(classes), traj.shape[1]))
    for n, c in enumerate(classes):
        mask = table[:, c] != 0 if prop == "total_each_spin" else orders == c
        sub = traj[mask, :]
        result[n, :] = np.sqrt((sub * sub.conj()).sum(axis=0).real)
    return result


def run(timer, nsteps_ex=1e6, nsteps_eq=2e5):
    nsteps_ex, nsteps_eq = int(nsteps_ex), int(nsteps_eq)
    sys = {"magnet": 1.93, "isotopes": ["7Li", "7Li"]}

    cq = 30e3
    inter = {"coupling": {"matrix": [[None, None], [None, None]]}}
    inter["coupling"]["matrix"][0][0] = eeqq2nqi(cq, 0, 3 / 2, [0, 0, 0])
    inter["coupling"]["matrix"][1][1] = eeqq2nqi(3 * cq, 0, 3 / 2, [0, 0, 0])

    sigma_iso, delta_sigma, eta = -1, 45, 0
    inter["zeeman"] = {
        "matrix": [
            np.diag(
                [
                    sigma_iso - delta_sigma / 2 * (1 + eta),
                    sigma_iso - delta_sigma / 2 * (1 - eta),
                    sigma_iso + delta_sigma,
                ]
            ),
            np.diag(
                [
                    sigma_iso - 3 * delta_sigma / 2 * (1 + eta),
                    sigma_iso - 3 * delta_sigma / 2 * (1 - eta),
                    sigma_iso + 3 * delta_sigma,
                ]
            ),
        ]
    }

    p_a = 0.95
    p_b = 1 - p_a
    kex = 1e3
    k_ab, k_ba = p_b * kex, p_a * kex
    rates = np.array([[-k_ab, k_ba], [k_ab, -k_ba]])
    concs = equilibrate(rates, np.array([1, k_ab / k_ba]).reshape(-1, 1))
    inter["chem"] = {"parts": [[0], [1]], "rates": rates, "concs": concs}
    inter["temperature"] = 298

    inter["relaxation"] = ["redfield"]
    inter["rlx_keep"] = "secular"
    inter["equilibrium"] = "zero"
    inter["tau_c"] = [1e-9, 1e-9]

    bas = {"formalism": "sphten-liouv", "approximation": "none"}

    with timer.stage("create"):
        spin_system = create(sys, inter)
    with timer.stage("basis"):
        spin_system = basis(spin_system, bas)

    with timer.stage("hamiltonian"):
        H0, _ = hamiltonian(assume(spin_system, "labframe"), "left")
        Lx = operator(spin_system, "Lx", "7Li")
        H, _ = hamiltonian(assume(spin_system, "nmr"))
        K = kinetics(spin_system)
    with timer.stage("equilibrium"):
        rho_eq = equilibrium(spin_system, H0)
        rho_eq_ex = evolution(spin_system, H + 1j * K, None, rho_eq, 1e-5, nsteps_ex, "final")
    with timer.stage("relaxation"):
        R = thermalize(spin_system, relaxation(spin_system), None, None, rho_eq_ex, "IME")
        L0 = H + 1j * R + 1j * K
    with timer.stage("trajectory"):
        rho_pert = step(spin_system, Lx, rho_eq_ex, 0)
        traj_eq = dense(evolution(spin_system, L0, None, rho_pert, 1e-5, nsteps_eq, "trajectory"))

    data = {}
    with timer.stage("analysis"):
        time_eq = np.linspace(0, 1, traj_eq.shape[1])
        rows = [
            dense(state(spin_system, f"T{k},0", "7Li", "chem")).reshape(-1, 1).conj().T @ traj_eq for k in (1, 2, 3)
        ]
        data["tensors"] = np.vstack(rows)
        data["corr_order"] = trajan_data(spin_system, traj_eq, "correlation_order")
        data["coh_order"] = trajan_data(spin_system, traj_eq, "coherence_order")
        data["spin_total"] = trajan_data(spin_system, traj_eq, "total_each_spin")
        unit = dense(state(spin_system, "E", "all")).reshape(-1, 1)
        data["unit_population"] = (unit.conj().T @ dense(rho_eq_ex).reshape(-1, 1)) / np.linalg.norm(unit)
    data["rho_eq"], data["rho_eq_ex"] = dense(rho_eq), dense(rho_eq_ex)
    data["rho_final"], data["time_eq"] = traj_eq[:, -1], time_eq
    return data
