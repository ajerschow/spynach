"""Zero-field spectrum of PF6- in Spintropy: comparison/cases/zulf_pf6_1d/zulf_pf6_1d_spinach.m, statement by
statement (spin numbers from zero). Stages: create, basis, hamiltonian, operators, pulse, acquisition,
processing."""

from pathlib import Path

import numpy as np
import scipy.sparse as sps
from numpy.fft import fft, fftshift
from spintropy import apodisation, assume, basis, create, evolution, hamiltonian, operator, spin, state

REPO = Path(__file__).resolve().parents[3]


def dense(x):
    return x.toarray() if sps.issparse(x) else np.asarray(x)


def run(timer, npoints=4 * 4096, zerofill=4 * 4096, rho_file=None):
    rho_file = rho_file or REPO / "user_ml" / "rho_adiabatic_drop.csv"
    sys = {"magnet": 2.7e-6, "enable": ["greedy"], "isotopes": ["31P"] + ["19F"] * 6}

    j_pf, r_pf = 710, 1.6
    scalar = [[None] * 7 for _ in range(7)]
    for k in range(1, 7):
        scalar[0][k] = j_pf
    inter = {"coupling": {"scalar": scalar}}
    inter["coordinates"] = [
        r_pf * np.array(c, dtype=float)
        for c in ([0, 0, 0], [-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 1, 0], [0, 0, -1], [0, 0, 1])
    ]

    bas = {"formalism": "sphten-liouv", "approximation": "none"}

    inter["relaxation"] = ["redfield"]
    inter["equilibrium"] = "dibari"
    inter["temperature"] = 298
    inter["rlx_keep"] = "labframe"
    inter["tau_c"] = [0.065e-9]

    with timer.stage("create"):
        spin_system = create(sys, inter)
    with timer.stage("basis"):
        spin_system = basis(spin_system, bas)
    with timer.stage("hamiltonian"):
        H, _ = hamiltonian(assume(spin_system, "labframe"), "comm")

    text = Path(rho_file).read_text().replace("i", "j")  # MATLAB writes the imaginary unit as i
    rho = np.array([complex(v) for v in text.replace(",", "\n").split()]).reshape(-1, 1)
    data = {"rho0": rho}

    sweep = 6000
    gamma_f = spin("19F")[1]
    with timer.stage("operators"):
        weights = np.asarray(spin_system["inter"]["gammas"]).ravel() / gamma_f
        coil_x = coil_z = 0
        for n in range(7):
            coil_x = coil_x + weights[n] * (state(spin_system, ["L+"], [n]) + state(spin_system, ["L-"], [n])) / 2
            coil_z = coil_z + weights[n] * state(spin_system, ["Lz"], [n])
        Sy = Sx = 0
        for n in range(spin_system["comp"]["nspins"]):
            lp, lm = operator(spin_system, ["L+"], [n]), operator(spin_system, ["L-"], [n])
            Sy = Sy + weights[n] * (lp - lm) / 2j
            Sx = Sx + weights[n] * (lp + lm) / 2
    data["coil_x"], data["coil_z"] = dense(coil_x), dense(coil_z)

    with timer.stage("pulse"):
        rho_pulse = evolution(spin_system, H + gamma_f * 30e-6 * Sy, None, rho, 1e-6, 150, "final")
    data["rho_pulse"] = dense(rho_pulse)

    with timer.stage("acquisition"):
        fid = evolution(spin_system, H, coil_z, rho_pulse, 1 / sweep, npoints - 1, "observable")
    fid = np.asarray(fid)
    data["fid"] = fid

    with timer.stage("processing"):
        fid_ap = apodisation(spin_system, fid - np.mean(fid), [["exp", 1]])
        data["spectrum"] = fftshift(fft(np.asarray(fid_ap).ravel(), zerofill))
    return data
