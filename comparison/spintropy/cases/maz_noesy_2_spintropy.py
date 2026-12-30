"""Methylaziridine NOESY with scalar relaxation in Spintropy: comparison/cases/maz_noesy_2/maz_noesy_2_spinach.m,
statement by statement (spin numbers from zero). Stages: create, basis, liquid/noesy, processing."""

import numpy as np
from numpy.fft import fft, fftshift
from spintropy import apodisation, basis, create, liquid, noesy, state

SHIELDING = [
    [[32.7075, 6.1977, -3.6061], [3.3757, 29.2462, -0.8672], [-6.8603, -3.1603, 29.2097]],  # H3
    [[27.5505, -0.4604, -3.9670], [2.4491, 30.8072, 3.5941], [0.0951, 5.9399, 33.5623]],  # H2
    [[27.8325, -1.3662, -3.4664], [-0.3195, 23.8084, -0.9356], [1.9567, -0.5013, 39.0966]],  # H4
    [[257.9722, 16.9286, -28.3305], [22.7951, 157.2701, 18.5357], [-13.8903, -20.6605, 275.1264]],  # N
    [[28.3494, 3.7981, -3.9745], [-1.0065, 31.8697, -4.2119], [-1.1997, -10.1395, 38.9642]],  # HN
    [[33.2953, 4.3402, 0.8099], [3.3922, 29.9675, 1.2225], [-0.7891, 0.1926, 26.6461]],  # Me
    [[33.2302, -4.7306, 1.2366], [-3.6419, 30.0443, -1.1180], [-0.3469, -0.7420, 26.5551]],  # Me
    [[31.4875, 0.1078, -2.9339], [0.1534, 27.9566, 0.6704], [-3.2188, 0.7748, 35.7251]],  # Me
]
COORDINATES = [
    [-1.812977, -1.098554, 0.444452],
    [-0.842255, -1.116468, -1.122812],
    [0.176983, -0.023347, 1.610045],
    [-0.907675, 0.811819, -0.038237],
    [-0.590140, 1.188036, -0.936471],
    [2.093648, 0.832363, 0.088912],
    [2.084298, -0.944150, 0.159225],
    [1.387021, -0.108214, -1.250363],
]


def run(timer, npoints=256, zerofill=1024):
    sys = {"magnet": 11.75, "isotopes": ["1H", "1H", "1H", "14N", "1H", "1H", "1H", "1H"]}
    n = 8

    expt_shift = [1.3, 1.7, 1.9, 0.0, 0.1, 1.2, 1.2, 1.2]
    matrices = []
    for k in range(n):
        m = np.array(SHIELDING[k])
        m = m - np.eye(3) * np.trace(m) / 3
        matrices.append(np.eye(3) * expt_shift[k] - m)
    inter = {"zeeman": {"matrix": matrices}}

    inter["coupling"] = {"matrix": [[None] * n for _ in range(n)], "scalar": [[None] * n for _ in range(n)]}
    inter["coupling"]["matrix"][3][3] = (
        np.array([[-1.2932, 0.6251, 1.8700], [0.6251, 1.7170, -2.3127], [1.8700, -2.3127, -0.4238]]) * 1e6
    )
    for (a, b), value in {
        (1, 2): -11.6, (1, 3): 5.5, (1, 5): 7.5, (2, 5): 12.7, (3, 6): 4.5,
        (3, 7): 4.5, (3, 8): 4.5, (4, 1): 4.4, (4, 3): 5.2, (4, 5): 44.8,
    }.items():  # fmt: skip
        inter["coupling"]["scalar"][a - 1][b - 1] = value
    inter["coordinates"] = [np.array(c) for c in COORDINATES]

    sys["tols"] = {"inter_cutoff": 2.0, "prox_cutoff": 4.0}
    sys["disable"] = ["krylov"]

    bas = {"formalism": "sphten-liouv", "approximation": "IK-2", "prox_level": 4, "connectivity": "scalar_couplings"}

    inter["relaxation"] = ["redfield", "SRFK", "SRSK"]
    inter["equilibrium"] = "zero"
    inter["srsk_sources"] = 3  # spin 4 of the MATLAB file
    inter["tau_c"] = [25e-12]
    inter["rlx_keep"] = "kite"
    inter["srfk_tau_c"] = [[1.0, 1e-3]]
    inter["srfk_mdepth"] = [[None] * n for _ in range(n)]
    for a in (1, 2, 3):
        inter["srfk_mdepth"][a - 1][4] = 15.0

    with timer.stage("create"):
        spin_system = create(sys, inter)
    with timer.stage("basis"):
        spin_system = basis(spin_system, bas)

    parameters = {
        "spins": ["1H"],
        "offset": 500,
        "sweep": [1400, 1400],
        "tmix": 2.0,
        "npoints": [npoints, npoints],
        "zerofill": [zerofill, zerofill],
        "axis_units": "ppm",
        "rho0": state(spin_system, "Lz", "1H"),
    }
    with timer.stage("liquid/noesy"):
        fid = liquid(spin_system, noesy, parameters, "nmr")
    data = {"fid_cos": np.array(fid["cos"]), "fid_sin": np.array(fid["sin"])}

    with timer.stage("processing"):
        cos = apodisation(spin_system, fid["cos"], [["cos"], ["cos"]])
        sin = apodisation(spin_system, fid["sin"], [["cos"], ["cos"]])
        f1_cos = np.real(fftshift(fft(cos, zerofill, axis=0), axes=0))
        f1_sin = np.real(fftshift(fft(sin, zerofill, axis=0), axes=0))
        f1_states = f1_cos - 1j * f1_sin
        data["spectrum"] = fftshift(fft(f1_states, zerofill, axis=1), axes=1)
    return data
