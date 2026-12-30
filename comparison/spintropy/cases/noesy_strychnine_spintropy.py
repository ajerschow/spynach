"""NOESY of strychnine in Spintropy: comparison/cases/noesy_strychnine/noesy_strychnine_spinach.m, statement
by statement. Stages: create, basis, liquid/noesy, processing (the plot is left out)."""

import numpy as np
from numpy.fft import fft, fftshift
from spintropy import apodisation, basis, create, liquid, noesy, strychnine


def run(timer, npoints=512, zerofill=2048):
    sys, inter = strychnine(["1H"])
    sys["magnet"] = 5.9

    bas = {"formalism": "sphten-liouv", "approximation": "IK-2", "connectivity": "scalar_couplings", "prox_level": 3}

    inter["relaxation"] = ["redfield"]
    inter["equilibrium"] = "IME"
    inter["temperature"] = 298
    inter["rlx_keep"] = "kite"
    inter["tau_c"] = [200e-12]

    sys["enable"] = ["greedy"]
    sys["disable"] = ["krylov"]
    sys["tols"] = {"prox_cutoff": 4.0}

    with timer.stage("create"):
        spin_system = create(sys, inter)
    with timer.stage("basis"):
        spin_system = basis(spin_system, bas)

    parameters = {
        "tmix": 0.5,
        "offset": 1200,
        "sweep": [2500, 2500],
        "npoints": [npoints, npoints],
        "zerofill": [zerofill, zerofill],
        "spins": ["1H"],
        "axis_units": "ppm",
        "needs": ["rho_eq"],
    }
    with timer.stage("liquid/noesy"):
        fid = liquid(spin_system, noesy, parameters, "nmr")
    data = {"fid_cos": np.array(fid["cos"]), "fid_sin": np.array(fid["sin"])}

    with timer.stage("processing"):
        cos = apodisation(spin_system, fid["cos"], [["sqcos"], ["sqcos"]])
        sin = apodisation(spin_system, fid["sin"], [["sqcos"], ["sqcos"]])
        f1_cos = np.real(fftshift(fft(cos, zerofill, axis=0), axes=0))
        f1_sin = np.real(fftshift(fft(sin, zerofill, axis=0), axes=0))
        f1_states = f1_cos - 1j * f1_sin
        data["spectrum"] = fftshift(fft(f1_states, zerofill, axis=1), axes=1)
    return data
