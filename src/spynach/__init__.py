"""spynach: a Python reimplementation of the Spinach spin dynamics kernel."""

__version__ = "0.10.0"  # keep equal to [project].version in pyproject.toml (tests/unit/test_version.py)

from spynach.assume import assume
from spynach.basis import basis
from spynach.contexts import crystal, liquid, load_grid, powder, singlerot
from spynach.ddf import ddf_time, dipolar_field
from spynach.filters import coherence, correlation, decouple, homospoil
from spynach.hamiltonian import frqoffset, hamiltonian, orientation
from spynach.kinetics import equilibrate, kinetics
from spynach.manifolds import CoupledManifolds, coupled_manifolds
from spynach.operators import operator
from spynach.pathways import relaxation_pathways
from spynach.probe import line_weights, radiation_damping, rd_phase, rd_rate
from spynach.processing import apodisation
from spynach.propagation import evolution, iserstep, krylov, propagator, step
from spynach.pumping import pumping, unit_state
from spynach.reduction import path_trace, reduce, zte
from spynach.relaxation import equilibrium, relaxation, thermalize
from spynach.sequences import acquire, cosy, hsqc, noesy
from spynach.states import state, stateinfo, trajan
from spynach.system import Chemistry, SpinSystem, create, dilute, kill_spin
from spynach.utilities import hdot

__all__ = [
    "Chemistry",
    "CoupledManifolds",
    "SpinSystem",
    "acquire",
    "apodisation",
    "assume",
    "basis",
    "coherence",
    "correlation",
    "cosy",
    "coupled_manifolds",
    "create",
    "crystal",
    "ddf_time",
    "decouple",
    "dilute",
    "dipolar_field",
    "equilibrate",
    "equilibrium",
    "evolution",
    "frqoffset",
    "hamiltonian",
    "hdot",
    "homospoil",
    "hsqc",
    "iserstep",
    "line_weights",
    "kill_spin",
    "kinetics",
    "krylov",
    "liquid",
    "load_grid",
    "noesy",
    "operator",
    "orientation",
    "path_trace",
    "powder",
    "propagator",
    "pumping",
    "radiation_damping",
    "rd_phase",
    "rd_rate",
    "reduce",
    "relaxation",
    "relaxation_pathways",
    "singlerot",
    "state",
    "stateinfo",
    "step",
    "thermalize",
    "trajan",
    "unit_state",
    "zte",
]
