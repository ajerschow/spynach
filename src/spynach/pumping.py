"""Pumping (beta): a continuous supply of spin order, as a term of the relaxation superoperator.

A sample that is hyperpolarised continuously (optical pumping, dynamic nuclear polarisation, parahydrogen, flow of
fresh sample) receives spin order at a rate that does not depend on the order it already has. In Liouville space
a constant source is a linear term that acts on the unit state, the device of the inhomogeneous master equation
(:func:`spynach.thermalize` with ``'IME'``): with the unit state at coefficient 1 in the state vector,
``d rho / dt = ... + r sigma`` is the matrix ``r |sigma><unit|``. :func:`pumping` builds such terms for any
target states, one rate per target, in three forms:

* ``'state'`` (default): first order towards the target, ``d c / dt = k (1 - c)`` for the coefficient ``c`` of
  ``rho`` along the target state, and nothing else is touched. The pumped order saturates at the target.
* ``'turnover'``: replacement of the sample, ``d rho / dt = -k (rho - rho_target)`` with ``rho_target`` the unit
  state plus the sum of the targets: every other state decays at ``k`` (flow, exchange with a polarised pool).
* ``'source'``: the bare source ``d rho / dt = r sigma``. The level it reaches is set by relaxation alone,
  ``r / R``, and can leave the physical range; use it when the supply is known as a rate.

With the unit state at coefficient 1 a spin 1/2 of polarisation ``p`` is ``2 p`` times its ``Lz`` state.
``'turnover'`` keeps a physical state physical; ``'state'`` and ``'source'`` do not guarantee it (the source is
unbounded, and ``'state'`` keeps pushing when the Hamiltonian carries the pumped order into other states).

The result ``P`` adds to the relaxation superoperator, ``L0 = H + 1j * (R + P)``; thermalise ``R`` before adding
it (:func:`spynach.thermalize` refuses a matrix that already acts on the unit state). The starting state must
carry the unit state, ``unit_state(spin_system) + ...``: without it the pump multiplies zero. With
:func:`spynach.radiation_damping` this gives a RASER, see ``docs/raser.md``. Spinach has ``unit_state.m``; the
pump has no Spinach counterpart.

Author: Alexej Jerschow. The RASER implementation was done in coordination with Thomas Theis and his research
group (UC Davis).

Spinach authors, by original file (headers of Spinach 2.13; see docs/spinach-credits.md):
  unit_state.m: Ilya Kuprov, Dmitry Savostyanov
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import scipy.sparse as sps

from spynach.system import SpinSystem
from spynach.utilities import Matrix

__all__ = ["pumping", "unit_state"]

MODES = ("state", "turnover", "source")


def unit_state(spin_system: SpinSystem) -> Matrix:
    """The unit state in the current formalism (port of ``unit_state.m``).

    ``sphten-liouv``: the vector with coefficient 1 on the first basis state, ``T(0,0)`` of every spin;
    ``zeeman-hilb``: the unit matrix. Add it to a starting state that a source term is to act on
    (:func:`pumping`, :func:`spynach.thermalize`).

    Spinach authors (unit_state.m): Ilya Kuprov, Dmitry Savostyanov.
    """
    if spin_system.basis is None:
        raise ValueError("basis set information is missing, run basis() before calling this function.")
    formalism = spin_system.basis.formalism
    if formalism == "sphten-liouv":
        _check_unit_first(spin_system)
        rho = np.zeros(spin_system.basis.nstates, dtype=complex)
        rho[0] = 1
        return rho
    if formalism == "zeeman-hilb":
        return sps.eye_array(spin_system.basis.nstates, dtype=complex, format="csr")
    raise NotImplementedError(f"unit_state() is not ported for the {formalism} formalism.")


def _check_unit_first(spin_system: SpinSystem) -> None:
    if np.any(np.asarray(spin_system.basis.basis[0]) != 0):
        raise ValueError("the first basis state is not the unit state.")


def _vector(target: Matrix, nstates: int) -> np.ndarray:
    v = np.asarray(target.toarray() if sps.issparse(target) else target, dtype=complex).reshape(-1)
    if v.size != nstates:
        raise ValueError(f"a target state has {v.size} elements, the basis {nstates} states.")
    if abs(v[0]) > 1e-12 * max(1.0, np.abs(v).max()):
        raise ValueError("a target state must not contain the unit state.")
    if not np.any(v):
        raise ValueError("a target state is zero.")
    return v


def pumping(
    spin_system: SpinSystem,
    targets: Matrix | Sequence[Matrix],
    rates: float | Sequence[float],
    mode: str = "state",
) -> sps.csr_array:
    """The superoperator of a continuous supply of spin order (beta); add it to the relaxation superoperator.

    ``targets`` is a state or a list of states (``sphten-liouv`` vectors, for instance
    ``-spynach.state(spin_system, 'Lz', '1H')`` for inverted Zeeman order or a singlet state), ``rates`` one rate
    in s^-1 per target (a single number is used for all). ``mode``:

    * ``'state'``: ``k (|target><unit| - |target><target| / <target|target>)``, the component of the state along
      the target approaches the target at ``k``;
    * ``'turnover'``: ``-k (1 - |unit + sum of targets><unit|)``, the whole state is replaced at ``k`` (one rate);
    * ``'source'``: ``r |target><unit|``, a source of ``r`` times the target per second.

    The unit state must have coefficient 1 in the state that is propagated (:func:`unit_state`); the result has
    no row on the unit state, so that coefficient is kept. In ``'state'`` mode the targets should be mutually
    orthogonal if each is to follow its own rate.

    Author: Alexej Jerschow.
    """
    if spin_system.basis is None:
        raise ValueError("basis set information is missing, run basis() before calling this function.")
    if spin_system.basis.formalism != "sphten-liouv":
        raise NotImplementedError("pumping() needs the sphten-liouv formalism: a source acts on the unit state.")
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, not {mode!r}.")
    _check_unit_first(spin_system)
    n = spin_system.basis.nstates
    if sps.issparse(targets) or isinstance(targets, np.ndarray):
        targets = [targets]
    vectors = [_vector(target, n) for target in targets]
    if not vectors:
        raise ValueError("at least one target state is needed.")
    k = np.broadcast_to(np.asarray(rates, dtype=float).reshape(-1), (len(vectors),)).copy()
    if not np.all(np.isfinite(k)) or np.any(k < 0):
        raise ValueError("rates must be finite and non-negative.")
    if mode == "turnover" and np.ptp(k) > 0:
        raise ValueError("'turnover' replaces the whole state: give one rate.")

    def on_unit(vector: np.ndarray) -> sps.csr_array:
        rows = np.flatnonzero(vector)
        return sps.csr_array((vector[rows], (rows, np.zeros(rows.size, dtype=int))), shape=(n, n))

    P = sps.csr_array((n, n), dtype=complex)
    if mode == "turnover":
        decay = sps.diags_array(np.r_[0.0, np.ones(n - 1)].astype(complex), format="csr")
        return (k[0] * (on_unit(sum(vectors)) - decay)).tocsr()
    for rate, vector in zip(k, vectors):
        P = P + rate * on_unit(vector)
        if mode == "state":
            ket = sps.csr_array(vector.reshape(-1, 1))
            P = P - (rate / np.vdot(vector, vector).real) * (ket @ ket.conj().T)
    return P.tocsr()
