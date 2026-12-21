"""Coupled manifolds (beta): several density matrices joined by jump operators.

A molecule that changes its number of unpaired electrons (an excited state with a triplet next to a radical, and
the ground state with the radical alone), or a spin system that loses or gains a spin in a reaction, has no single
Hilbert space. It is a direct sum of *manifolds*, each with its own Hamiltonian and its own density matrix, and
transitions between them. :func:`coupled_manifolds` builds the generator of the Lindblad equation of such a set:

* inside every manifold ``m``, coherent evolution ``-i [H_m, rho_m]``;
* for every jump ``(source, target, K)``, the operator ``K`` maps the Hilbert space of ``source`` to that of
  ``target`` (it is rectangular when the two differ in size): ``rho_target`` gains ``K rho_source K^+`` and
  ``rho_source`` loses ``-1/2 {K^+ K, rho_source}``. ``K^+ K`` is the rate operator: with ``K^+ K = k P`` the
  states under the projector ``P`` leave at the rate ``k``. A jump with ``source == target`` is an ordinary
  Lindblad term.

The sum of the traces of all manifolds is conserved by construction, and coherences between manifolds are not
kept (a transition is incoherent). Hamiltonians are Hilbert-space matrices in rad/s, as
:func:`spynach.hamiltonian` returns them in the ``zeeman-hilb`` formalism, time is in seconds and a jump operator
carries the square root of a rate, s^-1/2. Any other consistent set of units works as well.

The matrices are dense and the generator has the dimension ``sum of n_m^2``: the module is meant for a few spins
per manifold. For chemical exchange between species of equal size see the ``chem`` fields of
:func:`spynach.create`; this module has no Spinach counterpart. Worked example: ``docs/eisc.md``.

Author: Alexej Jerschow.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import scipy.linalg as sla
import scipy.sparse as sps

__all__ = ["CoupledManifolds", "coupled_manifolds"]


def _dense(matrix) -> np.ndarray:
    return np.asarray(matrix.toarray() if sps.issparse(matrix) else matrix, dtype=complex)


def _vec(rho: np.ndarray) -> np.ndarray:
    return rho.reshape(-1, order="F")  # column stacking: vec(A X B) = kron(B.T, A) vec(X)


@dataclass(frozen=True)
class CoupledManifolds:
    """The generator of a set of manifolds; made by :func:`coupled_manifolds`.

    ``names`` and ``dims`` are the manifolds and the sizes of their Hilbert spaces, and ``generator`` the matrix
    ``G`` of ``d v / dt = G v``, where ``v`` holds the column-stacked density matrices one after the other, in the
    order of ``names``.
    """

    names: tuple[str, ...]
    dims: tuple[int, ...]
    generator: np.ndarray

    def _slices(self) -> dict[str, slice]:
        edges = np.concatenate([[0], np.cumsum(np.square(self.dims))])
        return {name: slice(int(a), int(b)) for name, a, b in zip(self.names, edges[:-1], edges[1:])}

    def stack(self, rho: Mapping[str, np.ndarray]) -> np.ndarray:
        """The state vector of a set of density matrices, ``{name: rho}``; a manifold left out is empty."""
        unknown = set(rho) - set(self.names)
        if unknown:
            raise ValueError(f"unknown manifolds {sorted(unknown)}; the manifolds are {list(self.names)}.")
        v = np.zeros(self.generator.shape[0], dtype=complex)
        for (name, part), n in zip(self._slices().items(), self.dims):
            if name in rho:
                matrix = _dense(rho[name])
                if matrix.shape != (n, n):
                    raise ValueError(f"the density matrix of {name!r} has shape {matrix.shape}, expected {(n, n)}.")
                v[part] = _vec(matrix)
        return v

    def split(self, v: np.ndarray) -> dict[str, np.ndarray]:
        """The density matrices of a state vector, or of an array of state vectors (one per row)."""
        v = np.asarray(v)
        if v.shape[-1] != self.generator.shape[0]:
            raise ValueError(f"the state vector has {v.shape[-1]} elements, expected {self.generator.shape[0]}.")
        out = {}
        for (name, part), n in zip(self._slices().items(), self.dims):
            out[name] = np.swapaxes(v[..., part].reshape(*v.shape[:-1], n, n), -1, -2)  # undo the column stacking
        return out

    def evolve(self, rho: Mapping[str, np.ndarray], times: Sequence[float]) -> dict[str, np.ndarray]:
        """The density matrices at ``times``, from the start ``{name: rho}`` at time zero.

        Returns ``{name: array of shape (len(times), n, n)}``. The generator is diagonalised once; one that
        cannot be diagonalised reliably (a cascade of equal rates, for example) is exponentiated at every time.
        """
        times = np.asarray(times, dtype=float).reshape(-1)
        v0 = self.stack(rho)
        w, V = np.linalg.eig(self.generator)  # GPU: dense eigen-decomposition of the generator
        scale = np.linalg.norm(v0)
        usable = np.linalg.cond(V) < 1e10
        if usable:
            c = np.linalg.solve(V, v0)
            usable = np.linalg.norm(V @ c - v0) <= 1e-8 * scale
        if usable:
            out = (V * c) @ np.exp(np.outer(w, times))  # GPU: all times at once
            out = out.T
        else:
            out = np.array([sla.expm(self.generator * t) @ v0 for t in times])  # GPU: one exponential per time
        return self.split(out)

    def population(self, rho: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        """The trace of every manifold of ``rho`` (a start or the result of :meth:`evolve`): its share of the sample."""
        return {name: np.trace(np.asarray(matrix), axis1=-2, axis2=-1).real for name, matrix in rho.items()}

    def check(self, rho: Mapping[str, np.ndarray], *, total: float = 1.0, atol: float = 1e-7) -> None:
        """Raise ``ValueError`` unless ``rho`` is physical: traces adding up to ``total``, Hermitian, not negative."""
        populations = self.population(rho)
        sums = np.sum(list(populations.values()), axis=0)
        if np.max(np.abs(sums - total)) > atol:
            raise ValueError(f"the traces add up to {np.max(np.abs(sums - total)) + total:.9g}, expected {total:g}.")
        for name, matrices in rho.items():
            matrices = np.asarray(matrices)
            hermitian = np.swapaxes(matrices.conj(), -1, -2)
            if np.max(np.abs(matrices - hermitian), initial=0.0) > atol:
                raise ValueError(f"the density matrix of {name!r} is not Hermitian.")
            lowest = np.linalg.eigvalsh((matrices + hermitian) / 2).min(initial=0.0)
            if lowest < -atol:
                raise ValueError(f"the density matrix of {name!r} has a negative population, {lowest:.3g}.")


def coupled_manifolds(
    hamiltonians: Mapping[str, np.ndarray],
    jumps: Sequence[tuple[str, str, np.ndarray]] = (),
) -> CoupledManifolds:
    """The generator of several manifolds with their Hamiltonians and the jumps inside and between them.

    ``hamiltonians`` is ``{name: H}`` with Hilbert-space matrices (rad/s); ``jumps`` is a list of
    ``(source, target, K)`` with ``K`` of shape ``(n_target, n_source)`` in s^-1/2: ``rho_target`` gains
    ``K rho_source K^+`` and ``rho_source`` loses ``-1/2 {K^+ K, rho_source}``. See the module docstring.

    Returns a :class:`CoupledManifolds`; use ``.evolve({name: rho0}, times)`` to propagate, ``.population`` for
    the share of each manifold and ``.generator`` for the matrix itself.
    """
    if not hamiltonians:
        raise ValueError("give at least one manifold.")
    names = tuple(hamiltonians)
    H = {}
    for name in names:
        matrix = _dense(hamiltonians[name])
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
            raise ValueError(f"the Hamiltonian of {name!r} must be a square matrix, got shape {matrix.shape}.")
        if not np.allclose(matrix, matrix.conj().T, atol=1e-9 * max(1.0, np.abs(matrix).max())):
            raise ValueError(f"the Hamiltonian of {name!r} is not Hermitian.")
        H[name] = matrix
    dims = tuple(H[name].shape[0] for name in names)
    cm = CoupledManifolds(names, dims, np.zeros((sum(n * n for n in dims),) * 2, dtype=complex))
    parts = cm._slices()
    G = cm.generator
    for name, n in zip(names, dims):
        one = np.eye(n)
        G[parts[name], parts[name]] += -1j * (np.kron(one, H[name]) - np.kron(H[name].T, one))  # GPU: -i [H, rho]
    for jump in jumps:
        if len(jump) != 3:
            raise ValueError("a jump is (source, target, K).")
        source, target, K = jump
        for name in (source, target):
            if name not in parts:
                raise ValueError(f"unknown manifold {name!r} in a jump; the manifolds are {list(names)}.")
        K = _dense(K)
        expected = (H[target].shape[0], H[source].shape[0])
        if K.shape != expected:
            raise ValueError(f"the jump from {source!r} to {target!r} has shape {K.shape}, expected {expected}.")
        rate = K.conj().T @ K
        one = np.eye(expected[1])
        G[parts[source], parts[source]] += -0.5 * (np.kron(one, rate) + np.kron(rate.T, one))  # GPU: what leaves
        G[parts[target], parts[source]] += np.kron(K.conj(), K)  # GPU: what arrives, K rho K^+
    return cm
