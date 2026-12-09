"""Symbolic Redfield relaxation: rates between operators from declared interactions.

The relaxation superoperator of Bloch, Wangsness and Redfield is built in closed form, in the manner of Kuprov,
Wagner-Rundell and Hore, J. Magn. Reson. 184 (2007) 196: the fluctuating Hamiltonian is a sum of irreducible
spherical tensors, the ensemble average over the orientations is taken by one rule
(``<D(k,m) D*(k',m')> = δ δ g(τ)/(2l + 1)``) and the time integral by another (it gives the spectral density at
the frequency of the operator). An interaction ``μ`` has spin operators ``T(l, m)`` in the laboratory frame and
spatial components ``A(l, k)`` in the molecular frame, with ``H = Σ (−1)^m A(l, −m) T(l, m)``, and

    R ρ = − Σ_{μ ν} Σ_l C_l(μ, ν)/(2l + 1) Σ_m Σ_ω J_l(ω) [T_μ(l, m), [(T_ν(l, m)†)_ω, ρ]],

where ``C_l(μ, ν) = Σ_k A_μ(l, k) A_ν(l, k)*`` and ``X_ω`` is the part of ``X`` with ``[H0, X_ω] = ω X_ω``. The
static Hamiltonian ``H0`` is diagonal in the Zeeman basis (Zeeman terms, and optionally weak couplings
``a Iz Sz``), so the split by frequency is exact and no time variable ever appears. The secular approximation
is not applied unless it is asked for.

This module is an extension: SpinDynamica has phenomenological relaxation only.

Author: Alexej Jerschow.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from itertools import product as cartesian
from typing import Any

import sympy as sp
from sympy.physics.quantum.cg import CG

from spyndynamica.liouville import OperatorBasis
from spyndynamica.operators import Operator
from spyndynamica.rotations import euler_matrix
from spyndynamica.system import SpinSystem

ROTATION = "rotation"
_HALF = sp.Rational(1, 2)
_ROOT2 = sp.sqrt(2)
# v(m) = u(m) . v for a vector v: v(+1) = −(x + iy)/√2, v(0) = z, v(−1) = (x − iy)/√2
_U = {
    1: (-1 / _ROOT2, -sp.I / _ROOT2, sp.S.Zero),
    0: (sp.S.Zero, sp.S.Zero, sp.S.One),
    -1: (1 / _ROOT2, -sp.I / _ROOT2, sp.S.Zero),
}


# ====================================================================================== Cartesian tensors
def symbolic_tensor(name: str, site: Any = None) -> sp.Matrix:
    """A 3 × 3 matrix of nine real symbols ``name_xx``, ``name_xy``, ... (``name_xx^(site)`` with a site)."""
    tag = "" if site is None else f"^({site})"
    return sp.Matrix(3, 3, lambda i, j: sp.Symbol(f"{name}_{'xyz'[i]}{'xyz'[j]}{tag}", real=True))


def _matrix(tensor: Any) -> sp.Matrix:
    m = sp.Matrix(tensor)
    if m.shape != (3, 3):
        raise ValueError("a Cartesian tensor is a 3 x 3 matrix.")
    return m


def isotropic_part(tensor: Any) -> sp.Matrix:
    """The rank-0 part of a 3 × 3 matrix: a third of its trace times unity."""
    m = _matrix(tensor)
    return m.trace() / 3 * sp.eye(3)


def antisymmetric_part(tensor: Any) -> sp.Matrix:
    """The rank-1 part of a 3 × 3 matrix: ``(A − Aᵀ)/2``."""
    m = _matrix(tensor)
    return (m - m.T) / 2


def symmetric_part(tensor: Any) -> sp.Matrix:
    """The rank-2 part of a 3 × 3 matrix: the symmetric part without its trace."""
    m = _matrix(tensor)
    return (m + m.T) / 2 - isotropic_part(m)


_PARTS = {0: isotropic_part, 1: antisymmetric_part, 2: symmetric_part}


def frobenius_norm(tensor: Any) -> sp.Expr:
    """``sqrt(Σ |A_ij|²)`` of a matrix."""
    m = sp.Matrix(tensor)
    return sp.sqrt(sp.expand(sum(sp.conjugate(c) * c for c in m)))


def _spherical(tensor: sp.Matrix, rank: int) -> dict[int, sp.Expr]:
    """The spherical components of rank ``rank`` of a Cartesian tensor, in the conventions of
    :func:`spyndynamica.cartesian_to_spherical`."""
    out = {}
    for m in range(rank, -rank - 1, -1):
        total = sp.S.Zero
        for m1 in (1, 0, -1):
            m2 = m - m1
            if abs(m2) > 1:
                continue
            c = CG(1, m1, 1, m2, rank, m).doit()
            if c != 0:
                total += c * sum(_U[m1][i] * tensor[i, j] * _U[m2][j] for i in range(3) for j in range(3))
        out[m] = sp.expand((-1) ** rank * total)
    return out


def _direction(axis: Any) -> sp.Matrix:
    """A unit vector from polar angles ``(θ, φ)`` or from a vector of three components."""
    axis = tuple(sp.sympify(a) for a in axis)
    if len(axis) == 2:
        theta, phi = axis
        return sp.Matrix([sp.sin(theta) * sp.cos(phi), sp.sin(theta) * sp.sin(phi), sp.cos(theta)])
    if len(axis) != 3:
        raise ValueError("a direction is (theta, phi) or a vector (x, y, z).")
    v = sp.Matrix(axis)
    return v / sp.sqrt(sum(c**2 for c in v))


def _oriented(principal: Sequence[Any], euler: Sequence[Any] | None) -> sp.Matrix:
    tensor = sp.diag(*[sp.sympify(p) for p in principal])
    if euler is None:
        return tensor
    r = euler_matrix(*(sp.sympify(a) for a in euler))
    return r * tensor * r.T


def _axial(strength: Any, axis: Any) -> sp.Matrix:
    """``strength (3 e eᵀ − 1)`` for the unit vector ``e``."""
    e = _direction(axis)
    return sp.sympify(strength) * (3 * e * e.T - sp.eye(3))


def _compact(expr: sp.Expr) -> sp.Expr:
    """A product of tensor components in a short form: trigonometric functions of symbolic angles are
    simplified. Those of numbers are left alone (simplifying them takes minutes and gains nothing)."""
    trig = [f for f in expr.atoms(sp.sin, sp.cos) if f.free_symbols]
    if trig and sp.count_ops(expr) < _TRIG_LIMIT:
        return sp.simplify(sp.trigsimp(expr))
    return expr


def _by_symbols(expr: sp.Expr, symbols: Sequence[sp.Symbol]) -> list[tuple[sp.Expr, sp.Expr]]:
    """``[(monomial in the symbols, coefficient without them)]`` of an expanded expression."""
    gathered: dict[sp.Expr, sp.Expr] = {}
    for term in sp.Add.make_args(expr):
        coefficient, monomial = term.as_independent(*symbols, as_Add=False)
        gathered[monomial] = gathered.get(monomial, sp.S.Zero) + coefficient
    return list(gathered.items())


_TRIG_LIMIT = 2000
_FACTOR_LIMIT = 200


# ====================================================================================== interactions
class Interaction:
    """One fluctuating interaction: spin operators and spatial components per rank, and the motion that
    modulates it. Build it with :func:`dipolar`, :func:`csa`, ..., or with :func:`interaction`."""

    def __init__(
        self,
        name: str,
        spin: Callable[[SpinSystem], dict[int, dict[int, Operator]]],
        spatial: Mapping[int, Mapping[int, Any]],
        *,
        motion: str = ROTATION,
        cartesian: Mapping[int, sp.Matrix] | None = None,
    ):
        self.name = name
        self.motion = motion
        self._spin = spin
        self.spatial = {int(l): {int(m): sp.sympify(c) for m, c in comps.items()} for l, comps in spatial.items()}
        self.cartesian = dict(cartesian or {})

    def __repr__(self) -> str:
        return f"Interaction({self.name!r}, ranks={sorted(self.spatial)}, motion={self.motion!r})"

    @property
    def ranks(self) -> list[int]:
        return sorted(self.spatial)

    def spin_tensors(self, system: SpinSystem) -> dict[int, dict[int, Operator]]:
        """``T(l, m)`` in the laboratory frame, for every rank of the interaction."""
        tensors = self._spin(system)
        return {l: tensors[l] for l in self.spatial}

    def hamiltonian(self, system: SpinSystem) -> Operator:
        """The Hamiltonian when the molecular frame coincides with the laboratory frame."""
        out = system.zero()
        for l, tensors in self.spin_tensors(system).items():
            for m, operator in tensors.items():
                out = out + (-1) ** abs(m) * self.spatial[l].get(-m, sp.S.Zero) * operator
        return out

    def strength(self, other: Interaction | None = None, rank: int = 2) -> sp.Expr:
        """``C_l = Σ_k A(l, k) A'(l, k)*`` of this interaction with itself or with another one."""
        other = self if other is None else other
        if rank not in self.spatial or rank not in other.spatial:
            return sp.S.Zero
        if rank in self.cartesian and rank in other.cartesian:
            a, b = self.cartesian[rank], other.cartesian[rank]
            total = sum(a[i, j] * sp.conjugate(b[i, j]) for i in range(3) for j in range(3))
        else:
            a, b = self.spatial[rank], other.spatial[rank]
            total = sum(a.get(k, 0) * sp.conjugate(b.get(k, 0)) for k in range(-rank, rank + 1))
        return _compact(sp.expand(total))


def interaction(
    name: str,
    spin: Callable[[SpinSystem], dict[int, dict[int, Operator]]],
    spatial: Mapping[int, Mapping[int, Any]],
    *,
    motion: str = ROTATION,
) -> Interaction:
    """An interaction from its parts: ``spin(system)`` returns ``{rank: {m: T(rank, m)}}`` in the laboratory
    frame and ``spatial`` is ``{rank: {k: A(rank, k)}}`` in the molecular frame, with
    ``H = Σ (−1)^m A(l, −m) T(l, m)``."""
    return Interaction(name, spin, spatial, motion=motion)


def _vector(system: SpinSystem, source: Any) -> dict[int, Operator]:
    """The spherical components of a vector operator: a spin, or the field along z (``None``)."""
    if source is None:
        return {1: system.zero(), 0: system.unity(), -1: system.zero()}
    return {m: system.T(source, 1, m) for m in (1, 0, -1)}


def _bilinear(name: str, left: Any, right: Any, tensor: Any, ranks: Iterable[int], motion: str) -> Interaction:
    """``H = Σ_ij A_ij L_i R_j`` for the vector operators ``L`` and ``R`` (spins, or ``None`` for the field)."""
    tensor = _matrix(tensor).applyfunc(sp.sympify)
    parts = {l: _PARTS[l](tensor).applyfunc(sp.expand) for l in ranks}
    parts = {l: part for l, part in parts.items() if any(c != 0 for c in part)}
    spatial = {l: _spherical(part, l) for l, part in parts.items()}

    def spin(system: SpinSystem) -> dict[int, dict[int, Operator]]:
        a, b = _vector(system, left), _vector(system, right)
        out: dict[int, dict[int, Operator]] = {}
        for l in parts:
            out[l] = {}
            for m in range(l, -l - 1, -1):
                total = system.zero()
                for m1 in (1, 0, -1):
                    m2 = m - m1
                    if abs(m2) > 1:
                        continue
                    c = CG(1, m1, 1, m2, l, m).doit()
                    if c != 0 and a[m1] and b[m2]:
                        total = total + c * (a[m1] @ b[m2])
                out[l][m] = total
        return out

    return Interaction(name, spin, spatial, motion=motion, cartesian=parts)


def dipolar(
    first: Any, second: Any, b: Any = None, *, axis: Any = (0, 0), name: str | None = None, motion: str = ROTATION
) -> Interaction:
    """The dipolar coupling ``b (3 (I·e)(S·e) − I·S)`` of two spins along the unit vector ``e``.

    ``axis`` is ``(θ, φ)`` or a vector, in the molecular frame. The same builder serves like and unlike spins
    (the frame of :class:`Relaxation` tells them apart), nuclei and electrons.
    """
    b = sp.Symbol(f"b_{first}{second}", real=True) if b is None else b
    return _bilinear(name or f"DD({first},{second})", first, second, _axial(b, axis), (2,), motion)


def _shielding(
    tensor: Any, delta: Any, eta: Any, euler: Sequence[Any] | None, axis: Any, antisymmetric: Any
) -> sp.Matrix:
    if tensor is not None:
        return _matrix(tensor)
    if delta is None and antisymmetric is None:
        raise ValueError("give tensor=, or delta= (with eta=, and euler= or axis=), or antisymmetric=.")
    delta = 0 if delta is None else delta
    delta, eta = sp.sympify(delta), sp.sympify(eta)
    if axis is not None:
        if eta != 0:
            raise ValueError("axis= places an axially symmetric tensor; use euler= with eta.")
        out = _axial(delta / 2, axis)
    else:
        out = _oriented((-delta * (1 + eta) / 2, -delta * (1 - eta) / 2, delta), euler)
    if antisymmetric is not None:
        x, y, z = (sp.sympify(c) for c in antisymmetric)
        out = out + sp.Matrix([[0, z, -y], [-z, 0, x], [y, -x, 0]])
    return out


def csa(
    spin: Any,
    tensor: Any = None,
    *,
    delta: Any = None,
    eta: Any = 0,
    euler: Sequence[Any] | None = None,
    axis: Any = None,
    antisymmetric: Sequence[Any] | None = None,
    field: Any = 1,
    name: str | None = None,
    motion: str = ROTATION,
) -> Interaction:
    """The anisotropic shielding ``field · Σ σ_iz I_i`` of one spin, symmetric (rank 2) and antisymmetric
    (rank 1) parts.

    Give the full 3 × 3 ``tensor`` in the molecular frame, or the principal values in Haeberlen's form:
    ``delta = σ_zz − σ_iso``, ``eta = (σ_yy − σ_xx)/delta``, oriented by ``euler`` angles or, for ``eta = 0``, with
    its unique axis along ``axis``. ``antisymmetric=(x, y, z)`` adds the antisymmetric part with
    ``σ_yz − σ_zy = 2x`` and cyclic. ``field`` is ``γ B0``; with the default 1 the tensor is in rad/s.
    """
    sigma = sp.sympify(field) * _shielding(tensor, delta, eta, euler, axis, antisymmetric)
    return _bilinear(name or f"CSA({spin})", spin, None, sigma, (1, 2), motion)


def g_anisotropy(
    spin: Any,
    tensor: Any = None,
    *,
    delta: Any = None,
    eta: Any = 0,
    euler: Sequence[Any] | None = None,
    axis: Any = None,
    field: Any = 1,
    name: str | None = None,
    motion: str = ROTATION,
) -> Interaction:
    """The anisotropic Zeeman interaction ``field · Σ g_iz S_i`` of an electron; ``field`` is ``μ_B B0/ħ``.
    The arguments are those of :func:`csa`."""
    g = sp.sympify(field) * _shielding(tensor, delta, eta, euler, axis, None)
    return _bilinear(name or f"G({spin})", spin, None, g, (1, 2), motion)


def hyperfine(
    electron: Any, nucleus: Any, tensor: Any, *, name: str | None = None, motion: str = ROTATION
) -> Interaction:
    """The anisotropic hyperfine coupling ``S·A·I``: the symmetric and antisymmetric parts of ``tensor``
    relax; its isotropic part does not depend on the orientation and belongs to the static Hamiltonian."""
    return _bilinear(name or f"HFC({electron},{nucleus})", electron, nucleus, tensor, (1, 2), motion)


def _second_rank(name: str, spin: Any, tensor: sp.Matrix, motion: str) -> Interaction:
    return _bilinear(name, spin, spin, tensor, (2,), motion)


def quadrupolar(
    spin: Any,
    Cq: Any = None,  # noqa: N803 - the name of the constant
    eta: Any = 0,
    *,
    euler: Sequence[Any] | None = None,
    name: str | None = None,
    motion: str = ROTATION,
) -> Interaction:
    """The quadrupolar coupling of a spin ``I >= 1``,
    ``Cq/(4I(2I − 1)) [3 Iz² − I(I + 1) + η (Ix² − Iy²)]`` in its principal axes, with ``Cq = e²qQ/ħ`` in rad/s."""
    Cq = sp.Symbol(f"C_{spin}", real=True) if Cq is None else sp.sympify(Cq)  # noqa: N806
    eta = sp.sympify(eta)

    return _Quadrupolar(name or f"Q({spin})", spin, Cq, eta, euler, motion)


class _Quadrupolar(Interaction):
    """A quadrupolar coupling: its strength depends on the spin quantum number, known from the spin system."""

    def __init__(self, name: str, spin: Any, Cq: Any, eta: Any, euler: Any, motion: str):  # noqa: N803
        self._args = (spin, Cq, eta, euler)
        self._cache: dict[int, Interaction] = {}
        self._quantum: sp.Rational | None = None
        # the spatial tensor per unit of Cq/(4I(2I − 1)); the factor is applied by bind()
        base = _second_rank(name, spin, _oriented((-(1 - eta), -(1 + eta), 2), euler), motion)
        super().__init__(name, base._spin, base.spatial, motion=motion, cartesian=base.cartesian)
        self._unit = base

    def bind(self, system: SpinSystem) -> Interaction:
        spin, Cq, _, _ = self._args  # noqa: N806
        quantum = system.spins[system.index(spin)][1]
        if quantum < 1:
            raise ValueError(f"spin {spin!r} has I = {quantum}: no quadrupolar coupling.")
        k = Cq / (4 * quantum * (2 * quantum - 1))
        return Interaction(
            self.name,
            self._unit._spin,
            {l: {m: k * c for m, c in comps.items()} for l, comps in self._unit.spatial.items()},
            motion=self.motion,
            cartesian={l: k * part for l, part in self._unit.cartesian.items()},
        )


def zfs(
    spin: Any,
    D: Any = None,  # noqa: N803 - the names of the constants
    E: Any = 0,  # noqa: N803
    *,
    euler: Sequence[Any] | None = None,
    name: str | None = None,
    motion: str = ROTATION,
) -> Interaction:
    """The zero-field splitting ``D (Sz² − S(S + 1)/3) + E (Sx² − Sy²)`` of an electron spin ``S >= 1``."""
    D = sp.Symbol(f"D_{spin}", real=True) if D is None else sp.sympify(D)  # noqa: N806
    E = sp.sympify(E)  # noqa: N806
    return _second_rank(name or f"ZFS({spin})", spin, _oriented((-D / 3 + E, -D / 3 - E, 2 * D / 3), euler), motion)


def curie(
    spin: Any, strength: Any, *, axis: Any = (0, 0), name: str | None = None, motion: str = ROTATION
) -> Interaction:
    """Curie relaxation: the dipolar field of the thermal mean moment of a fast-relaxing electron, a shielding
    tensor ``strength (3 e eᵀ − 1)`` with ``e`` along the electron-nucleus vector. On the same motion as the
    dipolar couplings of the nucleus it cross-correlates with them."""
    return _bilinear(name or f"Curie({spin})", spin, None, _axial(strength, axis), (2,), motion)


def random_field(spin: Any, strength: Any, *, name: str | None = None, motion: str | None = None) -> Interaction:
    """An isotropic random field at one spin, ``H = ω(t)·I`` with ``<ω²> = strength²`` (each component has a
    third of it). Fields on the same motion are fully correlated; those on different motions are not."""
    name = name or f"RF({spin})"
    return Interaction(
        name,
        lambda system: {1: {m: system.T(spin, 1, m) for m in (1, 0, -1)}},
        {1: {0: sp.sympify(strength)}},
        motion=name if motion is None else motion,
    )


def spin_rotation(spin: Any, C: Any = None, *, name: str | None = None, motion: str = "sr") -> Interaction:  # noqa: N803
    """Spin-rotation relaxation of one spin: the coupling ``I·C·J`` to the angular momentum of the molecule, a
    random field with ``<ω²> = C²`` (``C² = C_eff² <J²>``) whose correlation function is that of the angular
    momentum, the motion ``"sr"``."""
    C = sp.Symbol(f"C_{spin}", real=True) if C is None else C  # noqa: N806
    return random_field(spin, C, name=name or f"SR({spin})", motion=motion)


def scalar(first: Any, second: Any, a: Any = None, *, name: str | None = None, motion: str = "exchange") -> Interaction:
    """Scalar relaxation of the first kind: the coupling ``a(t) I·S`` with a fluctuating constant; ``a`` is the
    root mean square of its fluctuation."""
    a = sp.Symbol(f"a_{first}{second}", real=True) if a is None else sp.sympify(a)
    return Interaction(
        name or f"SC({first},{second})",
        lambda system: {0: {0: system.T([first, second], 0, 0)}},
        {0: {0: -sp.sqrt(3) * a}},
        motion=motion,
    )


# ====================================================================================== spectral densities
def rotational_diffusion(tau_c: Any, *, slow_motion: bool = False) -> Callable[[int, Any], sp.Expr]:
    """The spectral densities of isotropic rotational diffusion, ``J_l(ω) = τ_l/(1 + ω² τ_l²)`` with
    ``τ_l = 6 τ_c/(l(l + 1))``: ``τ_c`` is the correlation time of rank 2 and rank 1 has three times that.

    ``slow_motion=True`` gives the limit ``ω τ >> 1``: ``τ_l`` at zero frequency and ``1/(ω² τ_l)`` elsewhere.
    (The limit ``ω τ << 1`` is ``extreme_narrowing=True`` of :class:`Relaxation`.)"""
    tau_c = sp.sympify(tau_c)

    def density(rank: int, omega: Any) -> sp.Expr:
        if rank == 0:
            raise ValueError("rotation does not modulate a rank-0 interaction; give its spectral density.")
        tau = 6 * tau_c / (rank * (rank + 1))
        omega = sp.sympify(omega)
        if slow_motion:
            return tau if omega == 0 else 1 / (omega**2 * tau)
        return tau / (1 + omega**2 * tau**2)

    return density


def _density_name(motion: str, rank: int) -> str:
    if motion == ROTATION:
        return "J" if rank == 2 else f"J_{rank}"
    return f"J_{motion}" if rank == 2 else f"J_{motion}_{rank}"


def _time_name(motion: str, rank: int) -> str:
    return f"tau_{rank}" if motion == ROTATION else f"tau_{motion}_{rank}"


# ====================================================================================== the frame
def _split(operator: Operator, weights: Sequence[sp.Expr]) -> dict[sp.Expr, Operator]:
    """The parts of an operator by ``Σ p_i w_i``, with ``p_i`` the coherence order of spin ``i``."""
    locals_ = operator.system.locals
    half = _HALF
    split = {
        "x": ((1, (("x", half), ("y", sp.I / 2))), (-1, (("x", half), ("y", -sp.I / 2)))),
        "y": ((1, (("x", -sp.I / 2), ("y", half))), (-1, (("x", sp.I / 2), ("y", half)))),
    }
    parts: dict[sp.Expr, dict] = {}
    for key, value in operator.terms.items():
        options = []
        for i, label in enumerate(key):
            order = locals_[i].order(label)
            if order is None:
                options.append(split[label])
            else:
                options.append(((order, ((label, sp.S.One),)),))
        for choice in cartesian(*options):
            frequency = sp.expand(sum(order * weights[i] for i, (order, _) in enumerate(choice)))
            target = parts.setdefault(frequency, {})
            for combo in cartesian(*(expansion for _, expansion in choice)):
                c = value
                for _, factor in combo:
                    c = c * factor
                term = tuple(label for label, _ in combo)
                target[term] = target.get(term, sp.S.Zero) + c
    out = {frequency: Operator(operator.system, terms) for frequency, terms in parts.items()}
    return {frequency: part for frequency, part in out.items() if part}


def _split_matrix(operator: Operator, energies: Sequence[sp.Expr]) -> dict[sp.Expr, Operator]:
    """The parts of an operator by the difference of the energies of the Zeeman states it connects."""
    system = operator.system
    matrix = operator.matrix()
    parts: dict[sp.Expr, sp.Matrix] = {}
    for (row, column), value in matrix.todok().items():
        frequency = sp.expand(energies[row] - energies[column])
        parts.setdefault(frequency, sp.zeros(*matrix.shape))[row, column] = value
    out = {frequency: system.from_matrix(part) for frequency, part in parts.items()}
    return {frequency: part for frequency, part in out.items() if part}


def frequency_components(
    operator: Operator, zeeman: Mapping[Any, Any] | None = None, couplings: Mapping[Any, Any] | None = None
) -> dict[sp.Expr, Operator]:
    """The parts ``X_ω`` of an operator with ``[H0, X_ω] = ω X_ω`` for
    ``H0 = Σ ω_i I_iz + Σ a_ij I_iz I_jz``, as ``{ω: X_ω}``.

    ``zeeman`` maps spin labels to frequencies (a spin left out gets the symbol ``omega_<label>``; spins given
    the same frequency are like spins) and ``couplings`` maps pairs of labels to coupling constants.
    """
    return _Frame(operator.system, zeeman, couplings).components(operator)


class _Frame:
    def __init__(self, system: SpinSystem, zeeman: Mapping[Any, Any] | None, couplings: Mapping[Any, Any] | None):
        self.system = system
        zeeman = dict(zeeman or {})
        for label in zeeman:
            system.index(label)
        self.weights = [
            sp.sympify(zeeman[label]) if label in zeeman else sp.Symbol(f"omega_{label}", real=True)
            for label, _ in system.spins
        ]
        self.couplings = {}
        for pair, value in (couplings or {}).items():
            i, j = (system.index(label) for label in pair)
            self.couplings[(i, j)] = sp.sympify(value)
        self.energies = None
        if self.couplings:
            self.energies = []
            for m in system.quantum_numbers:
                energy = sum(w * mi for w, mi in zip(self.weights, m))
                energy += sum(a * m[i] * m[j] for (i, j), a in self.couplings.items())
                self.energies.append(sp.expand(energy))

    def hamiltonian(self) -> Operator:
        s = self.system
        out = s.zero()
        for (label, _), w in zip(s.spins, self.weights):
            out = out + w * s.I(label, "z")
        for (i, j), a in self.couplings.items():
            out = out + a * (s.I(s.spins[i][0], "z") @ s.I(s.spins[j][0], "z"))
        return out

    def components(self, operator: Operator) -> dict[sp.Expr, Operator]:
        if self.energies is None:
            return _split(operator, self.weights)
        return _split_matrix(operator, self.energies)


# ====================================================================================== the engine
class RateTable:
    """Rates between named operators: ``table.matrix`` is the SymPy matrix, ``table[i, j]`` one element."""

    def __init__(self, names: Sequence[str], latex_names: Sequence[str], matrix: sp.Matrix):
        self.names = list(names)
        self._latex_names = list(latex_names)
        self.matrix = matrix

    def __getitem__(self, key: Any) -> sp.Expr:
        return self.matrix[key]

    def __repr__(self) -> str:
        lines = []
        for i, a in enumerate(self.names):
            for j, b in enumerate(self.names):
                if self.matrix[i, j] != 0:
                    lines.append(f"{a} <- {b}: {self.matrix[i, j]}")
        return "\n".join(lines) or "all rates vanish"

    def _repr_latex_(self) -> str:
        rows = []
        for i, a in enumerate(self._latex_names):
            for j, b in enumerate(self._latex_names):
                if self.matrix[i, j] != 0:
                    rows.append(rf"{a} \leftarrow {b} & {sp.latex(self.matrix[i, j])}")
        if not rows:
            return r"$\text{all rates vanish}$"
        return r"$\begin{array}{ll}" + r" \\ ".join(rows) + r"\end{array}$"


def _operator_latex(operator: Operator) -> str:
    return operator._repr_latex_().strip("$")


class RateList:
    """What relaxation makes of one operator: the operators it leads to, each with its rate.

    ``source`` is the operator relaxation starts from, ``pairs`` the list of ``(target, rate)``; the list can be
    walked through and indexed, and ``targets`` and ``rates`` are its two columns."""

    def __init__(self, source: Operator, pairs: Sequence[tuple[Operator, sp.Expr]]):
        self.source = source
        self.pairs = list(pairs)

    @property
    def targets(self) -> list[Operator]:
        return [target for target, _ in self.pairs]

    @property
    def rates(self) -> list[sp.Expr]:
        return [rate for _, rate in self.pairs]

    def __len__(self) -> int:
        return len(self.pairs)

    def __iter__(self):
        return iter(self.pairs)

    def __getitem__(self, index: int) -> tuple[Operator, sp.Expr]:
        return self.pairs[index]

    def __repr__(self) -> str:
        return "\n".join(f"{target} <- {self.source}: {rate}" for target, rate in self.pairs) or "all rates vanish"

    def _repr_latex_(self) -> str:
        if not self.pairs:
            return r"$\text{all rates vanish}$"
        source = _operator_latex(self.source)
        rows = [rf"{_operator_latex(target)} \leftarrow {source} & {sp.latex(rate)}" for target, rate in self.pairs]
        return r"$\begin{array}{ll}" + r" \\ ".join(rows) + r"\end{array}$"


class Relaxation:
    """The Redfield relaxation superoperator of a spin system, in closed form.

    ``zeeman`` maps spin labels to Larmor frequencies; spins given the same frequency are like spins, and a spin
    left out gets its own symbol ``omega_<label>``. ``couplings`` maps pairs of labels to weak couplings
    ``a Iz Sz`` kept in the static Hamiltonian. Add interactions with :meth:`add`, switch them with
    :meth:`off`, :meth:`on`, :meth:`only` and :meth:`cross`, and read rates with :meth:`rate`.

    The spectral densities stay symbolic, ``J(ω)`` for rank 2, ``J_1(ω)`` for rank 1 and ``J_<motion>(ω)`` for
    a named motion, unless ``J`` gives them: a function ``(rank, ω)`` such as :func:`rotational_diffusion`, or a mapping
    from motions to such functions. ``extreme_narrowing=True`` writes one correlation time per rank,
    ``tau_2``, ``tau_1``. ``dfs=True`` keeps ``J(ω)`` and ``J(−ω)`` apart (complex spectral densities,
    ``J(ω) = ∫ g(τ) exp(−iωτ) dτ`` from 0 to ∞), which keeps the dynamic frequency shifts.

    ``thermal=True`` gives the relaxation superoperator of a lattice at a finite temperature, which takes
    the spins to thermal equilibrium: every double commutator becomes a Lindblad dissipator and its spectral
    density is weighted by ``exp(β ω/2)`` for a transition that gives the energy ``ω`` to the lattice
    (C. Bengs, M. H. Levitt, J. Magn. Reson. 310 (2020) 106645). ``β`` is the symbol ``beta`` for ``ħ/(k_B T)``,
    or the value of ``thermal`` when that is not ``True``; the frequencies of ``zeeman`` are then those of the
    Hamiltonian ``Σ ω_i I_iz`` with their sign (``ω = −γ B0``).
    """

    def __init__(
        self,
        system: SpinSystem,
        zeeman: Mapping[Any, Any] | None = None,
        *,
        couplings: Mapping[Any, Any] | None = None,
        J: Any = None,  # noqa: N803 - the name of the spectral density
        extreme_narrowing: bool = False,
        dfs: bool = False,
        thermal: Any = False,
    ):
        self.system = system
        self.frame = _Frame(system, zeeman, couplings)
        self.J = J
        self.extreme_narrowing = extreme_narrowing
        self.dfs = dfs
        self.thermal = thermal
        self._interactions: dict[str, Interaction] = {}
        self._active: dict[str, bool] = {}
        self._cross = True
        self._tensors: dict[str, dict[int, dict[int, Operator]]] = {}
        self._inner: dict[tuple[str, int, int], dict[sp.Expr, Operator]] = {}
        self._strengths: dict[tuple[str, str, int], sp.Expr] = {}
        self._constants: dict[sp.Dummy, sp.Expr] = {}

    def __repr__(self) -> str:
        state = ", ".join(f"{name}{'' if on else ' (off)'}" for name, on in self._active.items())
        return f"Relaxation({self.system!r}: {state or 'no interactions'})"

    # ------------------------------------------------------------------ interactions
    def add(self, *interactions: Interaction) -> Relaxation:
        """Add interactions (switched on). An interaction of the same name is replaced."""
        for item in interactions:
            if isinstance(item, _Quadrupolar):
                item = item.bind(self.system)
            name = item.name
            self._interactions[name] = item
            self._active[name] = True
            self._tensors[name] = item.spin_tensors(self.system)
            for key in [k for k in self._inner if k[0] == name]:
                del self._inner[key]
            for key in [k for k in self._strengths if name in k[:2]]:
                del self._strengths[key]
        return self

    def _names(self, names: Sequence[str]) -> list[str]:
        for name in names:
            if name not in self._interactions:
                raise ValueError(f"no interaction {name!r}; there are {list(self._interactions)}.")
        return list(names)

    def off(self, *names: str) -> Relaxation:
        """Switch interactions off (all of them without arguments)."""
        for name in self._names(names) or list(self._interactions):
            self._active[name] = False
        return self

    def on(self, *names: str) -> Relaxation:
        """Switch interactions on (all of them without arguments)."""
        for name in self._names(names) or list(self._interactions):
            self._active[name] = True
        return self

    def only(self, *names: str) -> Relaxation:
        """Switch on the named interactions and switch off all others."""
        chosen = set(self._names(names))
        for name in self._interactions:
            self._active[name] = name in chosen
        return self

    def cross(self, include: bool = True) -> Relaxation:
        """Keep (``True``) or drop (``False``) the cross-correlation between different interactions."""
        self._cross = bool(include)
        return self

    @property
    def interactions(self) -> dict[str, Interaction]:
        """The interactions that are switched on, by name."""
        return {name: item for name, item in self._interactions.items() if self._active[name]}

    # ------------------------------------------------------------------ pieces
    def frequency_components(self, operator: Operator) -> dict[sp.Expr, Operator]:
        """The parts of an operator by their frequency under the static Hamiltonian."""
        return self.frame.components(operator)

    def static_hamiltonian(self) -> Operator:
        """The static Hamiltonian of the frame."""
        return self.frame.hamiltonian()

    def _inner_components(self, name: str, rank: int, m: int) -> dict[sp.Expr, Operator]:
        key = (name, rank, m)
        if key not in self._inner:
            self._inner[key] = self.frame.components(self._tensors[name][rank][m].dagger())
        return self._inner[key]

    def _strength(self, first: str, second: str, rank: int) -> sp.Expr:
        key = (first, second, rank)
        if key not in self._strengths:
            self._strengths[key] = self._stand_in(self._interactions[first].strength(self._interactions[second], rank))
        return self._strengths[key]

    def _stand_in(self, strength: sp.Expr) -> sp.Expr:
        """A strength with its long constants (trigonometric functions of numbers, from a tensor placed by
        Euler angles given as numbers) replaced by stand-ins, which :meth:`_restore` puts back."""
        if not any(not f.free_symbols for f in strength.atoms(sp.sin, sp.cos)):
            return strength
        symbols = sorted(strength.free_symbols, key=sp.default_sort_key)
        total = sp.S.Zero
        for monomial, coefficient in _by_symbols(sp.expand(strength), symbols):
            if coefficient.atoms(sp.sin, sp.cos):
                stand_in = sp.Dummy("c", real=True)
                self._constants[stand_in] = coefficient
                coefficient = stand_in
            total += coefficient * monomial
        return total

    def _restore(self, expr: sp.Expr) -> sp.Expr:
        return expr.xreplace(self._constants) if self._constants else expr

    def _density(self, motion: str, rank: int, omega: sp.Expr, options: Mapping[str, Any]) -> sp.Expr:
        dfs = options.get("dfs", self.dfs)
        if not dfs and omega != 0 and self._negative(omega):
            omega = sp.expand(-omega)
        if options.get("extreme_narrowing", self.extreme_narrowing):
            return sp.Symbol(_time_name(motion, rank), positive=True)
        given = options.get("J", self.J)
        if isinstance(given, Mapping):
            given = given.get(motion)
        if given is not None:
            return sp.sympify(given(rank, omega))
        return sp.Function(_density_name(motion, rank), real=not dfs)(omega)

    def _beta(self, options: Mapping[str, Any]) -> sp.Expr | None:
        thermal = options.get("thermal", self.thermal)
        if thermal is False or thermal is None:
            return None
        if options.get("dfs", self.dfs):
            raise ValueError("thermal relaxation is not combined with dfs=True.")
        return sp.Symbol("beta", positive=True) if thermal is True else sp.sympify(thermal)

    def _negative(self, omega: sp.Expr) -> bool:
        """Whether to write ``J(−ω)`` for the even ``J(ω)``: the first Larmor frequency in it counts positive."""
        for weight in self.frame.weights:
            if weight.is_Symbol:
                coefficient = omega.coeff(weight)
                if coefficient.is_number and coefficient != 0:
                    return bool(coefficient < 0)
        return sp.factor_terms(omega).could_extract_minus_sign()

    def _pairs(self) -> list[tuple[str, str]]:
        active = list(self.interactions)
        out = []
        for first in active:
            for second in active:
                same = first == second
                if (same or self._cross) and self._interactions[first].motion == self._interactions[second].motion:
                    out.append((first, second))
        return out

    def _contributions(self, a: Operator, b: Operator, options: Mapping[str, Any]) -> dict[tuple[str, str], sp.Expr]:
        """``(a|R|b)`` by pair of interactions (not normalised)."""
        beta = self._beta(options)
        if beta is not None:
            return self._thermal_contributions(a, b, beta, options)
        outer: dict[tuple[str, int, int], Operator] = self._remembered(options, "outer", a, dict)
        inner: dict[tuple[str, int, int], list[tuple[sp.Expr, Operator]]] = self._remembered(options, "inner", b, dict)
        out: dict[tuple[str, str], sp.Expr] = {}
        for first, second in self._pairs():
            motion = self._interactions[first].motion
            total = sp.S.Zero
            for rank in self._interactions[first].ranks:
                if rank not in self._interactions[second].spatial:
                    continue
                strength = self._strength(first, second, rank)
                if strength == 0:
                    continue
                partial = sp.S.Zero
                for m in range(rank, -rank - 1, -1):
                    key = (first, rank, m)
                    if key not in outer:
                        outer[key] = self._tensors[first][rank][m].dagger().commutator(a)
                    if not outer[key]:
                        continue
                    key2 = (second, rank, m)
                    if key2 not in inner:
                        inner[key2] = [
                            (omega, part.commutator(b))
                            for omega, part in self._inner_components(second, rank, m).items()
                        ]
                    for omega, commuted in inner[key2]:
                        value = outer[key].bracket(commuted)
                        if value != 0:
                            partial += self._density(motion, rank, omega, options) * value
                total -= strength / (2 * rank + 1) * partial
            if total != 0:
                out[(first, second)] = total
        return out

    def _thermal_contributions(
        self, a: Operator, b: Operator, beta: sp.Expr, options: Mapping[str, Any]
    ) -> dict[tuple[str, str], sp.Expr]:
        """``(a|R|b)`` by pair of interactions with Lindblad dissipators ``T ρ B − (B T ρ + ρ B T)/2`` in place
        of the double commutators ``−[T, [B, ρ]]/2``, for ``B = (T†)_ω`` weighted by ``exp(β ω/2)``."""
        # (a| T b B) − (a| P b)/2 − (a| b P)/2 with P = B T is (X|b) for X = T† a B† − (P† a + a P†)/2,
        # which depends on a alone
        left: dict[tuple, list[tuple[sp.Expr, Operator]]] = self._remembered(options, "left", a, dict)
        half = _HALF
        out: dict[tuple[str, str], sp.Expr] = {}
        for first, second in self._pairs():
            motion = self._interactions[first].motion
            total = sp.S.Zero
            for rank in self._interactions[first].ranks:
                if rank not in self._interactions[second].spatial:
                    continue
                strength = self._strength(first, second, rank)
                if strength == 0:
                    continue
                partial = sp.S.Zero
                for m in range(rank, -rank - 1, -1):
                    key = (first, second, rank, m)
                    if key not in left:
                        raised = self._tensors[first][rank][m].dagger()
                        left[key] = []
                        for omega, part in self._inner_components(second, rank, m).items():
                            lowered = part.dagger()
                            product = raised @ lowered
                            combined = (raised @ a) @ lowered - half * (product @ a) - half * (a @ product)
                            left[key].append((omega, combined))
                    for omega, combined in left[key]:
                        value = combined.bracket(b)
                        if value != 0:
                            weight = sp.exp(beta * omega / 2)
                            partial += -2 * self._density(motion, rank, omega, options) * weight * value
                total -= strength / (2 * rank + 1) * partial
            if total != 0:
                out[(first, second)] = total
        return out

    @staticmethod
    def _remembered(options: Mapping[str, Any], kind: str, operator: Operator, make: Callable[[], Any]) -> Any:
        """What a matrix build keeps per operator (its commutators, its frequency parts), so that a row and a
        column are worked out once. The operator is stored with the value: its ``id`` cannot be reused."""
        cache = options.get("_cache")
        if cache is None:
            return make()
        key = (kind, id(operator))
        if key not in cache:
            cache[key] = (operator, make())
        return cache[key][1]

    def _normalization(self, a: Operator, b: Operator, normalize: Any) -> sp.Expr:
        if normalize is True:
            return sp.sqrt(a.bracket(a) * b.bracket(b))
        if normalize == "source":
            return a.bracket(a)
        if normalize is False or normalize is None:
            return sp.S.One
        raise ValueError("normalize is True, 'source' or False.")

    def _secular_pairs(
        self, a: Operator, b: Operator, secular: bool, options: Mapping[str, Any]
    ) -> list[tuple[Operator, Operator]]:
        if not secular:
            return [(a, b)]
        parts_a = self._remembered(options, "parts", a, lambda: self.frame.components(a))
        parts_b = self._remembered(options, "parts", b, lambda: self.frame.components(b))
        return [(parts_a[w], parts_b[w]) for w in parts_a if w in parts_b]

    def _tidy(self, expr: sp.Expr) -> sp.Expr:
        """Collected by spectral density, with the common factor in front."""
        expr = sp.expand(expr)
        if expr == 0:
            return sp.S.Zero
        densities = sorted(
            (f for f in expr.atoms(sp.Function) if f.func.__name__.startswith("J")), key=sp.default_sort_key
        )
        if not densities:
            # explicit spectral densities: a long rational function is not worth factorising
            short = sp.count_ops(expr) < _FACTOR_LIMIT and not (expr.free_symbols & self._constants.keys())
            return self._restore(sp.factor(expr) if short else sp.factor_terms(expr))
        stand_ins = {f: sp.Dummy(f"J{i}") for i, f in enumerate(densities)}
        collected = sp.collect(expr.xreplace(stand_ins), list(stand_ins.values()), sp.factor)
        return self._restore(sp.factor_terms(collected).xreplace({d: f for f, d in stand_ins.items()}))

    # ------------------------------------------------------------------ read-out
    def element(
        self,
        a: Operator,
        b: Operator | None = None,
        *,
        normalize: Any = True,
        secular: bool = False,
        **options: Any,
    ) -> sp.Expr:
        """The matrix element ``(a|R|b)`` of the relaxation superoperator in ``dρ/dt = R ρ``.

        ``normalize=True`` divides by ``sqrt((a|a)(b|b))`` (the element between normalised operators),
        ``"source"`` by ``(a|a)`` (how fast ``a`` grows per unit of ``b``, in units of ``a``), ``False`` by
        nothing. ``secular=True`` keeps only the parts of ``a`` and ``b`` of the same frequency. ``J``,
        ``extreme_narrowing`` and ``dfs`` override the settings of the object for this call.
        """
        return self._tidy(self._element(a, b, normalize, secular, options))

    def _element(self, a: Operator, b: Operator | None, normalize: Any, secular: bool, options: Mapping[str, Any]):
        b = a if b is None else b
        total = sp.S.Zero
        for left, right in self._secular_pairs(a, b, secular, options):
            total += sum(self._contributions(left, right, options).values(), sp.S.Zero)
        return total / self._normalization(a, b, normalize)

    def rate(
        self, a: Operator, b: Operator | None = None, *, normalize: Any = True, secular: bool = False, **options: Any
    ) -> sp.Expr:
        """The rate ``−(a|R|b)``: the decay rate of ``a`` (one argument), or the cross-relaxation rate from
        ``b`` to ``a``, with the sign of the Solomon equations. The options are those of :meth:`element`."""
        return self._tidy(-self._element(a, b, normalize, secular, options))

    def by_interaction(
        self, a: Operator, b: Operator | None = None, *, normalize: Any = True, **options: Any
    ) -> dict[tuple[str, str], sp.Expr]:
        """The rate ``−(a|R|b)`` split by pair of interactions: ``(name, name)`` is an auto-correlated term,
        ``(name, other)`` the sum of the two cross-correlated terms of that pair."""
        b = a if b is None else b
        norm = self._normalization(a, b, normalize)
        merged: dict[tuple[str, str], sp.Expr] = {}
        order = list(self._interactions)
        for (first, second), value in self._contributions(a, b, options).items():
            key = (first, second) if order.index(first) <= order.index(second) else (second, first)
            merged[key] = merged.get(key, sp.S.Zero) - value / norm
        out = {key: self._tidy(value) for key, value in merged.items()}
        return {key: value for key, value in out.items() if value != 0}

    def R1(self, spin: Any = None, **options: Any) -> sp.Expr:  # noqa: N802 - the name of the rate
        """The longitudinal rate of ``Iz`` of a spin, of a list of spins (their total) or of all spins."""
        return self.rate(self.system.I(spin, "z"), **options)

    def R2(self, spin: Any = None, **options: Any) -> sp.Expr:  # noqa: N802
        """The transverse rate of ``I+`` of a spin, of a list of spins (their total) or of all spins."""
        return self.rate(self.system.I(spin, "+"), **options)

    def cross_relaxation(self, first: Any, second: Any, **options: Any) -> sp.Expr:
        """The cross-relaxation rate between ``Iz`` of two spins (or two groups of spins)."""
        return self.rate(self.system.I(first, "z"), self.system.I(second, "z"), **options)

    def matrix(self, basis: OperatorBasis | Sequence[Operator], **options: Any) -> sp.Matrix:
        """The matrix of ``R`` (``dρ/dt = R ρ``) between the operators of a basis or of a list."""
        operators = list(basis.operators) if isinstance(basis, OperatorBasis) else list(basis)
        n = len(operators)
        options["_cache"] = {}
        return sp.Matrix(n, n, lambda i, j: self.element(operators[i], operators[j], **options))

    def table(self, operators: Sequence[Operator] | Mapping[str, Operator], **options: Any) -> RateTable:
        """The rates ``−(a|R|b)`` between the operators of a list, or of a mapping from names to operators."""
        if isinstance(operators, Mapping):
            names, ops = list(operators), list(operators.values())
            latex = [rf"\text{{{name}}}" for name in names]
        else:
            ops = list(operators)
            names = [str(op) for op in ops]
            latex = [_operator_latex(op) for op in ops]
        n = len(ops)
        options["_cache"] = {}
        matrix = sp.Matrix(n, n, lambda i, j: self.rate(ops[i], ops[j], **options))
        return RateTable(names, latex, matrix)

    def transfers(
        self, a: Operator, basis: OperatorBasis | Sequence[Operator] | None = None, **options: Any
    ) -> RateList:
        """What relaxation makes of ``a``: the operators of a basis it leads to, with the rates ``rate(b, a)``.

        ``basis`` is an operator basis or a list of operators; without one it is the Cartesian product basis for
        spins-1/2 and the spherical tensor basis otherwise. An operator of the basis that ``a`` relaxes into is
        listed with its rate (cross-relaxation, cross-correlation), and ``a`` itself, when it is in the basis,
        with its own relaxation rate. Only the rates that do not vanish are kept.
        """
        if basis is None:
            from spyndynamica.liouville import cartesian_product_basis, spherical_tensor_basis

            halves = all(value == sp.Rational(1, 2) for _, value in self.system.spins)
            basis = cartesian_product_basis(self.system) if halves else spherical_tensor_basis(self.system)
        operators = list(basis.operators) if isinstance(basis, OperatorBasis) else list(basis)
        options["_cache"] = {}
        pairs = [(b, self.rate(b, a, **options)) for b in operators]
        return RateList(a, [(b, rate) for b, rate in pairs if rate != 0])

    def equations(
        self, operators: Sequence[Operator] | Mapping[str, Operator], *, secular: bool = False, **options: Any
    ) -> list[sp.Eq]:
        """The equations of motion ``d⟨A⟩/dt = Σ (A|R|B)/(B|B) ⟨B⟩`` of the expectation values of a list of
        operators, or of a mapping from names to operators, as SymPy equations in functions of ``t``.

        The operators have to be orthogonal to each other. The equations are those of relaxation alone, and
        they are complete only when relaxation takes none of the operators out of the list. For an operator
        that is not Hermitian, ``⟨B⟩`` stands for ``(B|ρ) = Tr(B† ρ)``. Without ``thermal`` the expectation
        values are deviations from equilibrium.
        """
        if isinstance(operators, Mapping):
            names, ops = list(operators), list(operators.values())
        else:
            ops = list(operators)
            names = [str(op) for op in ops]
        for i, first in enumerate(ops):
            for second in ops[:i]:
                if first.bracket(second) != 0:
                    raise ValueError("the operators of the equations of motion have to be orthogonal.")
        t = sp.Symbol("t", real=True)
        values = [sp.Function(name)(t) for name in names]
        options["_cache"] = {}
        out = []
        for i, a in enumerate(ops):
            rhs = sp.S.Zero
            for j, b in enumerate(ops):
                element = self._element(a, b, False, secular, options) / b.bracket(b)
                rhs += self._tidy(element) * values[j]
            out.append(sp.Eq(sp.Derivative(values[i], t), rhs))
        return out

    def superoperator(self, **options: Any):
        """``R`` as a :class:`~spyndynamica.Superoperator`, to add to a Liouvillian."""
        from spyndynamica.liouville import Superoperator, double_commutation, lindbladian

        beta = self._beta(options)
        out = Superoperator(self.system)
        for first, second in self._pairs():
            motion = self._interactions[first].motion
            for rank in self._interactions[first].ranks:
                if rank not in self._interactions[second].spatial:
                    continue
                strength = self._strength(first, second, rank)
                if strength == 0:
                    continue
                for m in range(rank, -rank - 1, -1):
                    for omega, part in self._inner_components(second, rank, m).items():
                        factor = self._restore(strength) / (2 * rank + 1) * self._density(motion, rank, omega, options)
                        if beta is None:
                            out = out - double_commutation(self._tensors[first][rank][m], part) * factor
                        else:
                            weight = 2 * factor * sp.exp(beta * omega / 2)
                            out = out + lindbladian(self._tensors[first][rank][m], part) * weight
        return out
