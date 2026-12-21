# Radical-enhanced intersystem crossing (beta)

A photoexcited chromophore normally stays a singlet: going from S₁ to the
triplet T₁ needs a spin flip, and in an organic molecule only the weak
spin–orbit coupling provides one. Attach a stable radical and the triplet
appears in picoseconds. With the radical there are three unpaired
electrons, two on the chromophore and one on the radical. The chromophore
singlet with the radical is a *doublet*; the chromophore triplet with the
radical is a *doublet* or a *quartet*. Singlet to triplet on the
chromophore can therefore be a doublet to doublet transition of the whole
molecule, which needs no spin flip. What drives it is the exchange of the
radical with the two chromophore electrons, if the two couplings differ.

This guide builds the smallest model of that process and of what follows
it, on Spynach: the states, the two parts of the exchange, the crossing
and the decays as jump operators, the mixing of doublet and quartet by the
zero-field splitting, the return to the ground state with the spin
polarisation it leaves on the radical, and ordinary spin–orbit crossing as
a control. The excited molecule has three electrons and the ground state
one, so the model is two density matrices with transitions between them:
`spynach.coupled_manifolds`, which has no Spinach counterpart. The
companion notebook is [`notebooks/eisc.ipynb`](notebooks/eisc.ipynb)
([interactive figures on nbviewer](https://nbviewer.org/github/ajerschow/spynach/blob/main/docs/notebooks/eisc.ipynb)).

`coupled_manifolds` and this guide are new and in beta: the interface may
still change.

## Contents

1. [The model and its parameters](#the-model-and-its-parameters)
2. [Two spin systems](#two-spin-systems)
3. [States: product basis and coupled basis](#states-product-basis-and-coupled-basis)
4. [The two parts of the exchange](#the-two-parts-of-the-exchange)
5. [Crossing and decay as jumps: `coupled_manifolds`](#crossing-and-decay-as-jumps-coupled_manifolds)
6. [From triplet and radical to doublet and quartet](#from-triplet-and-radical-to-doublet-and-quartet)
7. [The whole sequence at one orientation](#the-whole-sequence-at-one-orientation)
8. [The control: spin–orbit crossing](#the-control-spinorbit-crossing)
9. [Limits](#limits)
10. [In the browser](#in-the-browser)

## The model and its parameters

Electrons 1 and 2 are on the chromophore, electron 3 is the radical.
Energies are frequencies in GHz and times are in ns. The excited molecule
has

- the exchange of the radical with each chromophore electron,
  `-2 J13 S1.S3 - 2 J23 S2.S3`. Its symmetric part is
  `-2 J_TR (S1 + S2).S3` with `J_TR = (J13 + J23) / 2`, its antisymmetric
  part `-ΔJ (S1 - S2).S3` with `ΔJ = J13 - J23`. Note the convention: some
  papers write `-J S.S`, with couplings twice as large;
- the zero-field splitting (ZFS) of the chromophore triplet,
  `D (Sz² - S²/3) + E (Sx² - Sy²)`;
- the Zeeman interaction of all three electrons.

The ground state has the radical alone. The numbers are those of perylene
diimide (PDI, also PBI) with a TEMPO radical:

| Quantity | Value | Source |
|---|---|---|
| ZFS `D`, `E` of the triplet | 1.2 GHz, −0.15 GHz | reported 1.1 to 1.3 GHz for PBI and −0.15 GHz from fits of dyad spectra (Li et al., doi:10.1515/pac-2025-0487; Chen et al., doi:10.1002/anie.202500718; Colvin et al., doi:10.1021/jp909212c) |
| Crossing time | 45 ps | decay of S₁ of TEMPO–PDI in toluene (Colvin et al.); other dyads 23 ps to 0.5 ns (Li et al.), 245 ps (Zhang et al., doi:10.1002/cphc.202000861) |
| S₁ lifetime without the radical | 4.5 ns | Colvin et al. |
| Triplet–radical exchange `J_TR` | 2 GHz, and scans | calculated for three dyads: +7.0, −0.45 and −0.13 GHz in the convention used here (Li et al.) |
| g of the chromophore electrons | 2.0033 | Colvin et al., Zhang et al. |
| g tensor of the nitroxide | (2.0093, 2.0068, 2.0021) | Li et al.; its axes are taken along the ZFS axes (assumed) |
| Decay of the triplet doublet to the ground state | 0.1 ns⁻¹ | assumed, a free parameter |
| Sublevel populations of spin–orbit crossing | `x : y : z` = 0.3 : 0.7 : 0 | fitted for PBI triplets (Li et al.) |

That the difference of the two exchange couplings causes the enhanced
crossing is the theory of Patel et al. (doi:10.1021/acs.jpclett.6c00181).
A different view, in which dipolar interactions mediate it, is that of
Mayländer et al. (doi:10.1039/d3sc00589e).

## Two spin systems

Both are ordinary Spynach spin systems in the Zeeman product basis
(`zeeman-hilb`) and the laboratory frame (`labframe`: nothing is
neglected). Three things about how the interactions are entered:

- **Exchange.** A scalar coupling `c` (Hz) means `c Sa.Sb`, so `c = -2 J`.
- **Zero-field splitting.** For a triplet made of two electrons,
  `S.D.S = 2 S1.D.S2` when `D` is traceless: the ZFS is the coupling
  tensor `2 D` between electrons 1 and 2.
- **Orientation.** `spynach.orientation` turns the molecule and leaves the
  field along the laboratory z axis, so the states are always quantised
  along the field. With Euler angles `(0, theta, phi)` the field has the
  polar angle `theta` in the molecular frame.

```python
import numpy as np

import spynach

np.set_printoptions(precision=3, suppress=True, linewidth=150)

MUB = 13.99624493  # Bohr magneton / h, GHz per T
D_ZFS, E_ZFS = 1.2, -0.15  # GHz
G_CHROM = 2.0033
G_RAD = (2.0093, 2.0068, 2.0021)
TAU_EISC = 0.045  # ns
K_S = 1 / 4.5  # ns^-1, decay of S1 without the radical
K_TD = 0.1  # ns^-1, decay of the triplet doublet to the ground state
B_X = 0.34  # T, X-band


def zfs_tensor(D, E):
    """The D tensor of a triplet in its principal frame."""
    return np.diag([-D / 3 + E, -D / 3 - E, 2 * D / 3])


def hamiltonian_ghz(isotopes, B, zeeman, scalar, matrix, theta, phi):
    spin_system = spynach.create(
        {"isotopes": isotopes, "magnet": B},
        {"zeeman": {"matrix": zeeman}, "coupling": {"scalar": scalar, "matrix": matrix}},
    )
    spin_system = spynach.basis(spin_system, {"formalism": "zeeman-hilb", "approximation": "none"})
    spin_system = spynach.assume(spin_system, "labframe")
    H, Q = spynach.hamiltonian(spin_system, aniso=True)  # the isotropic part and the anisotropic parts
    H = H + spynach.orientation(Q, [0.0, theta, phi])
    return spin_system, np.asarray(H.toarray() if hasattr(H, "toarray") else H) / (2e9 * np.pi)  # rad/s -> GHz


def excited(B=0.0, J13=0.0, J23=0.0, D=0.0, E=0.0, g_rad=G_RAD, theta=0.0, phi=0.0):
    """The photoexcited molecule: two chromophore electrons and the radical. Couplings in GHz, B in T."""
    scalar = [[0.0, 0.0, -2e9 * J13], [0.0, 0.0, -2e9 * J23], [0.0, 0.0, 0.0]]
    matrix = [[None, 2e9 * zfs_tensor(D, E), None], [None, None, None], [None, None, None]]
    zeeman = [np.eye(3) * G_CHROM, np.eye(3) * G_CHROM, np.diag(np.broadcast_to(g_rad, 3).astype(float))]
    return hamiltonian_ghz(["E", "E", "E"], B, zeeman, scalar, matrix, theta, phi)


def ground(B=0.0, g_rad=G_RAD, theta=0.0, phi=0.0):
    """The molecule in its ground state: the radical alone."""
    zeeman = [np.diag(np.broadcast_to(g_rad, 3).astype(float))]
    return hamiltonian_ghz(["E"], B, zeeman, [[0.0]], [[None]], theta, phi)


spin_system_excited, H = excited(B=B_X, J13=2.0, J23=2.0, D=D_ZFS, E=E_ZFS)
print("levels of the excited molecule at 0.34 T along z, J_TR = 2 GHz (GHz):")
print(np.linalg.eigvalsh(H))
print("levels of the ground state (GHz):", np.linalg.eigvalsh(ground(B=B_X)[1]))
```

## States: product basis and coupled basis

Spynach's basis is the product basis `|m1 m2 m3>`. Two others are more
telling. The first couples the chromophore pair and leaves the radical
alone: `S`, `T+`, `T0`, `T-` times `α` or `β`. The second couples all
three spins to a total spin: the doublet `D_S` (pair singlet), the doublet
`D_T` and the quartet `Q` (pair triplet), with Clebsch–Gordan
coefficients √(2/3) and √(1/3).

```python
a, b = np.array([1, 0], dtype=complex), np.array([0, 1], dtype=complex)
pair = {
    "S": (np.kron(a, b) - np.kron(b, a)) / np.sqrt(2),
    "T+": np.kron(a, a),
    "T0": (np.kron(a, b) + np.kron(b, a)) / np.sqrt(2),
    "T-": np.kron(b, b),
}
product = lambda p, r: np.kron(pair[p], r)  # a state of the pair times a state of the radical
c2, c1 = np.sqrt(2 / 3), np.sqrt(1 / 3)
states = {
    "D_S +1/2": product("S", a),
    "D_S -1/2": product("S", b),
    "D_T +1/2": c2 * product("T+", b) - c1 * product("T0", a),
    "D_T -1/2": c1 * product("T0", b) - c2 * product("T-", a),
    "Q +3/2": product("T+", a),
    "Q +1/2": c1 * product("T+", b) + c2 * product("T0", a),
    "Q -1/2": c2 * product("T0", b) + c1 * product("T-", a),
    "Q -3/2": product("T-", b),
}
LABELS = list(states)
U = np.column_stack(list(states.values()))  # columns: the coupled basis in the product basis

projector = lambda names: sum(np.outer(states[n], states[n].conj()) for n in names)
P_DS, P_DT, P_Q = projector(LABELS[:2]), projector(LABELS[2:4]), projector(LABELS[4:])
P_T = P_DT + P_Q  # the chromophore is a triplet

dense = lambda M: np.asarray(M.toarray() if hasattr(M, "toarray") else M, dtype=complex)
S = [[dense(spynach.operator(spin_system_excited, label, k)) for label in ("Lx", "Ly", "Lz")] for k in range(3)]
dot = lambda j, k: sum(S[j][i] @ S[k][i] for i in range(3))
total_spin_squared = sum((S[0][i] + S[1][i] + S[2][i]) @ (S[0][i] + S[1][i] + S[2][i]) for i in range(3))
expectation = lambda op, rho: np.trace(op @ rho).real

print("S(S+1) of the coupled states:", np.round(np.diag(U.conj().T @ total_spin_squared @ U).real, 6))
print("is the coupled basis orthonormal?", np.allclose(U.conj().T @ U, np.eye(8)))
```

`D_S` and `D_T` have `S(S+1) = 3/4`, the quartet 15/4.

## The two parts of the exchange

The symmetric part contains only the total chromophore spin. It cannot
tell the two electrons apart, so it cannot turn a pair singlet into a pair
triplet: it shifts `Q` to `-J_TR` and `D_T` to `+2 J_TR` and does nothing
else. The antisymmetric part changes sign when the two electrons are
exchanged, which is what connects a singlet with a triplet; it conserves
the total spin, so from `D_S` it reaches `D_T` and never `Q`.

```python
J_TR, dJ = 2.0, 1.0  # GHz
in_coupled_basis = lambda M: U.conj().T @ M @ U

symmetric = in_coupled_basis(excited(J13=J_TR, J23=J_TR)[1])
print(f"symmetric exchange, J_TR = {J_TR:g} GHz: diagonal in the coupled basis?", np.allclose(symmetric, np.diag(np.diag(symmetric))))
print("   energies of", ", ".join(f"{name} {e:+.1f}" for name, e in zip(LABELS, np.diag(symmetric).real)), "GHz")

antisymmetric = in_coupled_basis(excited(J13=dJ / 2, J23=-dJ / 2)[1])
V = abs(antisymmetric[LABELS.index("D_T +1/2"), LABELS.index("D_S +1/2")])
print(f"antisymmetric exchange, ΔJ = {dJ:g} GHz: element between D_S and D_T {V:.4f} GHz (√3/2 ΔJ = {np.sqrt(3) / 2 * dJ:.4f})")
print(f"   largest element between D_S and Q: {np.abs(antisymmetric[4:, :2]).max():.1e}")
```

By itself the antisymmetric exchange transfers almost nothing, because
S₁ and T₁ are about 1 eV apart and the coupling is a few GHz. The crossing
happens because vibrations and the solvent take up the energy: it is a
rate, not an oscillation. The model takes the rate from experiment and
keeps from the exchange what the spins need, its operator.

## Crossing and decay as jumps: `coupled_manifolds`

Three incoherent processes, each a jump operator `K` whose square `K†K`
says which states leave and at what rate:

- the crossing, inside the excited molecule:
  `K = √k (2/√3) P_T [(S1 - S2).S3] P_DS`, with `K†K = k P_DS`. It takes
  `D_S` to `D_T` with the spin of the radical handled as the exchange
  operator handles it;
- the decay of S₁ to the ground state without a crossing (fluorescence,
  internal conversion): `K = √k_S A`, where the 2 × 8 matrix `A = <S| ⊗ 1`
  removes the pair singlet and hands the radical spin over unchanged;
- the return of the triplet to the ground state. The ground state is a
  doublet, so this is allowed for `D_T` and forbidden for `Q`:
  `K = √k_TD (2/√3) A [(S1 - S2).S3] P_T`, with `K†K = k_TD P_DT`.

The last two are rectangular: they lead from the eight states of the
excited molecule to the two of the ground state.
`spynach.coupled_manifolds` takes the Hamiltonian of each manifold and the
jumps as `(source, target, K)`, and returns an object that propagates the
set of density matrices. For a jump, the target gains `K ρ K†` and the
source loses `½ {K†K, ρ}`, so the populations of all manifolds always add
up to one.

```python
exchange_difference = dot(0, 2) - dot(1, 2)  # (S1 - S2).S3
A = np.kron(pair["S"].conj().reshape(1, 4), np.eye(2))  # 2 x 8
K_EISC = np.sqrt(1 / TAU_EISC) * 2 / np.sqrt(3) * P_T @ exchange_difference @ P_DS
K_S1 = np.sqrt(K_S) * A
K_RETURN = np.sqrt(K_TD) * 2 / np.sqrt(3) * A @ exchange_difference @ P_T

rate_operator = lambda K: K.conj().T @ K
print("crossing leaves D_S at 1/τ and nothing else:", np.allclose(rate_operator(K_EISC), P_DS / TAU_EISC))
print("crossing never arrives in Q:", np.allclose(P_Q @ K_EISC, 0))
print("only D_T returns to the ground state:", np.allclose(rate_operator(K_RETURN), K_TD * P_DT))


def molecule(H_e, H_g, crossing=(K_EISC,)):
    """The excited molecule and the ground state with their jumps; Hamiltonians in GHz, time in ns."""
    jumps = [("excited", "excited", K) for K in crossing]
    jumps += [("excited", "ground", K_S1), ("excited", "ground", K_RETURN)]
    return spynach.coupled_manifolds({"excited": 2 * np.pi * H_e, "ground": 2 * np.pi * H_g}, jumps)


START = {"excited": P_DS / 2}  # right after the light pulse: S1, the radical unpolarised
isotropic = molecule(np.zeros((8, 8)), np.zeros((2, 2)))
times = np.array([0.0, 0.02, 0.045, 0.2, 1.0, 10.0, 100.0])
rho = isotropic.evolve(START, times)
isotropic.check(rho)
print(" time/ns    D_S     D_T      Q    ground")
for k, t in enumerate(times):
    shares = [expectation(P, rho["excited"][k]) for P in (P_DS, P_DT, P_Q)] + [np.trace(rho["ground"][k]).real]
    print(f"{t:8.3f}" + "".join(f"{abs(x):8.4f}" for x in shares))
print(f"triplet yield k / (k + k_S) = {1 / TAU_EISC / (1 / TAU_EISC + K_S):.4f}")
```

Without magnetic interactions the story is short: `D_S` empties in 45 ps
into `D_T`, which returns to the ground state in 10 ns, and the quartet
is never populated.

## From triplet and radical to doublet and quartet

"Doublet" and "quartet" are good names only if the exchange is strong.
The zero-field splitting acts on the chromophore pair alone and does not
conserve the total spin: it has elements between `D_T` and `Q`. The six
levels of the triplet manifold against `J_TR`, without a field, show the
change of regime. Each level is two states (Kramers pairs).

```python
J_axis = np.linspace(0.0, 2.5, 126)  # GHz
levels, quartet_share = [], []
for J in J_axis:
    H = in_coupled_basis(excited(J13=J, J23=J, D=D_ZFS, E=E_ZFS)[1])[2:, 2:]  # the block of D_T and Q
    w, v = np.linalg.eigh(H)
    levels.append(w[::2])  # one of each pair
    quartet_share.append((np.abs(v[2:]) ** 2).sum(axis=0)[::2])
levels, quartet_share = np.array(levels), np.array(quartet_share)
for J in (0.0, 0.4, 1.2, 2.5):
    k = int(np.argmin(np.abs(J_axis - J)))
    print(f"J_TR = {J:3.1f} GHz: levels {levels[k]} GHz, quartet share {quartet_share[k]}")
```

```python
from spynach.plotting import plot_time_series

plot_time_series(
    J_axis,
    [levels[:, 0], levels[:, 1], levels[:, 2], -J_axis, 2 * J_axis],
    names=["lower", "middle", "upper", "−J_TR", "+2 J_TR"],
    xlabel="J_TR / GHz",
    ylabel="energy / GHz",
    title="Levels of the triplet manifold against the exchange with the radical, no field",
)
```

![Levels of the triplet manifold against the exchange coupling](figures/eisc-levels.png)

The straight lines `−J_TR` and `+2 J_TR` are the quartet and the doublet without the ZFS.

At `J_TR = 0` the radical is a spectator: the levels are those of the
triplet, `T_z`, `T_x`, `T_y` at −0.8, 0.25 and 0.55 GHz, and every one of
them is ⅔ quartet. No level is "the doublet". With growing `J_TR` the
upper level bends over to `+2 J_TR` and becomes the doublet (90 % from
about `D/3` on); the two lower ones follow `-J_TR` as the quartet, kept
about `2D/3` apart by the ZFS that is left inside it.

The same in dynamics: start in `D_T(+½)` and look for the largest quartet
population. For the pair `D_T(+½)`, `Q(+½)` the ZFS element is
`v = (√2/3) D` and the energy difference `δ = 3 J_TR + D/3`, so the
two-level expression `4v² / (4v² + δ²)` should hold (with `E = 0` and
equal g values, so that only this pair is involved).

```python
dt_up = np.outer(states["D_T +1/2"], states["D_T +1/2"].conj())
v = np.sqrt(2) / 3 * D_ZFS
print(" J_TR/GHz   largest Q population   two-level expression")
for J in (0.01, 0.1, 0.4, 1.2, 4.0, 12.0):
    H = excited(B=B_X, J13=J, J23=J, D=D_ZFS, E=0.0, g_rad=G_CHROM)[1]
    unitary = spynach.coupled_manifolds({"excited": 2 * np.pi * H})
    rho = unitary.evolve({"excited": dt_up}, np.linspace(0, 6, 1201))["excited"]
    largest = max(expectation(P_Q, r) for r in rho)
    delta = 3 * J + D_ZFS / 3
    print(f"{J:8.2f} {largest:16.4f} {4 * v**2 / (4 * v**2 + delta**2):20.4f}")
```

Below `J_TR ≈ D/3` the doublet converts almost completely; above
`J_TR ≈ D` only a small admixture is left, falling as `1/J_TR²`. That
admixture is what the next section lives on: it is the only way the
quartet is filled, and the only way it gets back to the ground state.

## The whole sequence at one orientation

Everything together: light pulse, crossing, spin evolution, return.
`J_TR` = 2 GHz, 0.34 T, the field tilted from the molecular axes
(θ = 40°, φ = 30°), the nitroxide g tensor.

```python
theta, phi = np.radians(40), np.radians(30)
H_e = excited(B=B_X, J13=J_TR, J23=J_TR, D=D_ZFS, E=E_ZFS, theta=theta, phi=phi)[1]
H_g = ground(B=B_X, theta=theta, phi=phi)[1]
cascade = molecule(H_e, H_g)

times = np.geomspace(1e-3, 3e4, 400)  # ns: from 1 ps to 30 µs
rho = cascade.evolve(START, times)
cascade.check(rho)
populations = {
    "D_S": np.array([expectation(P_DS, r) for r in rho["excited"]]),
    "D_T": np.array([expectation(P_DT, r) for r in rho["excited"]]),
    "Q": np.array([expectation(P_Q, r) for r in rho["excited"]]),
    "D_0": cascade.population(rho)["ground"],
}
SZ_GROUND = np.diag([0.5, -0.5])
sz_ground = np.array([expectation(SZ_GROUND, r) for r in rho["ground"]])
sz_excited = np.array([expectation(S[2][2], r) for r in rho["excited"]])

excited_block = cascade.generator[:64, :64]  # the excited molecule by itself: its decay rates
rates = -np.linalg.eigvals(excited_block).real
slow = np.sort(rates[rates > 1e-9])[:4]
peak = int(np.argmax(np.abs(sz_ground)))
print(f"largest quartet population: {populations['Q'].max():.4f}")
print("the four slowest decays of the excited molecule, 1/rate in µs:", np.round(1 / slow / 1e3, 1), f"(doublet: 1/k_TD = {1 / K_TD:.0f} ns)")
print(f"<S_z> of the radical in the ground state: largest {sz_ground[peak]:+.5f} at {times[peak]:.0f} ns, at the end {sz_ground[-1]:+.1e} (fully polarised: ±0.5)")
print(f"back in the ground state after 30 µs: {populations['D_0'][-1]:.4f}")
```

```python
plot_time_series(
    np.log10(times),
    list(populations.values()),
    names=list(populations),
    xlabel="log10(time / ns)",
    ylabel="population",
    title="The whole sequence: crossing, spin mixing, return to the ground state",
)
```

![Populations of the doublets, the quartet and the ground state](figures/eisc-cascade.png)

```python
plot_time_series(
    np.log10(times),
    [sz_ground, sz_excited],
    names=["radical in the ground state", "radical in the excited molecule"],
    xlabel="log10(time / ns)",
    ylabel="<S_z>",
    title="Spin polarisation of the radical",
)
```

![Spin polarisation of the radical](figures/eisc-polarisation.png)

Three time scales: the crossing (tens of ps), the decay of the doublet
(tens of ns) and the slow emptying of the quartet (microseconds, a
different time for each sublevel). While the doublet decays, the ZFS
carries a little of it into the quartet, and under one per cent stays
trapped there. The quartet lifetimes are not put in: they are `k_TD`
times the doublet admixture of each quartet state.

The radical in the ground state is polarised for some tens of
nanoseconds, by a fraction of a per cent, and at the end nothing is left.
There is a reason. A mostly-quartet eigenstate `|q>` is filled from
`D_T(m)` in proportion to `|<q|D_T, m>|²` and later decays to the radical
state `m'` in proportion to `|<D_T, m'|q>|²`: the same numbers. The flow
from `+½` through `|q>` to `−½` equals the flow the other way, and the
crossing makes both `m` equally. Only the timing differs, which gives the
transient. A lasting polarisation needs the quartet to be filled in
another way than it is emptied.

## The control: spin–orbit crossing

Ordinary intersystem crossing by spin–orbit coupling fills the zero-field
states `T_x`, `T_y`, `T_z` of the chromophore with unequal probabilities
and does not care about the radical. As jump operators: one per
zero-field state, `K = √(k p) |T_axis><S| ⊗ 1`, with the same total rate.
Everything else stays as it was.

```python
P_ZF = {"x": 0.3, "y": 0.7, "z": 0.0}
pair_basis = np.column_stack(list(pair.values()))  # S, T+, T0, T- as columns


def spin_orbit_jumps(theta, phi):
    """One jump per zero-field state of the triplet, at this orientation of the molecule."""
    lift = np.kron(pair_basis, np.eye(2))
    zfs_only = lift.conj().T @ excited(D=D_ZFS, E=E_ZFS, theta=theta, phi=phi)[1] @ lift
    triplet = zfs_only[2:, 2:].reshape(3, 2, 3, 2)[:, 0, :, 0]  # the 3 x 3 block; the radical is a spectator
    energies, vectors = np.linalg.eigh(triplet)
    expected = {"z": -2 * D_ZFS / 3, "x": D_ZFS / 3 - E_ZFS, "y": D_ZFS / 3 + E_ZFS}
    jumps = []
    for axis, energy in expected.items():
        T_axis = pair_basis[:, 1:] @ vectors[:, int(np.argmin(np.abs(energies - energy)))]
        jumps.append(np.sqrt(P_ZF[axis] / TAU_EISC) * np.kron(np.outer(T_axis, pair["S"].conj()), np.eye(2)))
    return jumps


K_SO = spin_orbit_jumps(theta, phi)
control = molecule(H_e, H_g, crossing=K_SO)
rho_so = control.evolve(START, times)
control.check(rho_so)
quartet_so = np.array([expectation(P_Q, r) for r in rho_so["excited"]])

crossing_only = spynach.coupled_manifolds({"excited": np.zeros((8, 8))}, [("excited", "excited", K) for K in K_SO])
newborn = crossing_only.evolve(START, [1.0])["excited"][0]
print(f"spin–orbit crossing, right after it: Q {expectation(P_Q, newborn):.3f}, D_T {expectation(P_DT, newborn):.3f}")
print(f"largest quartet population: {quartet_so.max():.3f} (spin–orbit), {populations['Q'].max():.4f} (radical-enhanced)")
final = lambda cm: expectation(SZ_GROUND, cm.evolve(START, [1e8])["ground"][0])  # after 0.1 s everything is back
print(f"<S_z> of the radical in the ground state at the end: {final(control):+.4f} (spin–orbit), {final(cascade):+.1e} (radical-enhanced)")
```

```python
plot_time_series(
    np.log10(times),
    [populations["Q"], quartet_so],
    names=["radical-enhanced", "spin–orbit"],
    xlabel="log10(time / ns)",
    ylabel="population of Q",
    title="Quartet population for the two mechanisms (same rates, same Hamiltonian)",
)
```

![Quartet population for the two mechanisms](figures/eisc-control.png)

The two mechanisms differ in what can be observed. Spin–orbit crossing
puts two thirds of the triplets into the quartet at once, where they stay
for microseconds, and it fills the quartet in a different way than the
quartet empties: the radical in the ground state keeps a polarisation.
Radical-enhanced crossing makes the doublet only; the quartet gets what
the ZFS mixes into it, and the polarisation of the radical is a
transient.

## Limits

- **One orientation.** No powder average; the numbers above belong to one
  direction of the field. The sign and size of the polarisation depend on
  it.
- **No spin relaxation**, no ¹⁴N hyperfine coupling of the nitroxide, no
  dipolar coupling between the triplet and the radical. Relaxation in
  particular changes the polarisation that survives at long times.
- **The rates are put in.** The crossing time and the return rate come
  from experiment or are assumed; the model does not compute them from
  the exchange couplings and the energy gap.
- **Small systems.** `coupled_manifolds` works with dense matrices of the
  dimension `sum of n²` over the manifolds (68 here). It is meant for a
  few spins per manifold.
- **Transitions are incoherent.** Coherences between manifolds are not
  kept.

## In the browser

The playground runs the whole sequence of this guide at one orientation
([`try.html#ex-eisc`](https://ajerschow.github.io/spynach/try.html#ex-eisc)).
Its form has `J_TR`, the crossing time, `D` and `E`, the field and its
direction, the return rate, the S₁ lifetime and the mechanism
(radical-enhanced or spin–orbit), and a chooser for the plot: the
populations, the polarisation of the radical, the levels against `J_TR`
or the levels against the field.
