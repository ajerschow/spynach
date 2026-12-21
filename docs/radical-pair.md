# The radical pair mechanism (beta)

A magnetic field of 50 µT, the field of the Earth, shifts the energy of an
electron spin by about a millionth of the thermal energy. It can still
change the outcome of a chemical reaction, if the reaction goes through a
*radical pair*: two radicals made together, so that their two electron
spins start in a definite joint state, a singlet or a triplet. The pair
can react back only from the singlet state (or gives different products
from singlet and triplet), while the hyperfine couplings to the nuclei
turn singlet into triplet and back, coherently, within nanoseconds. The
field changes that motion, and so the share of pairs that react through
each channel. Nothing has to compete with the thermal energy, because the
spins are far from equilibrium for the whole life of the pair.

This guide builds the smallest model that shows the effects described for
radical pairs: the singlet–triplet beats, the yield of the reaction
against the strength of the field, against its direction (the proposed
compass of migratory birds), with spin relaxation, and under a weak
radiofrequency field. The pair and its two products are three density
matrices joined by jump operators: `spynach.coupled_manifolds`. The
companion notebook is
[`notebooks/radical-pair.ipynb`](notebooks/radical-pair.ipynb)
([interactive figures on nbviewer](https://nbviewer.org/github/ajerschow/spynach/blob/main/docs/notebooks/radical-pair.ipynb)).

`coupled_manifolds` and this guide are new and in beta: the interface may
still change.

## Contents

1. [The reaction and the parameters](#the-reaction-and-the-parameters)
2. [The spin system](#the-spin-system)
3. [Singlet and triplet](#singlet-and-triplet)
4. [The reaction as jump operators](#the-reaction-as-jump-operators)
5. [Beats between singlet and triplet](#beats-between-singlet-and-triplet)
6. [The yield against the strength of the field](#the-yield-against-the-strength-of-the-field)
7. [The yield against the direction of the field](#the-yield-against-the-direction-of-the-field)
8. [A radiofrequency field](#a-radiofrequency-field)
9. [Limits, and tools for larger pairs](#limits-and-tools-for-larger-pairs)
10. [In the browser](#in-the-browser)

## The reaction and the parameters

```
            k_S
   S product <---  [A• B•] singlet  <=== hyperfine, Zeeman, exchange ===>  [A• B•] triplet  --->  T product
                                                                                             k_T
```

The pair is made in the singlet state. Singlet pairs react with the rate
constant `k_S` to the singlet product, triplet pairs with `k_T` to the
triplet product. The *singlet yield* is the share of pairs that end as
singlet product. This is the scheme of Rodgers and Hore
(doi:10.1073/pnas.0711968106); the signatures looked for below are those
listed by Hore (doi:10.3389/fonc.2025.1539718).

Radical A has one nucleus of spin 1/2 with a hyperfine coupling, radical
B has none. The pair has

- the Zeeman interaction of both electrons, 28.025 MHz per mT;
- the hyperfine coupling of electron A with the nucleus, a tensor with the
  isotropic part `a` and the axial part `T`: principal values
  `a − T`, `a − T`, `a + 2T`;
- optionally the exchange coupling of the two electrons, `−2 J S_A.S_B`,
  so that the triplet lies `2J` below the singlet for positive `J`.

Couplings and fields are in mT (1 mT is 28.025 MHz for an electron), times
in µs.

| Quantity | Value | Source |
|---|---|---|
| Hyperfine coupling `a` | 0.5 mT (14 MHz) | the value of the model of Rodgers and Hore; ¹H and ¹⁴N couplings of organic radicals are 0.01 to 1 mT |
| Axial part `T` | 0 or 0.3 mT | assumed, for the compass |
| Field | 50 µT | the field of the Earth, 25 to 65 µT |
| Lifetime `1/k_S = 1/k_T` | 1 µs | about what a compass needs: long enough for a 1.4 MHz precession to act (Rodgers and Hore; Hore and Mouritsen, doi:10.1146/annurev-biophys-032116-094545) |
| Exchange `J` | 0, or 1 mT | assumed; it falls off steeply with the separation of the radicals |
| Radiofrequency field | 5 µT | assumed, strong for clarity; the behavioural tests used fields below 1 µT (Ritz et al., doi:10.1098/rsif.2009.0456.focus) |

## The spin system

An ordinary Spynach spin system of two electrons and one proton in the
Zeeman product basis (`zeeman-hilb`), in the laboratory frame
(`labframe`: nothing is neglected, which matters because the hyperfine
coupling is ten times the Zeeman interaction here). A scalar coupling `c`
(Hz) means `c S_A.S_B`, so the exchange is entered as `c = −2J`.
`spynach.orientation` turns the molecule and leaves the field along the
laboratory z axis: with the Euler angles `(0, theta, 0)` the field makes
the angle `theta` with the axis of the hyperfine tensor.

```python
import numpy as np
import scipy.linalg as sla

import spynach

np.set_printoptions(precision=4, suppress=True, linewidth=150)

GAMMA = 28.02495  # MHz per mT: the free electron
G_E = 2.0023193
A_ISO = 0.5  # mT
B_EARTH = 0.05  # mT
K = 1.0  # 1/us: both recombination rate constants


def dense(matrix):
    return np.asarray(matrix.toarray() if hasattr(matrix, "toarray") else matrix)


def pair(B0=B_EARTH, a=A_ISO, T=0.0, J=0.0, theta=0.0):
    """The radical pair: couplings and field in mT. Returns the spin system and its Hamiltonian in rad/us."""
    hyperfine = 1e6 * GAMMA * (a * np.eye(3) + T * np.diag([-1.0, -1.0, 2.0]))  # Hz
    spin_system = spynach.create(
        {"isotopes": ["E", "E", "1H"], "magnet": 1e-3 * B0},
        {
            "zeeman": {"matrix": [np.eye(3) * G_E, np.eye(3) * G_E, np.zeros((3, 3))]},
            "coupling": {
                "scalar": [[0.0, -2e6 * GAMMA * J, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
                "matrix": [[None, None, hyperfine], [None, None, None], [None, None, None]],
            },
        },
    )
    spin_system = spynach.basis(spin_system, {"formalism": "zeeman-hilb", "approximation": "none"})
    spin_system = spynach.assume(spin_system, "labframe")
    H, Q = spynach.hamiltonian(spin_system, aniso=True)  # the isotropic part and the anisotropic parts
    H = H + spynach.orientation(Q, [0.0, theta, 0.0])
    return spin_system, dense(H) * 1e-6  # rad/s -> rad/us


spin_system, H_earth = pair()
print("levels at 50 uT (MHz):", np.linalg.eigvalsh(H_earth) / (2 * np.pi))
```

## Singlet and triplet

The two electrons have four joint states: the singlet `S` and the triplet
states `T+`, `T0`, `T−`. With the nucleus the pair has eight states, and
`P_S` projects on the two of them in which the electrons are a singlet.
The pair is born in the singlet state with an unpolarised nucleus,
`rho0 = P_S / 2`.

```python
up, down = np.array([1.0, 0.0]), np.array([0.0, 1.0])
ELECTRONS = {
    "S": (np.kron(up, down) - np.kron(down, up)) / np.sqrt(2),
    "T+": np.kron(up, up),
    "T0": (np.kron(up, down) + np.kron(down, up)) / np.sqrt(2),
    "T-": np.kron(down, down),
}
BRA = {name: np.kron(vector[None, :], np.eye(2)) for name, vector in ELECTRONS.items()}  # 2 x 8: <state| (x) 1
P_S = BRA["S"].T @ BRA["S"]
P_T = np.eye(8) - P_S
SINGLET_BORN, TRIPLET_BORN = P_S / 2, P_T / 6

S = [[dense(spynach.operator(spin_system, label, k)) for label in ("Lx", "Ly", "Lz")] for k in range(2)]
S_A_dot_S_B = sum(S[0][axis] @ S[1][axis] for axis in range(3))
print("P_S = 1/4 - S_A.S_B:", np.allclose(P_S, np.eye(8) / 4 - S_A_dot_S_B))
```

## The reaction as jump operators

A pair that reacts leaves the three-spin system: the product keeps the
nucleus and has no unpaired electron. In `spynach.coupled_manifolds` the
pair and the two products are three manifolds, and a reaction is a jump
operator from one to another. `<S| ⊗ 1` is a 2 × 8 matrix: it takes a
pair with singlet electrons to the nuclear state it leaves behind. With
the factor `√k_S` it removes singlet pairs at the rate `k_S`, and the
three operators `√k_T <T_m| ⊗ 1` do the same for the triplet. Inside the
pair these jumps give the loss term `−(k_S/2) {P_S, ρ} − (k_T/2) {P_T, ρ}`,
the recombination term of Haberkorn that is commonly used for radical pairs
(for it and its alternatives see Hino et al., doi:10.1063/5.0314129).

Spin relaxation enters in the same way. The simplest kind is
singlet–triplet dephasing, as random fluctuations of the exchange coupling
cause it: the jump `√(k_STD / 2) (P_S − P_T)` inside the pair lets the
coherence between singlet and triplet decay at the rate `k_STD` and
moves no population.

```python
def reaction(H, k_S=K, k_T=K, k_STD=0.0):
    """The pair with Hamiltonian H (rad/us) and its two products; rate constants in 1/us."""
    jumps = [("pair", "singlet product", np.sqrt(k_S) * BRA["S"])]
    jumps += [("pair", "triplet product", np.sqrt(k_T) * BRA[name]) for name in ("T+", "T0", "T-")]
    if k_STD:
        jumps.append(("pair", "pair", np.sqrt(k_STD / 2) * (P_S - P_T)))
    nucleus = np.zeros((2, 2))  # the products: the nucleus alone, no Hamiltonian in this model
    return spynach.coupled_manifolds({"pair": H, "singlet product": nucleus, "triplet product": nucleus}, jumps)


def rate_operator(jumps):
    return sum(K_jump.conj().T @ K_jump for K_jump in jumps)


singlet_channel = [np.sqrt(0.7) * BRA["S"]]
triplet_channel = [np.sqrt(0.2) * BRA[name] for name in ("T+", "T0", "T-")]
print("singlet jumps remove at k_S P_S:", np.allclose(rate_operator(singlet_channel), 0.7 * P_S))
print("triplet jumps remove at k_T P_T:", np.allclose(rate_operator(triplet_channel), 0.2 * P_T))
```

The yields are the populations of the products at long times. They can
be had without following the time: the generator `G` of
`coupled_manifolds` gives `dv/dt = G v` for the stacked density matrices,
the pair block of `G` is invertible because every pair reacts, and the
time integral of the pair's density matrix is `−G_pair⁻¹ v0`. One linear
solve gives the yields.

```python
N_PAIR = 64  # the pair block of the generator: 8 x 8 density matrix


def yields(model, start=SINGLET_BORN):
    """Singlet and triplet yield: the product populations at infinite time."""
    G = model.generator
    v0 = model.stack({"pair": start})
    lived = -np.linalg.solve(G[:N_PAIR, :N_PAIR], v0[:N_PAIR])  # integral of the pair's density matrix
    products = model.split(np.concatenate([np.zeros(N_PAIR), G[N_PAIR:, :N_PAIR] @ lived]))
    return np.trace(products["singlet product"]).real, np.trace(products["triplet product"]).real


model_earth = reaction(H_earth)
yield_solved = yields(model_earth)
late = model_earth.evolve({"pair": SINGLET_BORN}, [0.0, 40.0])
model_earth.check(late)
yield_evolved = model_earth.population(late)["singlet product"][-1]
print(f"singlet yield at 50 uT: {yield_solved[0]:.6f} (solve), {yield_evolved:.6f} (after 40 lifetimes)")
print(f"singlet and triplet yield add up to {sum(yield_solved):.12f}")
```

## Beats between singlet and triplet

Without reaction the singlet probability `p_S(t) = Tr(P_S ρ(t))` shows
what the Hamiltonian does. With one nucleus of spin 1/2 it has closed
forms at both ends of the field scale (`a` as angular frequency):

- no field: `p_S = 5/8 + 3/8 cos(a t)`. The pair is never more than
  three quarters triplet, and the mean is 5/8;
- strong field: `p_S = 1/2 + 1/2 cos(a t / 2)`. Only `T0` is reached,
  `T+` and `T−` are too far away in energy, and the mean is 1/2.

A field of 50 µT is neither: it adds a slow motion, of the order of the
1.4 MHz Larmor frequency, on top of the 14 MHz beat. This slow motion
opens the way to triplet states that the hyperfine coupling alone does
not reach, and the mean singlet probability falls below both limits.

```python
OMEGA_A = 2 * np.pi * GAMMA * A_ISO  # rad/us
time_axis = np.linspace(0.0, 1.0, 801)  # us


def singlet_probability(H, times, start=SINGLET_BORN):
    rho = spynach.coupled_manifolds({"pair": H}).evolve({"pair": start}, times)["pair"]
    return np.einsum("ij,tji->t", P_S, rho).real


beats = {name: singlet_probability(pair(B0=B0)[1], time_axis) for name, B0 in (("zero", 0.0), ("earth", B_EARTH))}
beats["strong"] = singlet_probability(pair(B0=1000.0)[1], time_axis)
closed_zero = 5 / 8 + 3 / 8 * np.cos(OMEGA_A * time_axis)
closed_strong = 1 / 2 + 1 / 2 * np.cos(OMEGA_A * time_axis / 2)
print(f"no field, largest difference from 5/8 + 3/8 cos(a t):     {np.abs(beats['zero'] - closed_zero).max():.1e}")
print(f"1 T, largest difference from 1/2 + 1/2 cos(a t / 2):      {np.abs(beats['strong'] - closed_strong).max():.1e}")
for name in ("zero", "earth", "strong"):
    print(f"mean singlet probability over 1 us, {name:6s}: {beats[name].mean():.3f}")

reacting = model_earth.evolve({"pair": SINGLET_BORN}, time_axis)
product = model_earth.population(reacting)["singlet product"]
```

```python
from spynach.plotting import plot_time_series

plot_time_series(
    time_axis,
    [beats["zero"], beats["earth"], product],
    names=["no field", "50 µT", "S product, 50 µT"],
    xlabel="time / µs",
    ylabel="singlet probability, product",
    title="Singlet probability of a pair that does not react, and the singlet product of one that does",
)
```

![Singlet probability without field and at 50 µT, and the singlet product](figures/radical-pair-beats.png)

The product grows in steps: it is made while the pair is singlet.

## The yield against the strength of the field

With equal rate constants the singlet yield is `k ∫ p_S(t) exp(−k t) dt`,
so the closed forms above give the two ends of the curve:
`5/8 + 3/8 k²/(k² + a²)` without field and `1/2 + 1/2 k²/(k² + a²/4)` in
a strong field. In between:

- the **low-field effect**: a field much weaker than the hyperfine
  coupling *lowers* the singlet yield, most at about 0.1 mT here. It
  needs a pair that lives long enough for the slow motion of the last
  section: with a lifetime of 0.05 µs the yield at 50 µT is nearly that
  without field;
- the **saturation**: above the hyperfine coupling, `T+` and `T−` are
  cut off and the yield settles at the strong-field value. Experimental
  curves are described by the field `B½` at which half of that change is
  reached, which is of the size of the hyperfine couplings;
- with an **exchange coupling** larger than the hyperfine coupling the
  singlet is 2J away from all triplet states, and the pair stays singlet,
  except where the field brings one of `T+`, `T−` back to the singlet:
  a dip of the yield at `B = 2|J|`.

```python
field_axis = np.logspace(-3, np.log10(30.0), 121)  # mT


def singlet_yield(B0, k=K, start=SINGLET_BORN, k_STD=0.0, **couplings):
    return yields(reaction(pair(B0=B0, **couplings)[1], k, k, k_STD), start)[0]


yield_field = np.array([singlet_yield(B0) for B0 in field_axis])
yield_field_short = np.array([singlet_yield(B0, k=20.0) for B0 in field_axis])
yield_field_exchange = np.array([singlet_yield(B0, J=1.0) for B0 in field_axis])
yield_zero = singlet_yield(0.0)
zero_closed = 5 / 8 + 3 / 8 * K**2 / (K**2 + OMEGA_A**2)
strong_closed = 1 / 2 + 1 / 2 * K**2 / (K**2 + OMEGA_A**2 / 4)
dip = int(np.argmin(yield_field))
print(f"no field: {yield_zero:.5f}, closed form {zero_closed:.5f}")
print(f"30 mT:    {yield_field[-1]:.5f}, closed form for a strong field {strong_closed:.5f}")
print(f"lowest:   {yield_field[dip]:.4f} at {1e3 * field_axis[dip]:.0f} uT")
at_earth = int(np.argmin(np.abs(field_axis - B_EARTH)))
print(f"lifetime 0.05 us: {singlet_yield(0.0, k=20.0):.4f} without field, {yield_field_short[at_earth]:.4f} at 50 uT")
exchange_dip = field_axis[int(np.argmin(yield_field_exchange))]
print(f"with J = 1 mT: {yield_field_exchange[0]:.4f} at low field, lowest {yield_field_exchange.min():.4f} at {exchange_dip:.2f} mT")
```

The field axis is logarithmic (the plot helper has linear axes, so the
curves are drawn against `log10` of the field).

```python
plot_time_series(
    np.log10(field_axis),
    [yield_field, yield_field_short, yield_field_exchange],
    names=["lifetime 1 µs", "lifetime 0.05 µs", "1 µs, J = 1 mT"],
    xlabel="log10(field / mT)",
    ylabel="singlet yield",
    title="Singlet yield against the field: low-field effect, saturation, and the crossing at 2J",
)
```

![Singlet yield against the strength of the field](figures/radical-pair-field.png)

## The yield against the direction of the field

A compass needs a yield that depends on the *direction* of the field.
The isotropic model above has none: turning the field turns nothing. The
direction enters through the anisotropic part of a hyperfine tensor, in a
pair that is held in place. With the axial part `T` the yield depends on
the angle between the field and the axis of the tensor, and it is the same
for a field and its reverse: such a compass senses the inclination of the
field lines and not north and south, as is found for birds (Ritz et al.;
Hore and Mouritsen).

```python
T_AXIAL = 0.3  # mT
angle_axis = np.linspace(0.0, 180.0, 73)  # degrees


def compass(k=K, k_STD=0.0, T=T_AXIAL, B0=B_EARTH):
    return np.array([singlet_yield(B0, k=k, k_STD=k_STD, T=T, theta=np.radians(angle)) for angle in angle_axis])


compass_curves = {
    "1 us": compass(),
    "0.1 us": compass(k=10.0),
    "1 us, dephasing 100 /us": compass(k_STD=100.0),
    "isotropic": compass(T=0.0),
}
for name, curve in compass_curves.items():
    print(f"{name:25s} yield {curve.min():.4f} to {curve.max():.4f}: anisotropy {curve.max() - curve.min():.4f}")
```

```python
plot_time_series(
    angle_axis,
    list(compass_curves.values()),
    names=["lifetime 1 µs", "lifetime 0.1 µs", "1 µs, dephasing 100 /µs", "isotropic coupling"],
    xlabel="angle between the field and the hyperfine axis / degrees",
    ylabel="singlet yield",
    title="Singlet yield at 50 µT against the direction of the field",
)
```

![Singlet yield at 50 µT against the direction of the field](figures/radical-pair-compass.png)

A pair that lives 0.1 µs has no time for a 1.4 MHz precession, and
dephasing much faster than that precession also takes the coherent motion
away: the anisotropy shrinks. This is why the compass needs lifetimes and coherence times of
about a microsecond. One nucleus gives an anisotropy far larger than real
radicals do: with many nuclei of different tensors the effects partly
cancel, and the anisotropies calculated for realistic radicals are much
smaller.

## A radiofrequency field

A weak field that oscillates at the frequency of a transition of the pair
changes the yield as well: reaction-yield-detected magnetic resonance.
Radical B has no hyperfine coupling, so its electron has one transition,
at the Larmor frequency, 1.4 MHz at 50 µT. Birds were reported to be
disoriented by such a field at just this frequency, which was read as a
sign of a pair with one radical free of hyperfine couplings (Ritz et al.);
the size of the fields that sufficed is not explained by this model. For
the later experiments and what the mechanism can and cannot account for,
see Hore and Mouritsen and Gerhards et al.
(doi:10.1021/acs.chemrev.5c00178).

The Hamiltonian is now periodic in time, `H0 + V cos(2π f t)`. The
rotating frame is no help at 50 µT, where the hyperfine coupling is
larger than the Zeeman interaction, so the period is cut into slices with
a constant Hamiltonian each. The propagators of the slices give the
propagator `M` of a whole period, the time integral over one period, and,
as a geometric series with `(1 − M)⁻¹`, the integral over all periods:
again the yield without following the time. Pairs are made at any time
of the radiofrequency cycle, and the backward recurrence in the function
gives the yield for a start at every slice; the mean is returned.

```python
def oscillating(B1, angle):
    """Coupling of both electrons to a field B1 (mT) at an angle (radians) to the static field, in rad/us."""
    return 2 * np.pi * GAMMA * B1 * sum(np.sin(angle) * S[k][0] + np.cos(angle) * S[k][2] for k in range(2))


def radiofrequency_yield(H0, V, frequency, k_S=K, k_T=K, k_STD=0.0, start=SINGLET_BORN, slices=32):
    """Singlet yield under H0 + V cos(2 pi f t), f in MHz, averaged over the time of birth in the cycle."""
    static = reaction(H0, k_S, k_T, k_STD)
    v0 = static.stack({"pair": start})[:N_PAIR]
    step = 1 / (frequency * slices)
    one = np.eye(N_PAIR)
    propagators, integrals = [], []
    for j in range(slices):
        H = H0 + np.cos(2 * np.pi * (j + 0.5) / slices) * V
        L = reaction(H, k_S, k_T, k_STD).generator[:N_PAIR, :N_PAIR]
        E = sla.expm(L * step)
        propagators.append(E)
        integrals.append(np.linalg.solve(L, E - one))  # integral of exp(L t) over the slice
    period, within = one, np.zeros_like(one)
    for E, I in zip(propagators, integrals):
        within = within + I @ period
        period = E @ period
    lived = within @ np.linalg.inv(one - period)  # a pair born at the start of the cycle, all periods
    mean = lived / slices
    for E, I in zip(propagators[:0:-1], integrals[:0:-1]):
        lived = I + lived @ E  # born one slice earlier
        mean = mean + lived / slices
    gain = static.generator[N_PAIR:, :N_PAIR] @ (mean @ v0)
    products = static.split(np.concatenate([np.zeros(N_PAIR), gain]))
    return np.trace(products["singlet product"]).real


K_SLOW = 0.2  # 1/us: a lifetime of 5 us
B1 = 0.005  # mT
static_yield = yields(reaction(H_earth, K_SLOW, K_SLOW))[0]
frequency_axis = np.linspace(0.2, 3.0, 57)  # MHz
V_perpendicular, V_parallel = oscillating(B1, np.pi / 2), oscillating(B1, 0.0)
rf_perpendicular = np.array([radiofrequency_yield(H_earth, V_perpendicular, f, K_SLOW, K_SLOW) for f in frequency_axis])
rf_parallel = np.array([radiofrequency_yield(H_earth, V_parallel, f, K_SLOW, K_SLOW) for f in frequency_axis])
resonance = frequency_axis[int(np.argmax(np.abs(rf_perpendicular - static_yield)))]
print(f"static yield at 50 uT, lifetime 5 us: {static_yield:.4f}")
print(f"largest change, field across: {np.abs(rf_perpendicular - static_yield).max():.4f} at {resonance:.2f} MHz")
print(f"Larmor frequency of the free electron at 50 uT: {GAMMA * B_EARTH:.2f} MHz")
print(f"largest change, field along:  {np.abs(rf_parallel - static_yield).max():.4f}")
```

```python
plot_time_series(
    frequency_axis,
    [rf_perpendicular, rf_parallel, np.full_like(frequency_axis, static_yield)],
    names=["5 µT across the static field", "5 µT along the static field", "no radiofrequency field"],
    xlabel="frequency / MHz",
    ylabel="singlet yield",
    title="Singlet yield at 50 µT under a radiofrequency field, lifetime 5 µs",
)
```

![Singlet yield at 50 µT against the frequency of a weak oscillating field](figures/radical-pair-rf.png)

The line at 1.4 MHz is the Larmor frequency of radical B, and it appears
for an oscillating field across the static field, as in magnetic
resonance. The second line, at half that frequency, belongs to radical A:
in a field much weaker than the hyperfine coupling its electron and
nucleus form a total spin 1, which precesses half as fast as a free
electron. A field along the static one has no such lines and hardly
changes the yield. A line is about as wide as the
larger of the decay rate of the pair and the strength of the oscillating
field, so a weak field acts only on a long-lived pair: at 5 µT the
electron turns at 0.14 MHz, once in 7 µs.

## Limits, and tools for larger pairs

- **One nucleus.** Real radicals have tens of coupled nuclei, and the
  beats, the low-field effect and the anisotropy are all smaller and
  smoother. `coupled_manifolds` works with dense matrices of the
  dimension `sum of n²` over the manifolds (72 here, 288 with a second
  spin-1/2 nucleus); it is meant for a few spins.
- **No dipolar coupling** between the two electrons, which at the
  distances in proteins is of the size of the hyperfine couplings, and
  no g anisotropy.
- **Simple kinetics and relaxation.** Exponential recombination with the
  Haberkorn term, no diffusion or re-encounters, no further reaction
  steps; relaxation only as singlet–triplet dephasing put in by hand.
- **One orientation**, no average over orientations or over a
  distribution of pairs.
- **Tools for more.** [RadicalPy](https://github.com/lmantill/radicalpy)
  (Antill and Vatai, doi:10.1021/acs.jctc.4c00887) is a Python package
  for radical pairs with databases of hyperfine couplings, kinetics and
  relaxation models, and semiclassical and tensor-network methods for many
  nuclei; the numbers of this guide are tested against it
  (`tests/unit/test_radical_pair_radicalpy.py`).
  [MolSpin](https://github.com/MolSpin-Group/MolSpin) is a C++ program for
  the same field. Spinach has the experiments `rydmr` and `rydmr_exp` and
  radical pair kinetics in its kernel (`inter.chem.rp_*`); Spynach does
  not port them, see [coming from Spinach](coming-from-spinach.md).

## In the browser

The playground runs this model
([`try.html#ex-radical-pair`](https://ajerschow.github.io/spynach/try.html#ex-radical-pair)).
Its form has the hyperfine coupling and its axial part, the exchange, the
field and its direction, the lifetime and the ratio of the two rate
constants, the dephasing rate, the state in which the pair is born, the
radiofrequency field, and a chooser for the plot: the beats, the yield
against the strength of the field, against its direction, or against the
radiofrequency.
