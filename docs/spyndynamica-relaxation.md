# Redfield relaxation in closed form with SpynDynamica

Relaxation rates as formulas: declare the interactions that fluctuate, and read the element of the Redfield
relaxation superoperator between any two operators as a SymPy expression in the coupling constants and the
spectral densities. Interactions are added in one line each and switched on and off, so the contribution of
every mechanism and of every cross-correlation can be read separately.

This is an extension of [SpynDynamica](spyndynamica.md): SpinDynamica itself has phenomenological relaxation
only ([Coming from SpinDynamica](coming-from-spindynamica.md)). The method is that of I. Kuprov,
N. Wagner-Rundell and P. J. Hore, *Bloch-Redfield-Wangsness theory engine implementation using symbolic
processing software*, J. Magn. Reson. 184 (2007) 196, doi:10.1016/j.jmr.2006.09.023; work that uses this module
should cite it, together with the SpinDynamica publication (C. Bengs, M. H. Levitt, Magn. Reson. Chem. (2017),
doi:10.1002/mrc.4642). For numerical relaxation superoperators of larger spin systems see Spynach's
[Relaxation](relaxation.md) and [Relaxation pathways](relaxation-pathways.md) guides.

## Contents

1. [The method](#the-method)
2. [A pair of spins: dipolar relaxation](#a-pair-of-spins-dipolar-relaxation)
3. [Like and unlike spins](#like-and-unlike-spins)
4. [Rates between chosen operators](#rates-between-chosen-operators)
5. [Shielding anisotropy, symmetric and antisymmetric](#shielding-anisotropy-symmetric-and-antisymmetric)
6. [Switching interactions and cross-correlation](#switching-interactions-and-cross-correlation)
7. [Singlet order and tensor norms](#singlet-order-and-tensor-norms)
8. [Quadrupolar relaxation and zero-field splitting](#quadrupolar-relaxation-and-zero-field-splitting)
9. [Spin rotation, random fields and scalar relaxation](#spin-rotation-random-fields-and-scalar-relaxation)
10. [Electrons and paramagnetic relaxation](#electrons-and-paramagnetic-relaxation)
11. [Spectral densities, motions and numbers](#spectral-densities-motions-and-numbers)
12. [Couplings in the static Hamiltonian and frequency shifts](#couplings-in-the-static-hamiltonian-and-frequency-shifts)
13. [Equations of motion and thermal equilibrium](#equations-of-motion-and-thermal-equilibrium)
14. [Your own interaction](#your-own-interaction)
15. [A form in the browser](#a-form-in-the-browser)
16. [Checks and limits](#checks-and-limits)

## The method

An interaction `μ` is a sum of irreducible spherical tensors, `H = Σ (−1)^m A(l, −m) T(l, m)`: spin operators
`T(l, m)` in the laboratory frame and spatial components `A(l, k)` that are fixed in the molecule and reach the
laboratory frame through Wigner functions of its orientation. The average over the orientations of two Wigner
functions at times `τ` apart is `δ δ g_l(τ)/(2l + 1)`, and the integral over `τ` turns `g_l` into the spectral
density `J_l(ω)` at the frequency `ω` at which the spin operator oscillates under the static Hamiltonian. The
relaxation superoperator in `dρ/dt = R ρ` is therefore

    R ρ = − Σ_{μ ν} Σ_l C_l(μ, ν)/(2l + 1) Σ_m Σ_ω J_l(ω) [T_μ(l, m), [(T_ν(l, m)†)_ω, ρ]]

with `C_l(μ, ν) = Σ_k A_μ(l, k) A_ν(l, k)*`, which for Cartesian tensors is the Frobenius product of their
parts of rank `l`. The terms with `μ = ν` are the auto-correlated rates and the others the cross-correlated
ones. The static Hamiltonian is diagonal in the Zeeman basis, so splitting an operator into its parts `X_ω`
is exact; no interaction-frame exponential and no integral is ever written down. The secular approximation is
not applied unless you ask for it.

The spectral densities carry no factor `2/5`: for isotropic rotational diffusion
`J(ω) = τ_c/(1 + ω² τ_c²)`. Frequencies and coupling constants are in rad/s.

## A pair of spins: dipolar relaxation

`Relaxation` takes the spin system; `add` takes the interactions. `R1` and `R2` are the rates of `Iz` and `I+`
of a spin, and `cross_relaxation` the rate between `Iz` of two spins
([playground](https://ajerschow.github.io/spynach/try.html#ex-sd-redfield)):

```python
import sympy as sp

import spyndynamica as sd
from spyndynamica import Relaxation, SpinSystem

b = sp.Symbol("b", real=True)
s = SpinSystem({"H": 1 / 2, "C": 1 / 2})
rx = Relaxation(s).add(sd.dipolar("H", "C", b))
print(rx.R1("C"))
print(rx.cross_relaxation("C", "H"))
print(rx.R2("C"))
rx.R1("C")
```

These are the Solomon equations, `b²/10 [J(ω_H − ω_C) + 3 J(ω_C) + 6 J(ω_H + ω_C)]` and
`b²/10 [6 J(ω_H + ω_C) − J(ω_H − ω_C)]`, and the transverse rate
`b²/20 [4 J(0) + 3 J(ω_C) + 6 J(ω_H) + J(ω_H − ω_C) + 6 J(ω_H + ω_C)]` (the spectral densities are even, and
are written with the first Larmor frequency positive). Every spin got its own Larmor frequency
`omega_<label>`. `dipolar(first, second, b, axis=...)` is `b (3 (I·e)(S·e) − I·S)` with the unit vector `e`
given as polar angles `(θ, φ)` or as a vector in the molecular frame (the z axis by default); for a number use
`sd.dipolar_coupling("1H", "13C", r)`. In a notebook the last line shows the rate typeset.

`rate(a, b)` is `−(a|R|b)` between normalised operators, so a positive number is a decay rate and the
cross-relaxation rate has the sign it has in the Solomon equations; `element(a, b)` is `(a|R|b)` itself.
`normalize="source"` divides by `(a|a)` instead of `sqrt((a|a)(b|b))`, and `normalize=False` by nothing.

## Like and unlike spins

The same `dipolar` serves homonuclear and heteronuclear pairs. What tells them apart is the static
Hamiltonian: give two spins the same Larmor frequency and the flip-flop part of their coupling no longer
oscillates, which changes the rates.

```python
w = sp.Symbol("omega", real=True)
pair = SpinSystem(2)
like = Relaxation(pair, zeeman={1: w, 2: w}).add(sd.dipolar(1, 2, b))
print(like.R1())  # both spins together: (3/10) b² [J(ω) + 4 J(2ω)]
print(like.R2())  # (3/20) b² [3 J(0) + 5 J(ω) + 2 J(2ω)]
print(like.R1(1))  # one spin alone
print(like.cross_relaxation(1, 2))  # b²/10 [6 J(2ω) − J(0)]: negative for slow motion
print(sp.simplify(like.R1(extreme_narrowing=True) / like.R1(1, extreme_narrowing=True)))
```

The last line is the ratio 3/2 between the non-selective and the selective recovery rate in extreme
narrowing (`extreme_narrowing=True` writes one correlation time per rank, `tau_2` here). A shift difference
that is small against the Larmor frequency stays in the formula:

```python
delta = sp.Symbol("delta", real=True)
nearly = Relaxation(pair, zeeman={1: w, 2: w + delta}).add(sd.dipolar(1, 2, b))
print(nearly.cross_relaxation(1, 2))  # J(δ) where the like spins have J(0)
```

## Rates between chosen operators

`rate` takes any two operators of the spin system: build them with `s.I` (one spin, a list of spins or all of
them), with products `@`, and with `s.dot(i, j)` for the singlet order `I_i·I_j` of a pair. `table` gives all
rates between a few named operators at once. Three protons at the corners of a triangle, as in a methyl group:

```python
methyl = SpinSystem({"H1": 1 / 2, "H2": 1 / 2, "H3": 1 / 2})
w_H = sp.Symbol("omega_H", real=True)
rm = Relaxation(methyl, zeeman=dict.fromkeys(("H1", "H2", "H3"), w_H))
corner = {"H1": 0, "H2": 2 * sp.pi / 3, "H3": 4 * sp.pi / 3}
for i, j in (("H1", "H2"), ("H2", "H3"), ("H1", "H3")):
    chord = (sp.cos(corner[j]) - sp.cos(corner[i]), sp.sin(corner[j]) - sp.sin(corner[i]), 0)
    rm.add(sd.dipolar(i, j, b, axis=chord))

Fz = methyl.I(None, "z")  # the total Iz of the three protons
print(rm.rate(Fz))
print(rm.rate(methyl.I("H1", "z"), methyl.I("H2", "z")))  # cross-relaxation, the NOESY rate
table = rm.table({"Fz": Fz, "S12": methyl.dot("H1", "H2"), "S23": methyl.dot("H2", "H3")})
print(table)
table
```

The total magnetisation relaxes at `(3/5) b² [J(ω) + 4 J(2ω)]`, twice the rate of a pair because every proton
has two neighbours. The singlet order of one pair is relaxed by the couplings to the third proton and passes
to the singlet order of the other pairs (`S12 <- S23`); it does not mix with `Fz`. The result of `table` is a
`RateTable`: `table.matrix` is the SymPy matrix, `table[i, j]` one element, and a list of operators in place
of the mapping labels the rows with the operators themselves. `matrix(basis)` returns `R` (not `−R`) in an
operator basis such as `sd.cartesian_product_basis(s)` or in a list of operators, and `superoperator()`
returns it as a `Superoperator` for a Liouvillian.

`transfers(a, basis)` asks the opposite question: not the rate between two operators that are known, but what
relaxation makes of one operator. It returns a `RateList` of the operators of a basis that `a` relaxes into,
each with the rate `rate(b, a)`; only the rates that do not vanish are kept. Without a basis it takes the
Cartesian product operators for spins-1/2 and the spherical tensor operators otherwise; a list of operators
serves as well. For the carbon magnetisation of a proton-carbon pair with a shielding anisotropy:

```python
hc = SpinSystem({"H": 1 / 2, "C": 1 / 2})
rhc = Relaxation(hc).add(sd.dipolar("H", "C", b), sd.csa("C", delta=sp.Symbol("delta", real=True)))
made = rhc.transfers(hc.I("C", "z"), sd.cartesian_product_basis(hc))
print(made)
print(len(made), made.targets[0], made.rates[0])
made
```

The list has `Cz` itself with its relaxation rate, `Hz` with the cross-relaxation rate, and the two-spin orders
that the cross-correlation of the two mechanisms feeds. `made.pairs` is the list of `(operator, rate)`,
`made.targets` and `made.rates` its columns, and `made.source` the operator it started from.

Dipolar couplings that share a spin are cross-correlated, which connects `H1z` to the three-spin order:

```python
three = 4 * methyl.I("H1", "z") @ methyl.I("H2", "z") @ methyl.I("H3", "z")
print(rm.rate(methyl.I("H1", "z"), three))
print(rm.by_interaction(methyl.I("H1", "z"), three))
```

`by_interaction` splits a rate by pair of interactions; here only the pair of the two couplings of `H1`
contributes, with the factor `P2(cos 60°) = −1/8` of the angle between them.

## Shielding anisotropy, symmetric and antisymmetric

`csa(spin, ...)` is the anisotropic shielding `field · Σ σ_iz I_i`; `field` is `γ B0` (with the default 1 the
tensor is in rad/s). Give the principal values in Haeberlen's form, `delta = σ_zz − σ_iso` and
`eta = (σ_yy − σ_xx)/delta`, with `euler=` angles or, for an axial tensor, the direction `axis=` of its unique
axis; or give the whole 3 × 3 tensor.

```python
d, eta, w0 = sp.symbols("delta_C eta omega_0", real=True)
one = SpinSystem({"C": 1 / 2})
print(Relaxation(one).add(sd.csa("C", delta=d, eta=eta, field=w0)).R1("C"))
print(Relaxation(one).add(sd.csa("C", delta=d, field=w0)).R2("C"))
```

The first is `(3/10) δ² ω0² (1 + η²/3) J(ω)`, which is `(2/15) (ω0 Δσ)² J(ω)` for an axial tensor with
`Δσ = 3δ/2`. A shielding tensor need not be symmetric. Its antisymmetric part is a tensor of rank 1: it has
its own spectral density `J_1` (for rotational diffusion its correlation time is three times that of rank 2),
and it relaxes transverse magnetisation without a `J(0)` term:

```python
sigma = sd.symbolic_tensor("sigma")  # nine independent elements sigma_xx, sigma_xy, ...
general = Relaxation(one).add(sd.csa("C", sigma, field=w0))
print(general.interactions["CSA(C)"].ranks)  # [1, 2]
anti = sd.antisymmetric_part(sigma)
only_anti = Relaxation(one).add(sd.csa("C", anti, field=w0))
print(only_anti.R1("C"), "|", only_anti.R2("C"))
print(sp.simplify(only_anti.R1("C") / sd.frobenius_norm(anti) ** 2))
```

`isotropic_part`, `antisymmetric_part` and `symmetric_part` are the parts of rank 0, 1 and 2 of a 3 × 3
matrix, and `frobenius_norm` is `sqrt(Σ |A_ij|²)`. The isotropic part does not depend on the orientation and
does not relax. `csa(spin, antisymmetric=(x, y, z))` adds an antisymmetric part to principal values, with
`σ_yz − σ_zy = 2x` and cyclic.

## Switching interactions and cross-correlation

Every interaction has a name (`DD(H,C)`, `CSA(C)`, ...; `name=` sets another). `off`, `on` and `only` switch
interactions, `cross(False)` drops all cross-correlated terms, and adding an interaction under a name that
exists replaces it. Here the shielding tensor of the carbon is axial with its axis at the angle `θ` to the
bond:

```python
theta = sp.Symbol("theta", real=True)
rx.add(sd.csa("C", delta=d, axis=(theta, 0), field=w0))
Cz = s.I("C", "z")
two_spin = 2 * s.I("C", "z") @ s.I("H", "z")
print(rx.R1("C"))  # dipolar and shielding terms
print(rx.rate(Cz, two_spin))  # the cross-correlated rate between Cz and 2 Cz Hz
print(rx.cross(False).rate(Cz, two_spin))  # 0 without the cross terms
rx.cross(True)
print(rx.off("CSA(C)").R1("C"))  # dipolar only
print(rx.only("CSA(C)").R1("C"))  # shielding only
rx.on()
print(rx.by_interaction(s.I("C", "+")))
```

The cross-correlated rate is proportional to `b δ ω0 (3 cos²θ − 1) J(ω_C)`: it vanishes at the magic angle.
In `by_interaction` the key `(name, name)` is an auto-correlated term and `(name, other)` the sum of the two
cross terms of that pair. `strength` gives the product `C_l` of two interactions directly:

```python
print(sd.dipolar("H", "C", b).strength(sd.csa("C", delta=d, axis=(theta, 0), field=w0)))
```

## Singlet order and tensor norms

The singlet order of a pair of like spins is immune to their mutual dipolar coupling and is relaxed by the
difference of their shielding tensors. With general tensors and in extreme narrowing the rate is a sum of two
squared norms, one for the antisymmetric and one for the symmetric parts of the difference
(G. Pileio et al., J. Am. Chem. Soc. 134 (2012) 17494):

```python
gamma, B0 = sp.symbols("gamma B0", real=True)
sigma_1, sigma_2 = sd.symbolic_tensor("sigma", 1), sd.symbolic_tensor("sigma", 2)
singlet = Relaxation(pair, zeeman={1: w, 2: w}, extreme_narrowing=True)
singlet.add(sd.csa(1, sigma_1, field=gamma * B0), sd.csa(2, sigma_2, field=gamma * B0), sd.dipolar(1, 2, b))
order = pair.dot(1, 2)
rate = singlet.rate(order)
tau_1, tau_2 = sp.symbols("tau_1 tau_2", positive=True)
difference = sigma_1 - sigma_2
norms = sp.Rational(2, 9) * gamma**2 * B0**2 * (
    tau_1 * sd.frobenius_norm(sd.antisymmetric_part(difference)) ** 2
    + tau_2 * sd.frobenius_norm(sd.symmetric_part(difference)) ** 2
)
print(sp.expand(rate - norms) == 0)
print(sorted(singlet.by_interaction(order)))
```

The dipolar coupling does not appear among the contributions, and equal tensors give no relaxation at all.

## Quadrupolar relaxation and zero-field splitting

`quadrupolar(spin, Cq, eta)` is the coupling `Cq/(4I(2I − 1)) [3 Iz² − I(I + 1) + η (Ix² − Iy²)]` of a spin
`I ≥ 1`, with `Cq = e²qQ/ħ` in rad/s and `euler=` for the orientation of its principal axes. For deuterium:

```python
Cq = sp.Symbol("C_q", real=True)
deuteron = SpinSystem({"D": 1})
rq = Relaxation(deuteron).add(sd.quadrupolar("D", Cq, eta))
print(rq.R1("D"))  # (3/40) (1 + η²/3) Cq² [J(ω) + 4 J(2ω)]
print(rq.R2("D"))  # (3/80) (1 + η²/3) Cq² [3 J(0) + 5 J(ω) + 2 J(2ω)]
print(rq.rate(deuteron.T("D", 2, 0)))  # quadrupolar order
print(rq.rate(deuteron.T("D", 2, 2)))  # double-quantum coherence
```

A spin 3/2 does not relax with one rate: `Iz` is coupled to the octupolar order `T(3, 0)`, and the block of
the two has the rates proportional to `J(ω)` and `J(2ω)`. Read the block and diagonalise it:

```python
sodium = SpinSystem({"Na": sp.Rational(3, 2)})
rn = Relaxation(sodium).add(sd.quadrupolar("Na", Cq))
block = rn.matrix([sodium.T("Na", 1, 0), sodium.T("Na", 3, 0)])
print([sp.factor(-value) for value in block.eigenvals()])
```

In a system of several spins the quadrupolar coupling is cross-correlated with the dipolar couplings and the
shielding of the same spin, like any other interaction of rank 2 on the same motion. `zfs(spin, D, E)` is the
zero-field splitting `D (Sz² − S(S + 1)/3) + E (Sx² − Sy²)` of an electron spin `S ≥ 1`, the same operator:

```python
D, E = sp.symbols("D E", real=True)
quartet = SpinSystem({"S": sp.Rational(3, 2)})
rz = Relaxation(quartet).add(sd.zfs("S", D, E))
print(rz.R1("S"))  # (8/25) (D² + 3E²) [J(ω) + 4 J(2ω)]
print(rz.R2("S"))  # (4/25) (D² + 3E²) [3 J(0) + 5 J(ω) + 2 J(2ω)]
```

## Spin rotation, random fields and scalar relaxation

Interactions of rank 1 and rank 0 are not modulated by the rotation of rank 2, so each has a motion of its
own with its own spectral density. `spin_rotation(spin, C)` is a random field `ω(t)·I` with `<ω²> = C²`
(`C² = C_eff² <J²>` of the coupling `I·C·J` to the angular momentum of the molecule), on the motion `"sr"`
whose correlation function is that of the angular momentum:

```python
C = sp.Symbol("C", real=True)
rs = Relaxation(one).add(sd.spin_rotation("C", C))
print(rs.R1("C"), "|", rs.R2("C"))  # equal in extreme narrowing
```

`random_field(spin, strength, motion=...)` is the same with a motion you name. Fields on the same motion are
fully correlated and fields on different motions are not correlated at all, which decides whether the
singlet order of a pair survives them:

```python
fields = Relaxation(pair, zeeman={1: w, 2: w}, extreme_narrowing=True)
fields.add(sd.random_field(1, C, motion="common"), sd.random_field(2, C, motion="common"))
print(fields.rate(pair.dot(1, 2)), "|", fields.cross(False).rate(pair.dot(1, 2)))
```

`scalar(first, second, a)` is scalar relaxation of the first kind, a coupling `a(t) I·S` whose constant
fluctuates (by chemical exchange, the motion `"exchange"`):

```python
a = sp.Symbol("a", real=True)
print(Relaxation(s).add(sd.scalar("H", "C", a)).R1("C"))
```

For scalar relaxation of the second kind (a partner that relaxes fast) use a `random_field` at the observed
spin with `strength² = a² S(S + 1)` and the spectral densities built from the relaxation times of the
partner, given through `J=` (see [Spectral densities](#spectral-densities-motions-and-numbers)).

## Electrons and paramagnetic relaxation

An electron is a spin like any other: give it its Larmor frequency and its interactions. `dipolar` between an
electron and a nucleus gives the Solomon-Bloembergen dipolar rates; `hyperfine(electron, nucleus, tensor)`
takes a full hyperfine tensor, whose anisotropic parts relax (the isotropic part belongs to the static
Hamiltonian, see below); `g_anisotropy(spin, ...)` has the arguments of `csa` with `field = μ_B B0/ħ`; and
`curie(spin, strength, axis=...)` is the dipolar field of the thermal mean moment of a fast-relaxing electron,
a shielding tensor `strength (3 e eᵀ − 1)` that is cross-correlated with the dipolar couplings of the nucleus.

```python
radical = SpinSystem({"e": 1 / 2, "n": 1 / 2})
re = Relaxation(radical).add(sd.dipolar("e", "n", b))
print(re.R1("n"))  # the nucleus: the terms at ω_e ± ω_n dominate
dg, beta = sp.symbols("Delta_g beta", real=True)
re.add(sd.g_anisotropy("e", delta=dg, field=beta))
print(re.only("G(e)").R1("e"))
A = sp.diag(-1, -1, 2) * sp.Symbol("A", real=True)
print(Relaxation(radical).add(sd.hyperfine("e", "n", A)).R2("e"))

c = sp.Symbol("c", real=True)
amide = SpinSystem({"H": 1 / 2, "N": 1 / 2})
paramagnetic = Relaxation(amide).add(sd.dipolar("H", "N", b), sd.curie("H", c, axis=(theta, 0)))
print(paramagnetic.rate(amide.I("H", "+"), 2 * amide.I("H", "+") @ amide.I("N", "z")))
```

The last rate is the Curie-dipolar cross-correlation that makes the two lines of the proton doublet relax
differently. Two electrons that tumble independently are put on two motions (`motion="a"`, `motion="b"`):
their interactions then have no cross-correlation.

## Spectral densities, motions and numbers

The spectral densities stay symbolic unless `J` gives them: `J` and `J_1` for rank 2 and rank 1 of the
rotation, `J_<motion>` for a named motion. `J` is a function of the rank and the frequency, or a mapping from
motions to such functions; `rotational_diffusion(tau_c)` is `τ_l/(1 + ω² τ_l²)` with
`τ_l = 6 τ_c/(l(l + 1))`, and `rotational_diffusion(tau_c, slow_motion=True)` its limit `1/(ω² τ_l)` for slow
tumbling (`extreme_narrowing=True` is the other limit). It can be set for the object or for one call, like
`extreme_narrowing`:

```python
tau_c = sp.Symbol("tau_c", positive=True)
print(rx.only("DD(H,C)").R1("C", J=sd.rotational_diffusion(tau_c)))
rx.on()

r = 1.09e-10
values = {
    b: sd.dipolar_coupling("1H", "13C", r),
    sp.Symbol("omega_H", real=True): sd.larmor_frequency("1H", 14.1),
    sp.Symbol("omega_C", real=True): sd.larmor_frequency("13C", 14.1),
    d: 100e-6,
    w0: sd.larmor_frequency("13C", 14.1),
    theta: 0,
}
print(rx.R1("C", J=sd.rotational_diffusion(1e-9)).subs(values))
both = {"rotation": sd.rotational_diffusion(1e-9), "local": lambda rank, omega: 5e-12}
local = Relaxation(s).add(sd.dipolar("H", "C", b), sd.csa("C", delta=d, field=w0, motion="local"))
print(local.R1("C", J=both).subs(values))
```

An interaction with `motion="local"` has its own spectral density and no cross-correlation with the
interactions on other motions. For a model-free or an anisotropic-diffusion spectral density pass your own
function.

## Couplings in the static Hamiltonian and frequency shifts

`zeeman` sets the Larmor frequencies and `couplings` adds weak couplings `a Iz Sz` to the static Hamiltonian;
the spectral densities are then sampled at the frequencies of the multiplet components:

```python
coupled = Relaxation(s, couplings={("H", "C"): a}).add(sd.dipolar("H", "C", b))
print(coupled.static_hamiltonian())
print(sorted(coupled.frequency_components(s.I("C", "+")), key=str))
print(coupled.R1("C"))
```

`frequency_components` shows how an operator splits (`sd.frequency_components(operator, zeeman, couplings)`
is the same without a `Relaxation` object). `secular=True` keeps only the elements between parts of the same
frequency, which is what survives when the frequency difference is large against the rates:

```python
Cp, Hp = s.I("C", "+"), s.I("H", "+")
plain = Relaxation(s).add(sd.dipolar("H", "C", b))
print(plain.rate(Cp, Hp), "|", plain.rate(Cp, Hp, secular=True))
```

`dfs=True` keeps `J(ω)` and `J(−ω)` apart, for complex spectral densities
`J(ω) = ∫ g(τ) exp(−iωτ) dτ` (from 0 to ∞) whose imaginary parts are the dynamic frequency shifts:

```python
print(Relaxation(s, dfs=True).add(sd.dipolar("H", "C", b)).R2("C"))
```

## Equations of motion and thermal equilibrium

`equations` writes the rates as differential equations for the expectation values of a list of operators, or
of named operators. The coefficient of `⟨B⟩` in `d⟨A⟩/dt` is `(A|R|B)/(B|B)`, so the operators may have
different norms but have to be orthogonal, and the equations are complete when relaxation does not lead out
of the list. For the two longitudinal magnetisations of a dipolar pair they are the Solomon equations
(`sp.latex` turns them into LaTeX):

```python
solomon = Relaxation(s).add(sd.dipolar("H", "C", b))
for equation in solomon.equations({"Hz": s.I("H", "z"), "Cz": s.I("C", "z")}):
    print(equation)
```

These equations relax every expectation value to zero: the double commutators describe a lattice at infinite
temperature, and the expectation values are to be read as deviations from equilibrium. `thermal=True` gives
the relaxation superoperator of a lattice at a finite temperature instead (C. Bengs, M. H. Levitt, J. Magn.
Reson. 310 (2020) 106645): every double commutator becomes a Lindblad dissipator, and a transition that gives
the energy `ω` to the lattice is weighted by `exp(β ω/2)`, with `β = ħ/(k_B T)` as the symbol `beta` (or the
value given as `thermal`). The unit operator then feeds the magnetisation, and the state `exp(−β H0)` is
stationary, exactly and not only to first order in `β`:

```python
inverse_temperature = sp.Symbol("beta", positive=True)
bath = Relaxation(one, zeeman={"C": w0}, thermal=True).add(sd.random_field("C", C))
Cz, unit = one.I("C", "z"), one.unity()
for equation in bath.equations({"unit": unit, "Cz": Cz}):
    print(equation)
gibbs = sp.cosh(inverse_temperature * w0 / 2) * unit - 2 * sp.sinh(inverse_temperature * w0 / 2) * Cz
print(sp.simplify(bath.element(Cz, gibbs, normalize=False).rewrite(sp.exp)))
```

The frequencies of `zeeman` are then those of the Hamiltonian `Σ ω_i I_iz` with their sign (`ω = −γ B0`):
for a positive `ω` the state `m = −1/2` is the lower one and the equilibrium `⟨Iz⟩` is negative. `thermal` is
an option of every read-out and of `superoperator`, and it is not combined with `dfs`.

## Your own interaction

All builders return an `Interaction`. `interaction(name, spin, spatial, motion=...)` makes one from its parts:
`spin(system)` returns `{rank: {m: T(rank, m)}}` in the laboratory frame and `spatial` is
`{rank: {k: A(rank, k)}}` in the molecular frame. `hamiltonian(system)` shows the interaction when the two
frames coincide, a check on the conventions:

```python
field = sd.interaction("B(C)", lambda system: {1: {m: system.T("C", 1, m) for m in (1, 0, -1)}}, {1: {0: C}})
print(field.hamiltonian(one), "|", Relaxation(one).add(field).R1("C"))
print(sd.dipolar("H", "C", b, axis=(sp.pi / 2, 0)).hamiltonian(s))
```

## A form in the browser

The page [relax.html](https://ajerschow.github.io/spynach/relax.html) of the site sets up the same calculation
in a form: the spins with their quantum numbers and Larmor frequencies, the interactions that fluctuate (dipolar
coupling, shielding anisotropy, quadrupolar coupling, random field, scalar coupling, spin rotation; each can be
unticked), and one or two operators, or a list of them (a product of spin operators, a total spin operator, the
scalar product of two spins, or an expression that is typed in). The form writes a script, which is the interface; the form is
only a way to write it. For a proton-carbon pair with the dipolar coupling and the shielding anisotropy of the
carbon, the operator `Cz` and no target chosen, it is

```python
# %% The spin system
import sympy as sp
from spyndynamica import Relaxation, SpinSystem, cartesian_product_basis, csa, dipolar

b, delta = sp.symbols("b delta", real=True)
s = SpinSystem({"H": sp.Rational(1, 2), "C": sp.Rational(1, 2)})
s

# %% The interactions that fluctuate; a Larmor frequency that is not given is the symbol omega_<label>
rx = Relaxation(s)
rx.add(dipolar("H", "C", b), csa("C", delta=delta))
rx.interactions

# %% The operator
A = s.I("C", "z")
A

# %% What relaxation makes of A: the operators of the basis it leads to, with the rates; J is the spectral density
rx.transfers(A, cartesian_product_basis(s))
```

**Run** executes the script in the browser, cell by cell, and shows the value of each cell with the rate last.
The script can be edited before it is run; the form then stops writing it until it is asked to write it again.
A strength left empty is a symbol, and a field takes a number or an expression of numbers and names, each name
a real symbol. The address of the page holds the setup, so it can be bookmarked and passed on.

Three buttons take the script elsewhere. **Open in playground** opens it in the [playground](https://ajerschow.github.io/spynach/try.html),
where the cells run one by one and more can be added. **Download notebook** saves a Jupyter notebook with one
cell per cell of the script, for a calculation that is long (many spins, tensors with general orientations):
it runs in a local Jupyter, or in Colab through File > Upload notebook. **Open in Colab** copies the script and
opens the notebook `docs/colab/redfield-form.ipynb` in Colab, with a cell to paste it into; Colab does not take
a notebook from another page directly. The first cell of both notebooks uses SpynDynamica as installed when it
has the relaxation module, and takes the source from the repository otherwise.

A is the operator relaxation starts from. Without a target the script ends in `rx.transfers(A, basis)` and
lists every operator of the basis that A relaxes into, with the rates; the basis is the Cartesian product
operators (spins 1/2) or the spherical tensor operators. The target can also be A itself, for its relaxation
rate alone (`rx.rate(A)`), or a chosen operator B: the script then ends in `rx.rate(B, A)`, the target first
as in a matrix element. A second kind of result is the closed set of operators around A. The search runs in
the same basis: it starts from the operators of the basis that A is
made of and follows every rate that does not vanish until no new operator turns up. The script then shows the
operators found, the rates between them as a table, and the same rates as a matrix; the set is closed under
relaxation, so its equations of motion are complete. For three or more spins the search takes long in the
browser, and the notebook is the better place for it.

Instead of one rate the form can also take a list of operators, each with a name (made up from the operator when
the field is left empty). It then writes the rates between them, as the table of `rx.table(operators)` and as
its matrix, or their equations of motion with `rx.equations(operators)`:

```python
operators = {
    "Hz": s.I("H", "z"),
    "Cz": s.I("C", "z"),
}
rx.off("CSA(C)")
rx.equations(operators)
```

(the form leaves an unticked interaction out of the script; `rx.off` does the same here). For equations of
motion the operators have to be orthogonal, and their factors matter: a product operator with its usual factor
is typed in, `2 * s.I("H", "z") @ s.I("C", "z")`.

The thermal option, the secular approximation, numbers and the other interactions of this guide are written
into the script by hand.

## Checks and limits

The module is tested (`tests/spyndynamica/test_relaxation.py`) against the closed forms of the paper and of
the textbooks; against the four numerical 16 × 16 relaxation matrices stored with the worked examples of the
paper's engine (dipolar 13C-1H, two rhombic shielding tensors, dipolar with shielding, electron-1H), all
elements including the non-secular ones; against the singlet-order rates in terms of tensor norms, verified
in SpinDynamica by M. H. Levitt; and against Spynach's numerical Redfield superoperator for three protons
with cross-correlation. The full 16 × 16 matrix of a pair of spins takes about a second, a single rate a few
hundredths.

A second, independent program serves as a reference (`tests/spyndynamica/test_relaxation_rela2x.py`):
[Rela2x](https://github.com/hillaper/Rela2x) by P. Hilla and J. Vaara (J. Magn. Reson. 372 (2025) 107828,
MIT licence), which derives the relaxation superoperator from matrices in Liouville space. Its matrices for
two like protons, for 1H-14N with dipolar coupling, a general shielding tensor and quadrupolar coupling
(36 × 36, secular and non-secular, tensors given directly and by Euler angles, semiclassical and thermal) and
for 1H-13C-14N with six interactions agree with the ones of this module to 12 digits. Its thermal theory
agrees for the opposite sign of `β`: it relaxes a spin with a positive frequency symbol towards positive
`⟨Sz⟩`, which is the Hamiltonian `−ω Sz`, while this module takes `Σ ω_i I_iz` throughout. Rela2x also offers
a Liouvillian with coherent interactions, pictures of the relaxation matrix and filters of its basis; here
those are the general tools of SpynDynamica (`liouvillian`, the operator bases).

Limits: the motion is isotropic rotational diffusion unless you supply the spectral densities; the static
Hamiltonian is diagonal in the Zeeman basis (Zeeman terms and `Iz Sz` couplings, no strong coupling); the
validity of Redfield theory (interaction strength times correlation time well below one; zero-field splitting
small against the electron Zeeman frequency for the frame used) is yours to check; and `R` relaxes towards
zero unless `thermal` is set. The electron is not in the isotope table,
which is SpinDynamica's: its Larmor frequency and coupling constants are given as symbols or numbers.
