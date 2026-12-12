# RASER: continuous pumping with radiation damping (beta)

Radiation damping returns a magnetisation to `+z`. If the magnetisation is
inverted, the same feedback amplifies any transverse component: the sample
emits a burst and ends up along `+z`, once (the
[Bloembergen-Pound solution](radiation-damping.md#the-bloembergen-pound-solution)).
A RASER (radio-frequency amplification by stimulated emission of
radiation) keeps going, because the inversion is supplied continuously, by
optical pumping, dynamic nuclear polarisation, parahydrogen or a flow of
polarised sample. This guide adds that supply, `spynach.pumping`, to the
Liouvillian that `radiation_damping` takes, and shows what follows: a
train of bursts that settles into a steady oscillation, the threshold
below which nothing happens, two lines that share the coil, a pumped
singlet, and the distant dipolar field on top. The pump has no Spinach
counterpart; `unit_state` is a port. The companion notebook is
[`notebooks/raser.ipynb`](notebooks/raser.ipynb)
([interactive figures on nbviewer](https://nbviewer.org/github/ajerschow/spynach/blob/main/docs/notebooks/raser.ipynb)).

`pumping` and the examples of this guide are new and in beta: the
interface may still change. The RASER implementation was done in
coordination with [Thomas Theis](https://chemistry.ucdavis.edu/people/thomas-theis) and his
[research group](https://ttheis.faculty.ucdavis.edu/) at UC Davis.

## Contents

1. [The pumped Bloch-Maxwell model](#the-pumped-bloch-maxwell-model)
2. [A pump in Liouville space: `pumping` and `unit_state`](#a-pump-in-liouville-space-pumping-and-unit_state)
3. [One line: a train of bursts](#one-line-a-train-of-bursts)
4. [Threshold](#threshold)
5. [Two forms of the pump, and where a run starts](#two-forms-of-the-pump-and-where-a-run-starts)
6. [Two lines sharing the coil](#two-lines-sharing-the-coil)
7. [A pumped singlet](#a-pumped-singlet)
8. [With the distant dipolar field](#with-the-distant-dipolar-field)
9. [Limits](#limits)
10. [In the browser](#in-the-browser)

## The pumped Bloch-Maxwell model

For one line on resonance, with the magnetisation `m` in units of the
reference magnetisation of `radiation_damping` (its `Lz` state by
default), a damping rate `rate` at that magnetisation,
relaxation rates R1 and R2 (towards zero: the thermal polarisation is
negligible next to a hyperpolarised one) and a pump that drives `m_z`
towards `m_p` at the rate `k`:

    d m_perp / dt = -(rate * m_z + R2) m_perp
    d m_z / dt    = rate * m_perp**2 - R1 * m_z + k (m_p - m_z)

The transverse magnetisation grows when `rate * m_z < -R2`. Three things
follow.

- **Threshold.** Without emission the pump holds `m_z` at
  `k m_p / (k + R1)`. The RASER starts only if
  `rate * k |m_p| / (k + R1) > R2`: R2 sets the threshold, and R1 decides
  how much of the pump's target is reached.
- **Clamping.** Above threshold the steady state has
  `m_z = -R2 / rate`, whatever the pump: the emission removes every bit
  of inversion beyond the threshold value.
- **Steady emission.** What the pump supplies beyond that leaves through
  the coil: `m_perp**2 = (k (m_z - m_p) + R1 m_z) / rate` at
  `m_z = -R2 / rate`.

On the way to the steady state the two equations exchange inversion and
transverse magnetisation like a predator and its prey: the inversion
builds up, a burst uses it up, the burst dies, the inversion builds up
again. The bursts are well separated when the pump is slow compared with
the burst (`k` much smaller than `rate`).

## A pump in Liouville space: `pumping` and `unit_state`

A supply that does not depend on the state is a constant in the equation
of motion, `d rho / dt = ... + r sigma`. In Liouville space a constant is
a linear term that acts on the unit state: with the unit state at
coefficient 1 in the state vector, `r |sigma><unit|` adds `r sigma` per
second. This is the device of the inhomogeneous master equation
(`thermalize(..., "IME")`, see the
[relaxation guide](relaxation.md)). Nothing in the integrator changes.

`spynach.pumping(spin_system, targets, rates, mode="state")` returns such
a term as a matrix `P` to add to the relaxation superoperator,
`L0 = H + 1j * (R + P)`. `targets` is a state or a list of states, `rates`
one rate in s⁻¹ per target (one number serves all). Three forms:

| `mode` | equation | use |
|---|---|---|
| `"state"` (default) | the component of `rho` along the target approaches the target at `k`; nothing else is touched | a pump that saturates: the target is the largest order the source can deliver |
| `"turnover"` | `d rho / dt = -k (rho - rho_target)`, with `rho_target` the unit state plus the targets | replacement of the sample at `k`: flow, exchange with a polarised pool. Every other state decays at `k` |
| `"source"` | `d rho / dt = r * target` | a supply known as a rate. The level is set by relaxation alone, `r / R`, and is not bounded |

Two rules:

- **The starting state must carry the unit state.**
  `spynach.unit_state(spin_system)` returns it; add the rest of the
  starting state to it. Without it the pump multiplies zero and nothing
  happens, without an error. The unit state keeps its coefficient during
  the propagation, and no detection state sees it.
- **Thermalise first.** `thermalize` refuses a relaxation superoperator
  that already acts on the unit state, so apply it to `R` before adding
  `P`.

**Scale.** With the unit state at coefficient 1, a spin ½ of polarisation
`p` is `2 p * Lz`, with `Lz = spynach.state(spin_system, "Lz", ...)`. The
`Lz` state itself, the reference of `radiation_damping` and the starting
point of most Spynach scripts, is therefore a polarisation of one half,
and a state beyond `2 * Lz` is not a density matrix. For a pair, a pure
singlet is four times the singlet order state built below. `"turnover"`
keeps a physical state physical whatever the Hamiltonian does, because
it mixes the state with the target. `"state"` and `"source"` do not
guarantee that: `"source"` is unbounded, and `"state"` keeps pushing
when the Hamiltonian carries the pumped order away into other states.

The pump needs the `sphten-liouv` formalism. One proton with R1 = 0.5 s⁻¹,
pumped towards the inverted reference state `-Lz` at 1.5 s⁻¹, in the
three forms:

```python
import numpy as np

import spynach
from spynach.propagation import iserstep

LIOUV = {"formalism": "sphten-liouv", "approximation": "none"}


def proton(r1, r2):
    """One proton with T1/T2 relaxation towards zero."""
    inter = {"relaxation": ["t1_t2"], "r1_rates": [r1], "r2_rates": [r2], "rlx_keep": "diagonal", "equilibrium": "zero"}
    return spynach.basis(spynach.create({"isotopes": ["1H"], "magnet": 14.1}, inter), LIOUV)


def along(target, rho):
    """The coefficient of rho along a target state."""
    return (np.vdot(target, rho) / np.vdot(target, target)).real


spin_system = proton(r1=0.5, r2=2.0)
Lz, Lx = spynach.state(spin_system, "Lz", "1H"), spynach.state(spin_system, "Lx", "1H")
R = spynach.relaxation(spin_system)
start = spynach.unit_state(spin_system)
for mode in ("state", "turnover", "source"):
    P = spynach.pumping(spin_system, -Lz, 1.5, mode=mode)
    levels = [along(-Lz, spynach.step(spin_system, 1j * (R + P), start, t)) for t in (0.5, 2.0, 20.0)]
    print(f"{mode:9s}: inversion after 0.5, 2 and 20 s = " + ", ".join(f"{x:.3f}" for x in levels))
print(f"expected levels: k/(k+R1) = {1.5 / 2.0:.3f} for 'state' and 'turnover', r/R1 = {1.5 / 0.5:.3f} for 'source'")
```

The first two saturate at `k / (k + R1)` of the target. The bare source
reaches `3 * Lz`, a polarisation of 150 %, which no spin can have: it is
the right form only when the rate is small enough to stay in range.
`"state"` and `"turnover"` differ in what happens to everything else:
`"turnover"` also removes transverse magnetisation at `k`, as a flow
would.

## One line: a train of bursts

A proton line on resonance, R2 = 2 s⁻¹, R1 = 0.05 s⁻¹, a damping rate of
60 s⁻¹ at the reference magnetisation, and a pump of 0.4 s⁻¹ towards the
inverted reference state. The sample starts unpolarised with a small transverse seed;
the seed stands for the noise that starts a real RASER (see
[Limits](#limits)).

```python
def transverse(rd, rho):
    """m_x + i m_y of the tuned isotope, in units of the reference magnetisation."""
    mx, my, _ = rd.magnetisation(rho)
    return mx + 1j * my


def evolve(spin_system, L, rho, dt, nsteps, method="RKMK4"):
    """The states after every step."""
    out = []
    for n in range(nsteps):
        rho = iserstep(spin_system, L, n * dt, method, rho, dt)
        out.append(rho)
    return np.array(out)


r1, r2, k, rate = 0.05, 2.0, 0.4, 60.0
spin_system = proton(r1, r2)
Lz, Lx = spynach.state(spin_system, "Lz", "1H"), spynach.state(spin_system, "Lx", "1H")
L0 = 1j * (spynach.relaxation(spin_system) + spynach.pumping(spin_system, -Lz, k))
rd = spynach.radiation_damping(spin_system, L0, "1H", rate)
seed = 1e-4 * Lx
dt, nsteps = 2e-3, 10000
m = np.array(
    [rd.magnetisation(rho) for rho in evolve(spin_system, rd, spynach.unit_state(spin_system) + seed, dt, nsteps)]
)
t = np.arange(1, nsteps + 1) * dt
m_perp = np.hypot(m[:, 0], m[:, 1])
peaks = np.flatnonzero((m_perp[1:-1] > m_perp[:-2]) & (m_perp[1:-1] > m_perp[2:]) & (m_perp[1:-1] > 1e-3)) + 1
print(
    f"{len(peaks)} bursts in {t[-1]:.0f} s; the first five at",
    np.round(t[peaks[:5]], 2),
    "s with heights",
    np.round(m_perp[peaks[:5]], 3),
)
mz_steady = -r2 / rate
perp_steady = np.sqrt((k * (mz_steady + 1) + r1 * mz_steady) / rate)
print(
    f"after {t[-1]:.0f} s: m_z = {m[-1, 2]:+.4f} (steady state {mz_steady:+.4f}), m_perp = {m_perp[-1]:.4f} (steady state {perp_steady:.4f})"
)
```

```python
from spynach.plotting import plot_time_series

plot_time_series(
    t[::10],  # every tenth point keeps the notebook small
    [m[::10, 2], m_perp[::10]],
    names=["m_z", "m_perp"],
    xlabel="time, seconds",
    ylabel="magnetisation / reference",
    title="A pumped line under radiation damping: bursts that settle into a steady oscillation",
)
```

![Burst train of a pumped line](figures/raser-burst-train.png)

The inversion builds up for a second, the first burst takes it back
above the threshold value `-R2 / rate`, and the cycle repeats with
smaller and smaller swings until pump and emission balance, at the
steady state of the model above (after 20 s the swings have not quite
died out). `tests/unit/test_pumping.py` checks
the whole trajectory against the pumped Bloch-Maxwell equations
integrated by `scipy.integrate.solve_ivp`, with the parameters of the
single-maser example of the PyOR package (V. Thalakottoor,
github.com/VThalakottoor/PyOR).

The step is set by the fastest rate in the problem. `RKMK4` at 2 ms is
enough here; a long quiet phase before the first burst amplifies
integration errors exponentially, and `RKMK-DP8` is the safe choice for
quantitative work.

## Threshold

The same line with R2 = 30 s⁻¹: the pump holds `m_z` at
`-k / (k + R1) = -0.89`, and `rate * 0.89 = 53 s⁻¹` still exceeds R2. At
R2 = 60 s⁻¹ it does not.

```python
for r2_trial in (30.0, 60.0):
    trial = proton(r1, r2_trial)
    L0_trial = 1j * (spynach.relaxation(trial) + spynach.pumping(trial, -spynach.state(trial, "Lz", "1H"), k))
    rd_trial = spynach.radiation_damping(trial, L0_trial, "1H", rate)
    rho = evolve(trial, rd_trial, spynach.unit_state(trial) + 1e-4 * spynach.state(trial, "Lx", "1H"), 2e-3, 10000)[-1]
    mx, my, mz = rd_trial.magnetisation(rho)
    print(
        f"R2 = {r2_trial:g} s^-1: gain at the pumped level {rate * k / (k + r1):.1f} s^-1; after 20 s m_z = {mz:+.3f} "
        f"(-R2/rate = {-r2_trial / rate:+.3f}, pumped level {-k / (k + r1):+.3f}), m_perp = {np.hypot(mx, my):.1e}"
    )
```

Above threshold `m_z` sits at `-R2 / rate`; below it the seed decays and
`m_z` stays at the pumped level.

## Two forms of the pump, and where a run starts

The pump of the model, `k (m_p - m_z)`, is a relaxation towards the level
`m_p`. It is two things at once: a supply `k m_p`, and a loss `k m_z` that
adds to R1. A pump is also often written as a supply alone, a constant
number of polarised spins per second; that is `mode="source"`. The two
agree while `m_z` is far below `m_p`, and differ in what more pumping
does:

| | `"state"`: `k (m_p - m_z)` | `"source"`: a supply `s` |
|---|---|---|
| `m_z` without the coil | `k m_p / (k + R1)`: saturates at `m_p` | `s / R1`: grows with `s` without limit |
| `m_z` above threshold | `-R2 / rate` | `-R2 / rate` |
| `m_perp**2` above threshold | `(k (m_z - m_p) + R1 m_z) / rate` | `(s + R1 m_z) / rate` (inverted supply) |
| the ringing dies out at | `(k + R1) / 2` | `R1 / 2` |

The level `m_p` is the polarisation of the source, what the pump can
deliver: that of the spins a SABRE catalyst releases (a few percent),
of the alkali vapour in optical pumping, of a fully polarised supply.
It is not the start of a run. Without a thermal level the model has no
absolute scale: only `rate * m_p` enters, and all magnetisations scale
with `m_p`. The level is a quantity of its own only when magnetisations
are absolute polarisations, as they are next to the thermal one.

So with a pump of the first form a larger `k` makes the burst train
settle sooner, and `m_z` cannot pass `m_p`; with a supply the settling
is set by R1 alone. Above threshold more pumping never raises the
inversion in either form: it is clamped, and the extra supply leaves as
transverse magnetisation. The line of this guide with both pumps at the
same supply (`s = k |m_p|`), followed for 200 s:

```python
def settling(t, m_perp, steady):
    """The rate at which the swings of m_perp about its steady value die out, from their maxima."""
    swing = np.abs(m_perp - steady)
    tops = np.flatnonzero((swing[1:-1] > swing[:-2]) & (swing[1:-1] > swing[2:])) + 1
    tops = tops[(swing[tops] < 0.1 * steady) & (swing[tops] > 1e-3 * steady)]
    return -np.polyfit(t[tops], np.log(swing[tops]), 1)[0]


start = spynach.unit_state(spin_system) + 1e-4 * Lx
steps = 50000
t_long = np.arange(1, steps + 1) * 4e-3
for mode, expected in (("state", (k + r1) / 2), ("source", r1 / 2)):
    pump = spynach.pumping(spin_system, -Lz, k, mode=mode)
    rd_mode = spynach.radiation_damping(spin_system, 1j * (spynach.relaxation(spin_system) + pump), "1H", rate)
    m_mode = np.array([rd_mode.magnetisation(rho) for rho in evolve(spin_system, rd_mode, start, 4e-3, steps)])
    perp = np.hypot(m_mode[:, 0], m_mode[:, 1])
    supply = k * (mz_steady + 1) if mode == "state" else k
    steady = np.sqrt((supply + r1 * mz_steady) / rate)
    level = -k / (k + r1) if mode == "state" else -k / r1
    print(
        f"{mode}: m_z without the coil {level:+.2f}; steady m_perp {steady:.4f}, after 200 s {perp[-1]:.4f}; "
        f"the swings die out at {settling(t_long, perp, steady):.3f} s^-1 (expected {expected:.3f})"
    )
```

The supply has no ceiling: its level without the coil, `-8` here, is
beyond what the sample can hold, where `m = 2` is full polarisation (the
reference state, the unit state plus `Lz`, is half polarised). Use it
only far below that.

**Where a run starts.** Above threshold one line has a single steady
state, and every start reaches it; the start changes the way there. An
unpolarised sample (`m_z = 0`, as above) is a pump that is switched on:
the first burst waits for the inversion to be built. A sample at the
pumped level is one polarised beforehand, away from the coil: one large
burst, then the ringing. A start at `m_z = -R2 / rate` with the steady
`m_perp` stays where it is. The transverse part of the start is the
seed, or a small flip angle `θ` away from the inverted direction
(`m_z = -M cos θ`, `m_perp = M sin θ`): it only moves the first burst.
Without a pump the start is all there is, and gives one burst.

**Thermal polarisation.** The examples relax towards zero. A relaxation
superoperator built with `"equilibrium": "IME"` (see
[Relaxation](relaxation.md)) relaxes towards the thermal state instead,
and `equilibrium(spin_system)` is that state; R1 then pulls `m_z` to
the small positive thermal value, against the pump. Next to a
hyperpolarised line this changes nothing visible (the thermal
polarisation of protons at 1 T and room temperature is `3.4e-6`); it
matters when the thermal magnetisation itself is near the threshold, as
for an inverted thermal sample in a high field.

**Rate equations of inversion and amplitude.** RASER models are often
written for the inversion `d` (a number of spins) and the amplitudes
`a` of the modes, with a coupling `beta` per spin (see for instance
the supplementary material of
[doi:10.1126/sciadv.abp8483](https://doi.org/10.1126/sciadv.abp8483)):
`d' = Gamma (d0 - d) - d / T1 - 4 beta a**2`, `a' = -a / T2 + beta d a`.
That is the model of this guide with a pump of the first form. With the
pumped inversion `d0` as the reference magnetisation, `k = Gamma`,
`R1 = 1 / T1`, `R2 = 1 / T2`, `rate = beta d0` and `m_perp = 2 a / d0`;
the threshold inversion is `1 / (beta T2)`, and the initial inversion
is a parameter of its own next to `d0`, as the start is here.

## Two lines sharing the coil

Two lines of the same isotope, 10 and 25 Hz from the carrier, pumped
alike and coupled only through the coil (the two-mode case of the PyOR
examples). Uncoupled lines are isochromats: `offsets` puts them into one
ensemble, with the relative amounts as `weights`. Each line would rase
by itself; together they share one feedback field.

```python
r2, k, rate = 5.0, 1.67, 200.0
spin_system = proton(0.0, r2)
Lz, Lx = spynach.state(spin_system, "Lz", "1H"), spynach.state(spin_system, "Lx", "1H")
L0 = 1j * (spynach.relaxation(spin_system) + spynach.pumping(spin_system, -Lz, k))
lines = np.array([10.0, 25.0])
spectra = {}
dt, nsteps = 2e-3, 5000
for weights in ([0.5, 0.5], [0.6, 0.4]):
    rd = spynach.radiation_damping(spin_system, L0, "1H", rate, offsets=lines, weights=weights)
    states = evolve(spin_system, rd, rd.stack(spynach.unit_state(spin_system) + 1e-4 * Lx), dt, nsteps)
    signal = np.array([transverse(rd, rho) for rho in states[nsteps // 2 :]])
    spectra[tuple(weights)] = np.abs(np.fft.fftshift(np.fft.fft(signal * np.hanning(signal.size))))
    inversion = np.mean([-rd.columns(rho).T @ np.conj(Lz) / np.vdot(Lz, Lz) for rho in states[nsteps // 2 :]], axis=0)
    print(
        f"weights {weights}: mean inversion of the two lines over the second half {np.round(inversion.real, 3)}; "
        f"R2/rate = {r2 / rate:.3f}, R2/(rate*weight) = {np.round(r2 / (rate * np.array(weights)), 3)}"
    )
frequency = np.fft.fftshift(np.fft.fftfreq(nsteps - nsteps // 2, dt))
for weights, spectrum in spectra.items():
    order = np.argsort(spectrum)[::-1]
    found = []
    for n in order:
        if all(abs(frequency[n] - f) > 1.5 for f, _ in found):
            found.append((frequency[n], spectrum[n] / spectrum[order[0]]))
        if len(found) == 4:
            break
    print(f"weights {list(weights)}: strongest lines " + ", ".join(f"{f:+.1f} Hz ({a:.3f})" for f, a in found))
```

```python
from spynach.plotting import plot_time_series

window = (frequency > -20) & (frequency < 55)
plot_time_series(
    frequency[window],
    [
        np.log10(spectra[(0.5, 0.5)][window] / spectra[(0.5, 0.5)].max()),
        np.log10(spectra[(0.6, 0.4)][window] / spectra[(0.6, 0.4)].max()),
    ],
    names=["equal amounts", "60 : 40"],
    xlabel="frequency, Hz",
    ylabel="log10 of the amplitude",
    title="Two pumped lines on one coil: both rase, with intermodulation lines",
)
```

![Spectrum of a two-mode RASER](figures/raser-two-modes.png)

Both lines oscillate, and the spectrum has weak extra lines at
`2 f1 - f2` and `2 f2 - f1` (−5 and 40 Hz): the feedback field of one
line modulates the other. The inversion of each line, averaged over the
beat, stays near `R2 / (rate * weight)`, the threshold value of that line
by itself, and well above `R2 / rate`, the value if the whole sample
acted as one line: 15 Hz apart, the lines hardly help each other. All
spins of the isotope share one gain and one phase; a gain per line is
not available (see [Limits](#limits)). Lines that are pumped to different
levels are lines of different weight, as in the next part.

### Lines with their own inversion: amplitude and phase equations

A two-mode RASER is often written for two lines that each have an
inversion `d_i` of their own (a number of spins), pumped at the rate
`Gamma` towards its own level `d_i0`, and a transverse amplitude
`alpha_i = a_i exp(i phi_i)`. The coil feeds the sum of the two
amplitudes back onto both lines with one coupling `beta`:

```
d alpha_i / dt = (i w_i - 1 / T2) alpha_i + beta d_i (alpha_1 + alpha_2)
d d_i / dt     = Gamma (d_i0 - d_i) - d_i / T1 - 4 beta Re(conj(alpha_i) (alpha_1 + alpha_2))
```

Split into modulus and phase, these are equations for `a_i`, `phi_i` and
`d_i` with terms in `cos(phi_2 - phi_1)` and `sin(phi_2 - phi_1)`; the
group of Thomas Theis integrates them in that form. They are the
ensemble of this section, with nothing left out:

| Amplitude and phase equations | Here |
| --- | --- |
| pumped levels `d_10`, `d_20` | `weights` in the proportion `d_10 : d_20`; every line is pumped towards full inversion |
| coupling `beta` | damping rate `beta (d_10 + d_20)` of the fully polarised sample |
| `T1`, `T2`, `Gamma` | `R1 = 1 / T1`, `R2 = 1 / T2`, pump rate `k = Gamma` (the form `"state"`) |
| inversion `d_i` | `-d_i0 p_z` of line `i`, with its polarisation `p_z` |
| amplitude `alpha_i` | `d_i0 (p_x + i p_y) / 2` of line `i` |
| threshold `1 / (beta T2)` | `R2 / (rate * weight)` of a line |

Unequal pumped levels are unequal weights, and the lines may start
differently: the ensemble state is the states of the lines one after the
other, so it can be put together by hand in place of `stack`. The run
below takes two lines 7.1 Hz apart, pumped to 1e17 and 2e17 spins, with
`T1` = 15 s, `T2` = 0.8 s, `Gamma` = 1 s⁻¹ and `beta` = 6.4e-17 s⁻¹, from
half the pumped inversion and a seed of 1e10 spins, and integrates the
equations above next to it with a Runge-Kutta step of its own.

```python
T1, T2, Gamma, beta = 15.0, 0.8, 1.0, 6.4e-17
pumped, start, seeds, phases = np.array([1e17, 2e17]), np.array([0.5e17, 1e17]), np.array([1e10, 1e10]), [np.pi / 2, np.pi / 3]
omega = 2 * np.pi * np.array([3.55, -3.55])

spin_system = proton(1 / T1, 1 / T2)
unit = spynach.unit_state(spin_system)
full, Lx, Ly = (2 * spynach.state(spin_system, name, "1H") for name in ("Lz", "Lx", "Ly"))  # polarisations
L0 = 1j * (spynach.relaxation(spin_system) + spynach.pumping(spin_system, -full, Gamma))
rd = spynach.radiation_damping(spin_system, L0, "1H", beta * pumped.sum() / 2, offsets=omega / (2 * np.pi), weights=pumped)
rho = np.concatenate(
    [unit - d / top * full + 2 * a / top * (np.cos(phi) * Lx + np.sin(phi) * Ly) for d, a, phi, top in zip(start, seeds, phases, pumped)]
)
dt, nsteps = 4e-3, 5000
columns = [rd.columns(state) for state in evolve(spin_system, rd, rho, dt, nsteps)]
share = lambda state: np.array([np.conj(state) @ c / np.vdot(state, state) for c in columns])  # per line, at every step
alpha = pumped / 2 * (share(Lx) + 1j * share(Ly))
inversion = -pumped * share(full).real


def equations(y):
    a, d = y[:2], y[2:].real
    field = a.sum()
    return np.concatenate([(1j * omega - 1 / T2) * a + beta * d * field, Gamma * (pumped - d) - d / T1 - 4 * beta * (np.conj(a) * field).real])


y = np.concatenate([seeds * np.exp(1j * np.array(phases)), start]).astype(complex)
reference = np.zeros((nsteps, 4), dtype=complex)
h = dt / 4
for n in range(nsteps):
    for _ in range(4):
        k1 = equations(y)
        k2 = equations(y + h / 2 * k1)
        k3 = equations(y + h / 2 * k2)
        k4 = equations(y + h * k3)
        y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    reference[n] = y

threshold = 1 / (beta * T2)
alone = np.sqrt((Gamma * (pumped - threshold) - threshold / T1) / (4 * beta))
print(f"threshold inversion 1/(beta T2) = {threshold:.3g}; pumped levels without the coil {Gamma * pumped[0] / (Gamma + 1 / T1):.3g} and {Gamma * pumped[1] / (Gamma + 1 / T1):.3g}")
print(f"amplitudes of the lines if each were alone: {alone[0]:.3g} and {alone[1]:.3g}")
half = nsteps // 2
print(f"mean over the second half: a = {np.abs(alpha[half:, 0]).mean():.3g} and {np.abs(alpha[half:, 1]).mean():.3g}, d = {inversion[half:, 0].mean():.3g} and {inversion[half:, 1].mean():.3g}")
print(f"largest difference from the amplitude equations: {np.abs(alpha - reference[:, :2]).max() / np.abs(alpha).max():.1e} of the amplitude, {np.abs(inversion - reference[:, 2:].real).max() / pumped.max():.1e} of the inversion")
```

```python
shown = slice(None, None, 5)  # every fifth step is enough for the figure
plot_time_series(
    (np.arange(1, nsteps + 1) * dt)[shown],
    [np.abs(alpha[shown, 0]) / 1e16, np.abs(alpha[shown, 1]) / 1e16, inversion[shown, 0] / 1e16, inversion[shown, 1] / 1e16],
    names=["a1", "a2", "d1", "d2"],
    xlabel="time, s",
    ylabel="1e16 spins",
    title="Two lines with their own inversion: amplitudes and inversions",
)
```

![Amplitudes and inversions of two lines on one coil](figures/raser-two-inversions.png)

Both lines are several times above the threshold and both rase. After
the first bursts each inversion is held at the threshold value, and the
amplitudes settle near those the lines would have alone, with a ripple
at the 7.1 Hz beat: at this separation the cross terms nearly average
out. They stop doing so when `2 pi` times the separation falls below
about `(a_1 / a_2 + a_2 / a_1) / T2`, here near 0.4 Hz: the phases then
lock and the two lines emit as one.

## A pumped singlet

Parahydrogen delivers singlet order, `-I1.I2`, and no magnetisation. Two
things decide what becomes of it.

**Relaxation.** Dipolar relaxation inside the pair does not touch singlet
order. The model has to know that: Redfield theory with the secular
cross terms kept (`rlx_keep="secular"`) gives the singlet a rate of zero
from the intra-pair dipolar coupling. The `"kite"` policy drops those
terms, and the `t1_t2` model sums per-spin rates; both give the singlet
a rate comparable to that of magnetisation, which is wrong.

**The Hamiltonian.** In a pair with a shift difference much larger than
J, singlet order does not survive: its zero-quantum part oscillates at
the shift difference and relaxes, and what remains is two-spin order,
`I1z I2z`. That state has no net magnetisation either, but half of the
transitions of each doublet are inverted, and those can rase.

Two protons 1.8 Å apart at 1 T, 1 ppm (42.6 Hz) apart, J = 7 Hz, a
correlation time of 20 ps. The molecules are replaced at 1 s⁻¹ by fresh
ones in the pure singlet state (`mode="turnover"`, the physical form
for a supply by a chemical reaction or a flow):

```python
def proton_pair(shifts, coupling, tau_c, rlx_keep="secular"):
    spin_system = spynach.create(
        {"isotopes": ["1H", "1H"], "magnet": 1.0},
        {
            "zeeman": {"scalar": list(shifts)},
            "coupling": {"scalar": [[0, coupling], [0, 0]]},
            "coordinates": [[0, 0, 0], [0, 0, 1.8]],
            "relaxation": ["redfield"],
            "equilibrium": "zero",
            "rlx_keep": rlx_keep,
            "tau_c": [[tau_c]],
        },
    )
    return spynach.assume(spynach.basis(spin_system, LIOUV), "nmr")


def singlet_order(spin_system):
    return -sum(spynach.state(spin_system, [a, a], [0, 1]) for a in ("Lx", "Ly", "Lz"))


def rate_of(R, state):
    return -(np.vdot(state, R @ state) / np.vdot(state, state)).real


pair = proton_pair((-0.5, 0.5), 7.0, 20e-12)
R = spynach.relaxation(pair)
singlet, Lz, Lp = singlet_order(pair), spynach.state(pair, "Lz", "1H"), spynach.state(pair, "L+", "1H")
zz = spynach.state(pair, ["Lz", "Lz"], [0, 1])
kite = proton_pair((-0.5, 0.5), 7.0, 20e-12, rlx_keep="kite")
print(
    f"relaxation rates: Zeeman order {rate_of(R, Lz):.3f} s^-1, singlet order {abs(rate_of(R, singlet)):.1e} s^-1 "
    f"(with 'kite': {rate_of(spynach.relaxation(kite), singlet_order(kite)):.3f} s^-1)"
)
L0 = spynach.hamiltonian(pair) + 1j * (R + spynach.pumping(pair, 4 * singlet, 1.0, mode="turnover"))
pumped = spynach.step(pair, L0, spynach.unit_state(pair), 20.0)
print(
    f"after 20 s of pumping, as fractions of the maximum: singlet order {along(singlet, pumped) / 4:.3f}, "
    f"two-spin order {along(-zz, pumped) / 4:.3f}; "
    f"|<L+>| = {abs(np.vdot(Lp, pumped)):.1e}, |<Lz>| = {abs(np.vdot(Lz, pumped)):.1e}"
)
```

The pumped state has spin order and no signal. Now the coil, with a
damping rate of 50 s⁻¹ (defined, as always, for the `Lz` reference state)
and a seed:

```python
dt, nsteps = 1e-3, 8000
emission = {}
for rd_rate in (0.0, 50.0):
    rd = spynach.radiation_damping(pair, L0, "1H", rd_rate)
    states = evolve(pair, rd, pumped + 1e-3 * spynach.state(pair, "Lx", "1H"), dt, nsteps)
    emission[rd_rate] = np.array([transverse(rd, rho) for rho in states])
    print(
        f"damping rate {rd_rate:4.0f} s^-1: m_perp from {abs(emission[rd_rate][0]):.1e} to at most {np.abs(emission[rd_rate]).max():.1e}; "
        f"two-spin order at the end {along(-zz, states[-1]) / 4:.3f} of the maximum"
    )
tail = emission[50.0][nsteps // 2 :]
spectrum = np.abs(np.fft.fftshift(np.fft.fft(tail * np.hanning(tail.size))))
frequency = np.fft.fftshift(np.fft.fftfreq(tail.size, dt))
lines_found = []
for n in np.argsort(spectrum)[::-1]:
    if all(abs(frequency[n] - f) > 2 for f in lines_found):
        lines_found.append(float(frequency[n]))
    if len(lines_found) == 2:
        break
print("the emission is at", np.round(sorted(lines_found), 1), "Hz; the four transitions are near ±18 and ±25 Hz")
```

```python
from spynach.plotting import plot_time_series

t = np.arange(1, nsteps + 1) * dt
plot_time_series(
    t[::4],
    [np.abs(emission[50.0])[::4], np.abs(emission[0.0])[::4]],
    names=["with the coil (50 s⁻¹)", "without"],
    xlabel="time, seconds",
    ylabel="m_perp / reference",
    title="A pumped singlet in a weakly coupled pair: emission from two-spin order",
)
```

![Emission of a pumped singlet pair](figures/raser-singlet.png)

Without the coil the seed decays. With it the seed grows by two orders
of magnitude (the trace is a filled band because the two emission lines
beat at 44 Hz), on the two inverted transitions (one of each doublet), and
the two-spin order is used up to the level at which the gain of those
transitions equals their decay. A pair with
equivalent spins keeps its singlet order and stays silent: the route to
a signal goes through the shift difference.

## With the distant dipolar field

A sample polarised strongly enough to rase also has a sizeable
[distant dipolar field](distant-dipolar-field.md). Both are generators of
the form "`L0` plus mean-field terms" on the same state vector, so they
add: give `L0`, with relaxation and pump, to one of them, build the
other with a zero `L0`, and pass the sum to `iserstep`. For a uniform
sample only the shape matters; a thin disc across the field has the
largest effect (`demagnetising=1.0`), a sphere none.

```python
import scipy.sparse as sps

r2, k, rate, tau_d = 4.0, 2.0, 40.0, 0.05
spin_system = proton(0.0, r2)
Lz, Lx = spynach.state(spin_system, "Lz", "1H"), spynach.state(spin_system, "Lx", "1H")
L0 = 1j * (spynach.relaxation(spin_system) + spynach.pumping(spin_system, -Lz, k))
rd = spynach.radiation_damping(spin_system, L0, "1H", rate)
ddf = spynach.dipolar_field(spin_system, sps.csr_array(L0.shape, dtype=complex), "1H", tau_d, demagnetising=1.0)


def both(t, rho):
    return rd(t, rho) + ddf(t, rho)


start = spynach.unit_state(spin_system) + 1e-2 * Lx
dt, nsteps = 5e-4, 6000
plain = np.array([rd.magnetisation(rho) for rho in evolve(spin_system, rd, start, dt, nsteps)])
chirped = np.array([rd.magnetisation(rho) for rho in evolve(spin_system, both, start, dt, nsteps)])
t = np.arange(1, nsteps + 1) * dt
phase = np.unwrap(np.arctan2(chirped[:, 1], chirped[:, 0]))
shift = np.gradient(phase, dt) / (2 * np.pi)
print(f"largest change of m_z by the dipolar field: {np.abs(chirped[:, 2] - plain[:, 2]).max():.1e}")
print(
    f"frequency of the emission at the end: {shift[-1]:+.3f} Hz; m_z / (2 pi tau_d) = {chirped[-1, 2] / (2 * np.pi * tau_d):+.3f} Hz"
)
```

```python
from spynach.plotting import plot_time_series

plot_time_series(
    t[::10],
    [shift[::10], chirped[::10, 2] / (2 * np.pi * tau_d), np.hypot(chirped[::10, 0], chirped[::10, 1])],
    names=["frequency of the emission, Hz", "m_z / (2π τ_d), Hz (on top of it)", "m_perp"],
    xlabel="time, seconds",
    ylabel="Hz, or magnetisation",
    title="A RASER in a thin disc: the dipolar field shifts the frequency with the inversion",
)
```

![Frequency of a RASER in its own dipolar field](figures/raser-dipolar-field.png)

For one line the bursts are unchanged and the emission frequency follows
the inversion, `m_z / (2π τ_d)`: every burst is chirped, and the steady
oscillation is shifted by `-R2 / (2π rate τ_d)`. With spatial modes
(`nmodes > 0`) `RadiationDamping` does not accept the mode stack; read
the uniform mode from `ddf.magnetisation(rho)`, form the feedback field
with `rd.gain`, and add it to every mode by hand. An isochromat ensemble
and a mode lattice cannot be combined.

## Limits

- **The seed is deterministic.** A real RASER starts from spin noise and
  the thermal noise of the coil; here a small transverse magnetisation
  stands in for it. The time of the first burst depends on the logarithm
  of the seed; the later bursts and the steady state do not depend on it.
- **One gain and one phase per isotope.** All spins of the tuned isotope
  see the same feedback. Different gains per spin, or two tuned isotopes,
  are not available.
- **The probe responds at once**, as in the
  [radiation damping guide](radiation-damping.md#radiation-damping-of-a-spin-system-radiation_damping).
- **Use `iserstep` directly.** `evolution` screens out states that are
  not populated at the start, which a pumped state is, and the pulse
  programs of `spynach.program` have no radiation damping.
- **The pump is a rate.** How the order is produced (the electron spins
  of DNP, the catalyst of a parahydrogen experiment) is not modelled.

## In the browser

The playground runs the pumped line of this guide with the relaxation
rates, the pump rate and the source polarisation it drives towards, the
form of the pump (saturating, `"state"`, or a constant supply, `"source"`:
the two forms of [the section above](#two-forms-of-the-pump-and-where-a-run-starts)), the start
(a polarisation, the thermal one, or the thermal one inverted), a
switch for relaxation towards thermal equilibrium at a field and a
temperature, the damping rate and the seed in its parameter form. Its
levels are polarisations (1 is the fully polarised sample), and its
summary gives the start, the pump level and the threshold as multiples
of the thermal polarisation ([`try.html#ex-raser`](https://ajerschow.github.io/spynach/try.html#ex-raser)),
and shows the burst train next to the threshold and steady-state values.
A second example runs the two lines with their own inversion, with the
names and units of the amplitude and phase equations (`T1`, `T2`, the
pump rate, `beta`, the pumped and initial inversions and the seeds as
numbers of spins, the line separation), and draws the amplitudes, the
inversions or the spectrum
([`try.html#ex-raser-two-mode`](https://ajerschow.github.io/spynach/try.html#ex-raser-two-mode)).
