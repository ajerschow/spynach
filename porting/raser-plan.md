# Plan (implemented 2026-12-06, not committed): a RASER example, continuous pumping plus radiation damping

Written on 2026-12-03 in a planning session. Implemented on 2026-12-06: `src/spynach/pumping.py`,
`tests/unit/test_pumping.py`, `docs/raser.md` with its notebook and figures, the playground example `ex-raser`,
and the documentation rows. Differences from the plan below:

- `pumping` returns a term `P` to add to the relaxation superoperator (`L0 = H + 1j * (R + P)`), not a term of
  `L`; `thermalize` must run on `R` before `P` is added.
- Scale: with the unit state at coefficient 1 the `Lz` state is a polarisation of 1/2 and the pure singlet is
  `4 * singlet_order`. Only `turnover` keeps a state physical; the guide's singlet supply uses it.
- The steady state is `m_perp^2 = (k (m_z - m_p) + R1 m_z) / rate` (the formula in the test list below is the
  `k = R1` case of PyOR's pump).
- Singlet: Redfield needs `rlx_keep="secular"` (`"kite"` gives the singlet a wrong, nonzero rate). An equivalent
  pair keeps its singlet order and is silent; a weakly coupled pair turns it into two-spin order and rases on
  one transition of each doublet.
- Two lines: the mean inversion of each line stays at `R2 / (rate * weight)`; intermodulation lines at
  `2 f1 - f2` and `2 f2 - f1`.
- No spectrogram: the dipolar-field section plots the instantaneous frequency against `m_z / (2 pi tau_d)`.
- Credits: the `unit_state.m` entry of `porting/spinach_authors.json` was added by hand (authors as read from the
  header); a run of `gen_spinach_authors.py --spinach <checkout>` confirms it.

**Context.** `radiation_damping` (`src/spynach/probe.py`, integrated by `iserstep`) has no supply of
polarisation, so an inverted magnetisation gives one burst. A RASER needs a continuous supply of negative
polarisation; the pump is to take a rate per target operator (Zeeman order, singlet order, any state).

**Idea.** A constant source is a linear term on the unit state, as in the inhomogeneous master equation of
`thermalize` (`src/spynach/relaxation.py`): added to `L0` before `radiation_damping`, no integrator change,
isochromat ensembles included. The starting state must carry the unit state with coefficient 1
(`unit_state(spin_system) + seed`); without it the pump multiplies zero, silently.

**Bounded pump.** A bare source `r sigma` has the level `r / R` and can leave the physical range. Default is
first order towards a target, `d<sigma>/dt = k (target - <sigma>)`:
- `mode="state"`: `L_pump = 1j k (|target><unit| - |s><s| / <s|s>)`, only the pumped component is driven;
- `mode="turnover"`: `-k (rho - rho_target)`, sample replacement (flow, exchange);
- `mode="source"`: the bare `r sigma`.

**Roles of relaxation.** R2 sets the threshold (`rate |m_z| > R2`) and clamps the inversion at
`m_z = -R2 / rate` above it. R1 competes with the pump below threshold (`k target / (k + R1)`) and sets the
recovery between bursts and the damping of the burst train. For a pumped singlet the `t1_t2` model is wrong
(it sums per-spin rates and gives singlet order a lifetime of the order of T1): use `redfield` with the pair's
coordinates and a correlation time, plus a shift difference in `H` to turn singlet order into magnetisation.

**Changes.**
1. `src/spynach/pumping.py`: `pumping(spin_system, targets, rates, mode="state") -> csr_array` and
   `unit_state(spin_system)`; `sphten-liouv` only; exported from `spynach`.
2. `tests/unit/test_pumping.py`: the three modes against closed forms; `turnover` equal to `damp` relaxation
   thermalised by `thermalize(..., "IME")`; one-spin RASER against `scipy.integrate.solve_ivp` of the pumped
   Bloch-Maxwell equations; threshold and steady state (`m_z = -R2 / rate`,
   `m_perp^2 = R1 (m_z - m_p) / rate`); Redfield relaxation with radiation damping (linear-regime decay =
   Redfield R2 + damping rate; not tested anywhere yet); isochromat ensemble; singlet source builds singlet
   order and no magnetisation, with T_S > T1 under Redfield; Hilbert space raises.
3. `docs/raser.md` (new guide): the pumped Bloch-Maxwell model; `pumping`; one spin with a Zeeman pump (burst
   train settling to the steady state, and a run below threshold); two lines sharing the coil; singlet pump
   (not yet run: reported as found, a note if nothing rases); limits (deterministic seed, instantaneous probe,
   no spatial modes). At most about 20 000 steps per run.
4. `docs/README.md` row, `scripts/build_site.py` group, `docs/beyond-the-port.md`,
   `docs/coming-from-spinach.md`, `README.md`, `CHANGELOG.md`, generated notebook and figures.
5. Browser example `ex-raser` in `try.html`, group "Nonlinear (spynach)".

**Not included.** A thermal noise field as seed, a coil with its own equation of motion, spatial modes.

## After reading PyOR (2026-12-06)

PyOR (github.com/VThalakottoor/PyOR, MIT, v2.0.1 of 2026-08-21; single author, no tests, dense matrices; not on
PyPI under that name) has two maser implementations, both mean-field feedback integrated with `solve_ivp`:
a density-matrix one (`PyOR_NonlinearNMR.py`, `PyOR_Evolution.py`; gain and phase per spin; pump = relaxation
towards an inverted equilibrium with phenomenological R1/R2) and a classical Bloch-Maxwell one
(`PyOR_MaxwellBlochSimulator.py`; isochromats, one gain, pump `R1 * M0` with `M0 = -1`, optional distant dipolar
field on an FFT lattice). Its source was read online by a reader agent, not by hand; nothing of it is copied.
It has no per-operator pump, no singlet pump, no Redfield relaxation with the feedback and no reference
solution, so the design above stands. Taken from it:

1. **Cross-check test.** PyOR's pump is `mode="state"` with a Zeeman target merged with relaxation. Reproduce
   its single-maser case (M0 = -1, R1 = 1.67 s^-1, R2 = 5 s^-1, gain 17 s^-1, tip 179.999 degrees) against the
   independent `solve_ivp` Bloch-Maxwell reference of the test list; the parameters are quoted with attribution.
2. **Two-mode RASER.** Use PyOR's case for "two lines sharing the coil": two lines 10 and 25 Hz from the
   carrier, common gain; show the spectrum of the steady oscillation (`spynach.processing`).
3. **RASER with the distant dipolar field.** One run combining `pumping`, `radiation_damping` and
   `dipolar_field` (`src/spynach/ddf.py`), reported as found. Checked on 2026-12-06 with one proton (trial
   script, not kept): no kernel change is needed.
   - Uniform mode (`nmodes=0`): both generators are `L0` plus mean-field terms on the same state vector. Put
     `L0` (with the pump) into one of them, build the other with a zero `L0`, and pass
     `lambda t, rho: rd(t, rho) + ddf(t, rho)` to `iserstep`. For a thin disc the burst (`m_z`, `|m_perp|`) is
     unchanged to 1e-9 and the phase of the transverse magnetisation follows `+ integral of m_z dt / tau_d` to
     2e-6 rad: a frequency chirp during the burst.
   - Mode lattice (`nmodes > 0`): `RadiationDamping` does not accept a mode stack (it raises). A short wrapper
     does it: read the uniform mode from `ddf.magnetisation(rho)` (index `ddf.half`), form
     `w = -1j * rd.gain * (m_x + 1j * m_y)` and add `kron(eye(ddf.size), w.real * ddf.Cx + w.imag * ddf.Cy)` to
     `ddf(t, rho)`: the coil sees the uniform mode and its field acts on every mode. With the modulated modes
     empty and a sphere this reproduces radiation damping alone exactly.
   - Not possible without kernel work: an isochromat ensemble together with a mode lattice (two different
     stackings), and radiation damping inside `Program(field=...)`.
4. **Per-spin gain and phase: not available, stated as a limit.** `radiation_damping(spin_system, L0, isotope,
   rate, phase=...)` takes one isotope, one rate and one phase; all spins of that isotope share the coil with
   the same gain (checked in `src/spynach/probe.py` on 2026-12-06). That covers the two-line case. Different
   gains per spin or two tuned isotopes would be a kernel change.
5. **Seed.** The deterministic small-tip seed stays. PyOR's optional noise is redrawn at every right-hand-side
   call of an adaptive solver, without a seed, and is not followed. A proper noise seed stays in "not included".
6. **Spectrogram.** One time-frequency plot of the burst train in the guide (`scipy.signal`,
   `spynach.plotting`), as PyOR's maser analyser does; no new module.

Outside the RASER topic, PyOR has (and Spinach and Spynach, as far as recalled without checking Spinach's source,
do not): an RF-circuit tool (S-parameters, Smith chart), a Bruker maser data analyser, a general multi-manifold
system with direct sums and collapse operators (NV centres, CIDNP; what `playground/eisc` builds by hand),
per-spin spin temperatures, and Lindblad thermalisation after Bengs and Levitt.

## Kernel impact (assessed 2026-12-06)

No existing kernel function is modified; the plan is additive.

| File | Change | Effect on existing behaviour |
|---|---|---|
| `src/spynach/pumping.py` | new module: `pumping(...)`, `unit_state(...)` | none (new) |
| `src/spynach/__init__.py` | two imports and two names in `__all__` | none; only new public names |
| `src/spynach/probe.py` (`radiation_damping`) | not touched; the pump goes into the `L0` it already takes | none |
| `src/spynach/propagation.py` (`iserstep`, `step`) | not touched | none |
| `src/spynach/relaxation.py` (`thermalize`, `relaxation`) | not touched; `thermalize` is only the model for the unit-state term | none |
| `src/spynach/ddf.py` | not touched; combined with radiation damping by summing the two generators in the example | none |
| `src/spynach/program.py` | not touched; the RASER runs do not use `Program` | none |

Kernel changes that are left out as stated limits (each its own pull request with a regression test, per
`CONTRIBUTING.md`):
- a gain or phase per spin, or two tuned isotopes, in `radiation_damping`;
- `RadiationDamping` accepting a mode stack (isochromats together with a dipolar mode lattice);
- radiation damping or a pump inside `Program(field=...)`.

Not changes, but combinations nothing exercises today; the new tests must cover them:
- Redfield relaxation plus radiation damping plus the pump (a non-Hermitian term on the unit state, as in
  `thermalize(..., "IME")`).
- `step` scales by the 1-norm of the state: a unit-state coefficient of 1 next to a small seed must not cost
  accuracy (the Bloch-Maxwell cross-check covers it).
- `evolution()` screens unpopulated states, so a pumped target that starts at zero could be dropped. The RASER
  runs call `iserstep` directly; the guide says so.
- The magnetisation readout of `radiation_damping` with a unit-state component in the starting state (expected
  unaffected, the coils have no unit component); assert it once.
