# Spynach documentation

| guide | notebook | covers |
|---|---|---|
| [Hilbert space](hilbert-space.md) | [hilbert-space.ipynb](notebooks/hilbert-space.ipynb) · [nbviewer](https://nbviewer.org/github/ajerschow/spynach/blob/main/docs/notebooks/hilbert-space.ipynb) | liquid-state NMR in Hilbert space (`zeeman-hilb`): setup, the simulation pipeline, pulse sequences, tolerances, parity with Spinach |
| [Liouville space](liouville-space.md) | [liouville-space.ipynb](notebooks/liouville-space.ipynb) · [nbviewer](https://nbviewer.org/github/ajerschow/spynach/blob/main/docs/notebooks/liouville-space.ipynb) | the spherical-tensor formalism (`sphten-liouv`): basis descriptor, state-space restriction (`IK-0/1/2`), filters, chemical subsystems |
| [Solid state](solid-state.md) | [solid-state.ipynb](notebooks/solid-state.ipynb) · [nbviewer](https://nbviewer.org/github/ajerschow/spynach/blob/main/docs/notebooks/solid-state.ipynb) | anisotropic interactions: tensors from eigenvalues and Euler angles, dipolar couplings from coordinates, quadrupolar couplings, the `Q` components and `orientation`, `crystal` and `powder` contexts, grids, assumption sets |
| [Relaxation](relaxation.md) | [relaxation.ipynb](notebooks/relaxation.ipynb) · [nbviewer](https://nbviewer.org/github/ajerschow/spynach/blob/main/docs/notebooks/relaxation.ipynb) | Redfield theory for rotational diffusion, T1/T2 and damping models, retention policies, thermal equilibrium and thermalisation, transient NOE |
| [Relaxation pathways](relaxation-pathways.md) | [relaxation-pathways.ipynb](notebooks/relaxation-pathways.ipynb) · [nbviewer](https://nbviewer.org/github/ajerschow/spynach/blob/main/docs/notebooks/relaxation-pathways.ipynb) | cross-relaxation between product operators resolved by mechanism (DD, CSA, quadrupolar, their cross-correlations): exact rate expressions, chord diagrams, secular approximations, symmetry, checked against `relaxation`; 11BF4- as example |
| [Magic angle spinning](magic-angle-spinning.md) | [magic-angle-spinning.ipynb](notebooks/magic-angle-spinning.ipynb) · [nbviewer](https://nbviewer.org/github/ajerschow/spynach/blob/main/docs/notebooks/magic-angle-spinning.ipynb) | the Fokker-Planck treatment of sample rotation: rotor phase grid and spectral derivative, the `singlerot` context, sidebands, rotor echoes |
| [Pulse sequences](pulse-sequences.md) | [pulse-sequences.ipynb](notebooks/pulse-sequences.ipynb) · [nbviewer](https://nbviewer.org/github/ajerschow/spynach/blob/main/docs/notebooks/pulse-sequences.ipynb) | writing sequences, `apodisation` and `plot_2d`, decoupling and homospoil, COSY, NOESY, HSQC with isotopomer dilution |
| [Coherence transfer pathways](ctps.md) | [ctps.ipynb](notebooks/ctps.ipynb) · [nbviewer](https://nbviewer.org/github/ajerschow/spynach/blob/main/docs/notebooks/ctps.ipynb) | the separate `ctps` module: pathway enumeration, phase cycling, gradients, diffusion, non-ideal pulses, cogwheel cycle search, the pathway explorer |
| [Pulse programs, gradients, phase cycling (beta)](pulse-programs.md) | [pulse-programs.ipynb](notebooks/pulse-programs.ipynb) · [nbviewer](https://nbviewer.org/github/ajerschow/spynach/blob/main/docs/notebooks/pulse-programs.ipynb) | gradients without a spatial grid: sequences written with phase lists and gradients, run as one branch per surviving coherence pathway instead of the cycle, each pathway with its own k-vector; nested, cogwheel and block phase cycles; DQF-COSY, gradient-selected COSY, pathway echoes under a read gradient, PGSE diffusion, a 23Na triple-quantum filter by phase cycling and by gradients, the explicit cycle as the reference, run on a lattice of Fourier modes when it has gradients |
| [Coherence transfer pathways: worked examples](ctps-examples.md) | [ctps-examples.ipynb](notebooks/ctps-examples.ipynb) · [nbviewer](https://nbviewer.org/github/ajerschow/spynach/blob/main/docs/notebooks/ctps-examples.ipynb) | a cookbook for `ctps`: double-quantum filter, imperfect spin echo, stimulated echo, NOESY-sized enumeration, HSQC, MQMAS nested versus cogwheel, multi-echo trains, cogwheel plus gradients, MRS crushers; then every check of the module's tests as a runnable example |
| [Radiation damping](radiation-damping.md) | [radiation-damping.ipynb](notebooks/radiation-damping.ipynb) · [nbviewer](https://nbviewer.org/github/ajerschow/spynach/blob/main/docs/notebooks/radiation-damping.ipynb) | the state-dependent integrator `iserstep` (Lie-group and Runge-Kutta-Munthe-Kaas methods, a port of Spinach's) on the Bloch-Maxwell radiation damping model, convergence orders; the spin-system treatment of radiation damping |
| [The distant dipolar field](distant-dipolar-field.md) | [distant-dipolar-field.ipynb](notebooks/distant-dipolar-field.ipynb) · [nbviewer](https://nbviewer.org/github/ajerschow/spynach/blob/main/docs/notebooks/distant-dipolar-field.ipynb) | the mean-field generator of a spin system in its own dipolar field (`dipolar_field`, for `iserstep`) and its use in pulse programs on the Fourier-mode lattice, no spatial grid: the demagnetising shift of the uniform mode by sample shape, the CRAZED build-up against the Bessel closed form, multiple spin echoes under a read gradient, concentration weights and the transverse term; conventions, limits |
| [RASER: continuous pumping with radiation damping (beta)](raser.md) | [raser.ipynb](notebooks/raser.ipynb) · [nbviewer](https://nbviewer.org/github/ajerschow/spynach/blob/main/docs/notebooks/raser.ipynb) | a continuous supply of spin order as a term of the relaxation superoperator (`pumping`, with `unit_state`; no Spinach counterpart), with a rate per target state and three forms (`state`, `turnover`, `source`); with `radiation_damping`: the train of bursts and the steady oscillation of a pumped line, the threshold, two lines sharing the coil, a pumped singlet in a weakly coupled pair, the chirp from the distant dipolar field; limits |
| [Radical-enhanced intersystem crossing (beta)](eisc.md) | [eisc.ipynb](notebooks/eisc.ipynb) · [nbviewer](https://nbviewer.org/github/ajerschow/spynach/blob/main/docs/notebooks/eisc.ipynb) | a chromophore with a stable radical, three electrons while excited and one in the ground state, as two density matrices joined by jump operators (`coupled_manifolds`; no Spinach counterpart): product and coupled states, the two parts of the exchange, the crossing and the decays as jumps, the levels against the exchange coupling, mixing of doublet and quartet by the zero-field splitting, the whole sequence with the polarisation of the radical, spin–orbit crossing as a control |
| [The radical pair mechanism (beta)](radical-pair.md) | [radical-pair.ipynb](notebooks/radical-pair.ipynb) · [nbviewer](https://nbviewer.org/github/ajerschow/spynach/blob/main/docs/notebooks/radical-pair.ipynb) | a pair of radicals born as a singlet, with one hyperfine-coupled nucleus, and its singlet and triplet products as three density matrices (`coupled_manifolds`): recombination as jump operators, singlet–triplet beats with their closed forms, the yield against the strength of the field (low-field effect, saturation, the crossing at 2J), against its direction (the compass), with dephasing, and under a radiofrequency field (line at the Larmor frequency); checked against RadicalPy |
| [Beyond the port](beyond-the-port.md) | [beyond-the-port.ipynb](notebooks/beyond-the-port.ipynb) · [nbviewer](https://nbviewer.org/github/ajerschow/spynach/blob/main/docs/notebooks/beyond-the-port.ipynb) | features with no Spinach counterpart, each with an example: `ctps`, non-ideal pulses and cogwheel search, interactive figures and `figure_png`, `compare` and the parity page, executable documentation |
| [Coming from Spinach](coming-from-spinach.md) | [coming-from-spinach.ipynb](notebooks/coming-from-spinach.ipynb) · [nbviewer](https://nbviewer.org/github/ajerschow/spynach/blob/main/docs/notebooks/coming-from-spinach.ipynb) | what carries over from Spinach and what differs: spin systems, basis, operators, Hamiltonians, parameters, calculation modalities, processing |
| [EPR spin systems with EasySpyn](easyspyn.md) | [easyspyn.ipynb](notebooks/easyspyn.ipynb) · [nbviewer](https://nbviewer.org/github/ajerschow/spynach/blob/main/docs/notebooks/easyspyn.ipynb) | the EasySpin port beside Spynach: spin systems as dicts with EasySpin's fields, `sop` and `stev`, `ham` with the field split, `levels`, `resfields`, line shapes and grids |
| [EPR simulations with EasySpyn](easyspyn-simulators.md) | [easyspyn-simulators.ipynb](notebooks/easyspyn-simulators.ipynb) · [nbviewer](https://nbviewer.org/github/ajerschow/spynach/blob/main/docs/notebooks/easyspyn-simulators.ipynb) | `pepper` for powders and crystals, `garlic` for solutions, `esfit` for fitting, `salt` for ENDOR, `curry` for magnetometry, `chili` for slow motion |
| [Coming from EasySpin](coming-from-easyspin.md) | [coming-from-easyspin.ipynb](notebooks/coming-from-easyspin.ipynb) · [nbviewer](https://nbviewer.org/github/ajerschow/spynach/blob/main/docs/notebooks/coming-from-easyspin.ipynb) | what carries over from EasySpin to `easyspyn`, what differs, and what is not ported |
| [Symbolic spin operators with SpynDynamica](spyndynamica.md) | [spyndynamica.ipynb](notebooks/spyndynamica.ipynb) · [nbviewer](https://nbviewer.org/github/ajerschow/spynach/blob/main/docs/notebooks/spyndynamica.ipynb) | the separate `spyndynamica` package, a port in progress of SpinDynamica: spin systems, product and spherical tensor operators with symbolic coefficients, rotations, closed-form weak-coupling evolution, bases, kets and exact matrices, operator bases and superoperators, axis systems, Euler angles and quaternions |
| [Simulations with SpynDynamica](spyndynamica-simulations.md) | [spyndynamica-simulations.ipynb](notebooks/spyndynamica-simulations.ipynb) · [nbviewer](https://nbviewer.org/github/ajerschow/spynach/blob/main/docs/notebooks/spyndynamica-simulations.ipynb) | the numeric engine of `spyndynamica`: sequences of pulses and delays with strong coupling and relaxation, signals and spectra, the isotope table, time-dependent and periodic Hamiltonians (COMPUTE), ensemble and powder averages, density operators and polarization levels, amplitude tables and optimisation, chemical exchange in extended Liouville space |
| [Algebras, symmetry and pictures with SpynDynamica](spyndynamica-symmetry.md) | [spyndynamica-symmetry.ipynb](notebooks/spyndynamica-symmetry.ipynb) · [nbviewer](https://nbviewer.org/github/ajerschow/spynach/blob/main/docs/notebooks/spyndynamica-symmetry.ipynb) | commutants, Lie algebras generated by Hamiltonians, accessible operators, abelian subalgebras, spin permutation groups and symmetry-adapted bases, the pairing of permutation and rotation symmetry; ovaloids of tensors, axis systems and rotation pictures in three dimensions |
| [Trajectories, level diagrams and adiabatic events with SpynDynamica](spyndynamica-adiabatic.md) | [spyndynamica-adiabatic.ipynb](notebooks/spyndynamica-adiabatic.ipynb) · [nbviewer](https://nbviewer.org/github/ajerschow/spynach/blob/main/docs/notebooks/spyndynamica-adiabatic.ipynb) | the state during a sequence as a function of time, bounds on what unitary evolution can transfer, energy levels followed along a parameter of the Hamiltonian, and events that the spin system follows adiabatically |
| [Redfield relaxation in closed form with SpynDynamica](spyndynamica-relaxation.md) | [spyndynamica-relaxation.ipynb](notebooks/spyndynamica-relaxation.ipynb) · [nbviewer](https://nbviewer.org/github/ajerschow/spynach/blob/main/docs/notebooks/spyndynamica-relaxation.ipynb) | relaxation rates as formulas (beyond SpinDynamica): dipolar coupling of like and unlike spins, shielding anisotropy with its symmetric and antisymmetric parts, quadrupolar coupling, zero-field splitting, spin rotation, scalar and random-field relaxation, g-anisotropy, hyperfine and Curie relaxation, with every cross-correlation; interactions switched on and off; rates between any two operators (cross-relaxation, the total magnetisation of a methyl group, singlet order) |
| [Coming from SpinDynamica](coming-from-spindynamica.md) | [coming-from-spindynamica.ipynb](notebooks/coming-from-spindynamica.ipynb) · [nbviewer](https://nbviewer.org/github/ajerschow/spynach/blob/main/docs/notebooks/coming-from-spindynamica.ipynb) | the table of SpinDynamica names and their `spyndynamica` counterparts, what is the same, what differs, and what is not ported |

The notebooks are saved with their outputs, plots included. On GitHub the
guides show each figure as a static image from `docs/figures/` and the
notebooks show the static copy saved with every figure; the nbviewer links
show the interactive figures. Open the notebooks
with `jupyter lab docs/notebooks/` after installing the `docs` extra from a clone (see "Development" in the
[README](../README.md)), or in
VS Code with the Python and Jupyter extensions; the plots are interactive
in both. (In a container whose CPU quota is below its visible core count,
set `OPENBLAS_NUM_THREADS` to the quota first; see the setup section of the
[Hilbert space guide](hilbert-space.md#setup).) The project page
[ajerschow.github.io/spynach](https://ajerschow.github.io/spynach/)
links every notebook through nbviewer as well.

[`spinach-credits.md`](spinach-credits.md) is a generated table of the Spinach authors of every Spynach
function that translates or derives from one (names from the Spinach developer team page, taken from the headers
of the original functions); `porting/tools/gen_spinach_authors.py` writes it, and the same lines, into the
docstrings. [`easyspin-credits.md`](easyspin-credits.md) is the same for `easyspyn` and EasySpin; EasySpin's
headers name no authors, so it lists the people who authored commits to each original file up to release 6.0.15
(and authors the source itself names), written by `porting/tools/gen_easyspin_authors.py`.

[`parity.md`](parity.md) is not a guide but a generated table: every fixture
case, tolerance and measured difference of the parity suite, written by
`oracle/parity_summary.py` from a test run together with the summary
paragraph on the project page; regenerate it after adding fixtures or
parity tests.

[`spintropy.md`](spintropy.md) is not a guide either: it records a comparison of the five full-size cases with
Spintropy, an independent Python translation of Spinach, kept apart from the comparison with Spinach. It has no
notebook, because Spintropy is not a dependency; its scripts are in `comparison/spintropy/`.

[`colab/easyspyn-quick-start.ipynb`](colab/easyspyn-quick-start.ipynb) and
[`colab/spyndynamica-quick-start.ipynb`](colab/spyndynamica-quick-start.ipynb) are the same kind of
notebook for EasySpyn and SpynDynamica, installing from PyPI.
[`colab/quick-start.ipynb`](colab/quick-start.ipynb) is a stand-alone
notebook for [Google Colab](https://colab.research.google.com/github/ajerschow/spynach/blob/main/docs/colab/quick-start.ipynb):
it installs Spynach from GitHub and runs the project page's two-spin
example with a plot. It is the one hand-written notebook (it is not
generated from a guide and is saved without outputs, since Colab runs it);
keep its example in step with the quick start on `index.html` and in the
README. `try.html` at the repository root runs Spynach, `easyspyn`, `ctps` and `spyndynamica`
in the browser (Pyodide, `worker.js`) with NMR, EPR, pathway and symbolic examples in an
editor, written into the page itself and run natively by
`tests/unit/test_playground_examples.py`. An example whose source has lines `# %% title` is
shown in cells (`assets/playground-cells.js`, `tests/unit/test_playground_cells.py`): give
every cell a title and end it with the expression to show. See the guide
[Beyond the port](beyond-the-port.md#spynach-in-the-browser). The project
site lists the guides by package on its documentation page, generated from
the table above by `scripts/build_site.py`, which files every guide under a
package; a new guide needs a row here and an entry in that script's groups.

To experiment, copy a notebook into `playground/` at the repository root
(ignored by git except for its README) and work on the copy; it uses the
same `spynach` code. The
notebooks in `docs/notebooks/` are rebuilt from the guides, so edits to them
are overwritten; if you run one there, `git restore docs/notebooks/` discards
the changed outputs.

## Example scripts

`examples/` at the repository root mirrors Spinach's `examples/` tree;
`examples/user_ml/` holds translations of the contributed scripts in
`user_ml/` (see its README). Python code contributed by users, such as
the 23Na triple-quantum build-up notebook, lives in `user_py/` at the
repository root (see its README); it is not generated from a guide and
not run by the tests. The 23Na build-up is also a playground example
([try.html#ex-na23-tqf](https://ajerschow.github.io/spynach/try.html#ex-na23-tqf)),
and the triple-quantum filter on the same spin, by phase cycling and by
gradients, follows in the [pulse programs](pulse-programs.md) guide
([`#ex-na23-tqf-cycle`](https://ajerschow.github.io/spynach/try.html#ex-na23-tqf-cycle),
[`#ex-na23-tqf-gradients`](https://ajerschow.github.io/spynach/try.html#ex-na23-tqf-gradients)).
Each script is a translation of the Spinach example of the same name at
the Spinach size (the guides above run reduced versions in seconds), and
is meant for a side-by-side comparison with MATLAB: it writes its FIDs
and spectrum as `.npy` files and its figure as `.html` into `out/` next
to itself (git-ignored), and `--compare FILE.mat` reports the normwise
relative error against a `.mat` file saved by the Spinach script (the
script's docstring gives the lines to add in MATLAB). The scripts are not
run by the test suite. For a timed and profiled comparison of both sides
with an HTML report, use the protocol in
[`comparison/README.md`](../comparison/README.md).

| script | Spinach example | full size in this container |
|---|---|---|
| `examples/nmr_liquids/noesy_strychnine.py` | `examples/nmr_liquids/noesy_strychnine.m` (22 protons, `IK-2`, Redfield, 500 ms NOESY) | 86 s on the 12-core Mac at 512 x 512 points and 66 s with Numba (12 316 states; Spinach: 101 s on the same Mac; 2 min 50 s on the 4 cores of the development container); `--npoints 64 --zerofill 256` runs in 15 s |
| `examples/relaxation_theory/maz_noesy_2.py` | `examples/relaxation_theory/maz_noesy_2.m` (methylaziridine, 7 protons + 14N, CSA tensors, 14N quadrupole, Redfield with scalar relaxation of the first and second kind, `IK-2`, 2 s NOESY) | 25 min on the 12-core Mac at 256 x 256 points without Numba and 4.5 min with it (19 314 states; 34 min in the development container; Spinach: 12.5 min on the same Mac), nearly all of it the SRFK integral, which exponentiates a 38 628-dimensional auxiliary matrix with 26 squarings as Spinach does; `--npoints` only shortens the NOESY stage |
| `examples/user_ml/li_exchange_equilibrium.py` | `user_ml/Li_exchange_equilibrium.m` (contributed: two-site 7Li exchange with quadrupolar and shift tensors, thermal state equilibrated under exchange, IME-thermalised Redfield relaxation, 2 s trajectory analysed with `trajan` and `stateinfo`) | about a second at full size (31 states: the two sites are separate chemical subsystems) |
| `examples/fundamentals/product_quadratures_2.py` | `examples/fundamentals/quadratures/product_quadratures_2.m` (the state-dependent integrator `iserstep` on a classical magnetisation vector under a chirped offset, relaxation and radiation damping: a 4096-point RKMK-DP8 reference and seven methods on ten grids of 256 to 2048 points; `--compare` against `mu_traj` and `bench`) | 31 s on the 12-core Mac (Spinach: 10.5 s on the same Mac; the per-step Python overhead on a 3 x 3 generator makes the benchmark stage three times slower than MATLAB, and Numba does not change it); `--np-ref 1024 --grids 4` runs in 3 s |
| `examples/user_ml/zulf_pf6_1d.py` | `user_ml/ZULF_PF6_1D.m` (contributed: PF6- at 2.7 uT, adiabatic-drop state from file, selective pulse, 16 384-point ZULF spectrum) | 36 s at 16 384 points (16 384 states; state-space reduction brings the subspaces below `krylov_tol`, so the propagator path is used) |

## Conventions for contributors

What to contribute first (examples on the existing kernel, parity with Spinach or EasySpin, browser examples
with a notebook) is in [`CONTRIBUTING.md`](../CONTRIBUTING.md). The documentation rules:

**Every user-facing change ships with user documentation in the same
commit.** A newly ported function, formalism, context, pulse sequence,
option, or behaviour change is not done until the guides describe it.

1. **Markdown is the source.** Guides are `docs/<name>.md`. Every
   ```` ```python ```` block is executed by `tests/docs/test_guides.py`, in
   order and in one namespace per guide, so examples must run as written
   and show what they claim with a `print` or a plot. Verification
   belongs in `tests/`, not in the guides, so they carry no `assert`
   statements.
2. **Notebooks and figures are generated.** `python docs/build_notebooks.py`
   writes `docs/notebooks/<name>.ipynb` for every guide, runs it in a fresh
   kernel, and saves it with its outputs; each Plotly figure is saved with a
   PNG copy (what GitHub shows) and written to `docs/figures/`. Never edit
   a notebook or a file in `docs/figures/` by hand; the tests fail if a
   notebook is stale, was saved without outputs, or has no guide, and if a
   figure file is missing.
3. **Plots** go in their own blocks, use `spynach.plotting` (or Plotly
   directly), end with the figure as the last expression so the notebook
   shows it, and define no names that later blocks need: without Plotly
   installed, the tests skip them. Each plotting block is followed by an
   image line `![caption](figures/<guide>-<what>.png)` that names the file
   the builder writes for it; the guide shows the image on GitHub and the
   notebook drops the line, since the cell above shows the figure. Show the
   results a section computes: spectra, FIDs, and comparisons between them.
4. **Keep examples fast** (a few seconds per guide). If a faithful
   translation of a Spinach example is slow, reduce its size and say what
   was changed and how to restore it.
5. **Compare with Spinach.** For every ported feature, update
   [Coming from Spinach](coming-from-spinach.md): what behaves the same,
   what differs (call syntax, defaults, return types, units, numerics), and
   what is still not ported. Move items out of the "not ported" lists of
   both guides and the README status table as they are ported.
6. **Name the spin system `spin_system`**, as Spinach does, in guides,
   README, examples and tests; when several coexist in one namespace, add
   a qualifier (`spin_system_hilb`, `spin_system_ik2`, `spin_system_plain`).
   Helper functions that build one are verbs or nouns (`make_spin_system`,
   `hn_pair`), never the bare name.
7. **Split guides by theme as they grow.** When a guide passes about 500
   lines, or a new formalism, context, or experiment family arrives, give it
   its own guide (for example `liouville-space.md`, `relaxation.md`,
   `solid-state.md`) rather than appending, and add it to the table above.
   Its notebook follows automatically.
7. Use 0-based spin numbers, Spinach's field names and units, and the
   verified tolerances; link to sections instead of repeating them.
