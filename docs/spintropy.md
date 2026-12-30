# A second port as a cross-check: Spintropy

[Spintropy](https://github.com/angusRobertson/spintropy) (Angus J. Robertson, MIT licence,
`spintropy-lite` on PyPI) is a Python translation of Spinach 2.13 made independently of Spynach. It keeps
Spinach's function names and takes dictionaries where Spinach takes structures. This page records what
came out of running the five comparison cases of [`comparison/`](../comparison/README.md) in Spintropy
2.13.1 on 30 December 2026, next to the Spinach and Spynach runs that the repository already stores. It is
separate from the comparison with Spinach: no test, table or timing of that comparison depends on it, and
the runs are made on request only.

This page has no notebook: Spintropy is not a dependency of Spynach, so nothing here is executed by the
tests. The scripts and the stored tables are in [`comparison/spintropy/`](../comparison/spintropy/README.md).

## What a second port can and cannot show

Spynach is tested against Spinach's own output at every stage ([parity.md](parity.md)). That finds every
place where the translation departs from Spinach, and no place where Spinach departs from its sources: an
error in the original is reproduced faithfully and passes. A second translation by other hands helps with
both kinds, within limits.

- Where Spynach and Spintropy agree with each other and with Spinach, two independent readings of the
  MATLAB source give the same numbers.
- Where the two ports agree with each other and not with Spinach, the difference is in something both
  took from elsewhere than the MATLAB line, as in the `LG4A` case below.
- Where one port stands apart, the pairwise differences say which.
- Neither port is independent of Spinach where both translate the same line as it stands. Checks of that
  kind need a source outside Spinach: an analytical result, a publication, or another program
  ([beyond-the-port.md](beyond-the-port.md), [parity.md](parity.md)).

## What was run

The five cases of the comparison, at full size: the strychnine NOESY, the zero-field PF6 spectrum, the
methylaziridine NOESY, the 7Li exchange case and the product quadrature benchmark. Each Spintropy case
file is written from the MATLAB case file of the comparison, statement by statement, with the same stage
names and array names, so that the saved arrays of the three programs can be laid side by side. Every
difference below is `||a - b|| / ||b||` over a whole saved array; where a case saves several arrays, the
largest is given.

## Result 1: the isotope tables differ

As installed, Spintropy differs from Spinach by much more than Spynach does:

| Case | Spynach - Spinach | Spintropy - Spinach, as installed |
|---|---|---|
| `noesy_strychnine` | 2.3e-12 | 2.0e-06 |
| `zulf_pf6_1d` | 8.1e-11 | 1.4e-02 |
| `maz_noesy_2` | 1.2e-13 | 5.0e-05 |
| `li_exchange_equilibrium` | 3.9e-13 | 1.1e-05 |

The cause is the table of magnetogyric ratios. Spintropy 2.13.1 carries other values than the Spinach
2.13 checkout that Spynach was ported from and is compared with:

| Isotope | Spinach 2.13 and Spynach, rad/(s T) | Spintropy 2.13.1, rad/(s T) | Relative difference |
|---|---|---|---|
| 1H | 2.6752218744e8 | 2.6752218708e8 | 1.4e-09 |
| electron | -1.76085963023e11 | -1.76085962784e11 | 1.4e-09 |
| 2H | 4.10662791e7 | 4.10662888e7 | 2.4e-07 |
| 7Li | 1.03977013e8 | 1.03975903e8 | 1.1e-05 |
| 6Li | 3.9371709e7 | 3.9371270e7 | 1.1e-05 |
| 13C | 6.728284e7 | 6.727880e7 | 6.0e-05 |
| 19F | 2.518148e8 | 2.517625e8 | 2.1e-04 |
| 14N | 1.9337792e7 | 1.9328825e7 | 4.6e-04 |
| 15N | -2.71261804e7 | -2.71136449e7 | 4.6e-04 |
| 31P | 1.08394e8 | 1.083294e8 | 6.0e-04 |

This page does not judge which table is closer to the literature; it records that the two differ, and by
how much. A relative difference of 1e-9 in the proton ratio is enough to move a 500 ms NOESY by 2e-6,
because the phase accumulated over the acquisition is thousands of radians.

## Result 2: with the same ratios, the ports agree

`run.sh --matched` puts the ratios of Spinach into Spintropy's table in memory (nothing of the installed
package is changed) and repeats the runs:

| Case | Spynach - Spinach | Spintropy - Spinach | Spynach - Spintropy |
|---|---|---|---|
| `noesy_strychnine` | 2.3e-12 | 2.3e-12 | 4.5e-15 |
| `zulf_pf6_1d` | 8.1e-11 | 8.1e-11 | 3.9e-13 |
| `li_exchange_equilibrium` | 3.9e-13 | 3.8e-13 | 5.6e-14 |
| `maz_noesy_2` | 1.2e-13 | 2.2e-08 | 2.2e-08 |

In the first three cases the two Python ports are closer to each other than either is to MATLAB: what
remains against Spinach is the difference between MATLAB's and NumPy's linear algebra, which the two
ports share. In the methylaziridine case Spintropy stands apart at 2e-8, the level its own parity page
reports for this example; the cause was not looked for.

The full tables, array by array, are
[`summary.md`](../comparison/spintropy/summary.md) (as installed) and
[`summary-matched.md`](../comparison/spintropy/summary-matched.md).

## Result 3: `LG4A` in Spinach differs from the published formula

The product quadrature benchmark has no nucleus in it, and six of the seven methods of `iserstep` agreed
between the three programs to roundoff. The seventh, `LG4A`, differed by 4 to 50% between Spintropy and
Spinach, with Spynach on Spinach's side. The last line of the method in `iserstep.m` is not the one of
formula (A.1) of Casas and Iserles, J. Phys. A 39, 5445 (2006): the paper has a commutator `[Q1, X]` where
Spinach has `Q1*Q2 - X*Q1`. Spintropy has the paper's form.

On a Hermitian generator with a curved time dependence
([`lg4a_order.py`](../comparison/spintropy/lg4a_order.py), and
[`lg4a_order_spinach.m`](../comparison/spintropy/lg4a_order_spinach.m) for Spinach's own function):

| Steps | Spinach 2.13 `LG4A` | order | norm error | paper's form (Spintropy, Spynach now) | order | norm error |
|---|---|---|---|---|---|---|
| 100 | 5.0e-06 | 3.00 | 4.2e-06 | 1.1e-07 | 4.00 | 1e-15 |
| 400 | 7.8e-08 | 3.00 | 6.6e-08 | 4.2e-10 | 4.00 | 3e-15 |
| 1600 | 1.2e-09 | 3.00 | 1.0e-09 | 1.6e-12 | 4.01 | 8e-15 |

Spynach had reproduced Spinach's line, as the parity tests require, and so had the same third order. It
now uses the published formula, which is a deliberate difference from Spinach 2.13
([radiation-damping.md](radiation-damping.md#lg4a-and-spinach)); after that change the benchmark array of
Spynach is equal to Spintropy's in every digit. `tests/unit/test_spintropy_reference.py` keeps a few
vectors computed by Spintropy and compares Spynach with them in every test run.

This is the kind of error that parity with the original cannot find, and the reason for looking at a
second port at all.

## Repeating it

```
cd comparison/spintropy
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python spintropy-lite==2.13.1
./run.sh                      # the five cases as installed, then summary.md
./run.sh --matched            # with the ratios of Spinach, then summary-matched.md
```

The runs take from seconds to some tens of minutes per case. Timings of Spintropy are not part of this
page.
