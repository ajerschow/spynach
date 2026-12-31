# Spintropy as a third side

The five comparison cases run in [Spintropy](https://github.com/angusRobertson/spintropy) (A. J. Robertson,
MIT licence), an independent Python translation of Spinach, and laid beside the Spinach and Spynach runs of
`comparison/runs/<case>-numba`. What was found is in [`docs/spintropy.md`](../../docs/spintropy.md). This
folder is separate from the comparison with Spinach: nothing else in the repository calls it, and it is run
on request only.

| File | What it is |
|---|---|
| `cases/<case>_spintropy.py` | the case, written from `comparison/cases/<case>/<case>_spinach.m` with the same stage and array names; `run(timer, **options) -> data` |
| `run_spintropy.py` | runs cases in Spintropy and writes `runs/<case>[-<tag>]/` (arrays, log, timings; not stored in the repository) |
| `run_matched.py`, `gammas_spinach.json` | the same with the magnetogyric ratios of Spinach 2.13 set in Spintropy's table in memory |
| `compare.py` | the differences of every saved array for the three pairs: `summary.md`, `summary-matched.md` and their `.json` |
| `run.sh [--matched] [case ...]` | runs and compares |
| `lg4a_order.py`, `lg4a_order_spinach.m`, `lg4a_order-*` | order and norm conservation of `iserstep`'s `LG4A` (and Spynach's `CI4`) in Spynach, Spintropy and Spinach on a generator curved in time, with the outputs of 30 December 2026 |
| `lg4a_ci4_benchmark.py`, `.json` | `LG4A` and `CI4` of Spynach on the model of Spinach's product quadrature benchmark, down to 65 536 steps |

Spintropy goes into an environment of its own, so that Spynach's is not touched:

```
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python spintropy-lite==2.13.1
./run.sh li_exchange_equilibrium product_quadratures_2      # two short cases
```

`SPINTROPY_PYTHON` names another interpreter, `SPYNACH_PYTHON` the one that runs `compare.py` (default
`.venv-mac/bin/python` at the repository root). Spintropy's disk cache is redirected to `cache/` here and is
off unless a case enables it; none does.

No Spintropy code is in this repository. The stored summaries hold differences only; timings are written to
`runs/`, which is not stored.
