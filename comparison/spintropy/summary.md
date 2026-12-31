# Spinach, Spynach and Spintropy on the comparison cases

Written by `comparison/spintropy/compare.py` from the Spintropy runs as installed; see `docs/spintropy.md`. Differences are `||a - b|| / ||b||` over a whole array.

## noesy_strychnine

| Array | Spynach - Spinach | Spintropy - Spinach | Spynach - Spintropy | Note |
|---|---|---|---|---|
| `fid_cos` | 2.2e-12 | 2.0e-06 | 2.0e-06 |  |
| `fid_sin` | 2.3e-12 | 2.0e-06 | 2.0e-06 |  |
| `spectrum` | 1.3e-12 | 8.6e-07 | 8.6e-07 |  |

Spintropy 2.13.1, Python 3.12.5, NumPy 2.6.0, SciPy 1.18.1; 2026-12-30T13:01:17Z.

## zulf_pf6_1d

| Array | Spynach - Spinach | Spintropy - Spinach | Spynach - Spintropy | Note |
|---|---|---|---|---|
| `coil_x` | 0 | 6.7e-05 | 6.7e-05 |  |
| `coil_z` | 0 | 6.7e-05 | 6.7e-05 |  |
| `fid` | 1.5e-12 | 4.6e-04 | 4.6e-04 |  |
| `rho0` | 0 | 0 | 0 |  |
| `rho_pulse` | 2.4e-22 | 1.9e-09 | 1.9e-09 |  |
| `spectrum` | 8.1e-11 | 1.4e-02 | 1.4e-02 |  |

Spintropy 2.13.1, Python 3.12.5, NumPy 2.6.0, SciPy 1.18.1; 2026-12-30T13:02:24Z.

## maz_noesy_2

| Array | Spynach - Spinach | Spintropy - Spinach | Spynach - Spintropy | Note |
|---|---|---|---|---|
| `fid_cos` | 1.1e-13 | 5.0e-05 | 5.0e-05 |  |
| `fid_sin` | 1.2e-13 | 3.9e-05 | 3.9e-05 |  |
| `spectrum` | 1.1e-13 | 4.9e-05 | 4.9e-05 |  |

Spintropy 2.13.1, Python 3.12.5, NumPy 2.6.0, SciPy 1.18.1; 2026-12-30T13:36:38Z.

## li_exchange_equilibrium

| Array | Spynach - Spinach | Spintropy - Spinach | Spynach - Spintropy | Note |
|---|---|---|---|---|
| `coh_order` | 3.9e-13 | 1.1e-05 | 1.1e-05 |  |
| `corr_order` | 3.9e-13 | 1.1e-05 | 1.1e-05 |  |
| `rho_eq` | 1.2e-21 | 8.7e-11 | 8.7e-11 |  |
| `rho_eq_ex` | 2.6e-18 | 1.2e-10 | 1.2e-10 |  |
| `rho_final` | 9.9e-18 | 1.2e-10 | 1.2e-10 |  |
| `spin_total` | 3.9e-13 | 1.1e-05 | 1.1e-05 |  |
| `tensors` | 3.9e-13 | 1.1e-05 | 1.1e-05 |  |
| `time_eq` | 1.1e-16 | 1.1e-16 | 0 |  |
| `unit_population` | 0 | 0 | 0 |  |

Spintropy 2.13.1, Python 3.12.5, NumPy 2.6.0, SciPy 1.18.1; 2026-12-30T13:36:41Z.

## product_quadratures_2

| Array | Spynach - Spinach | Spintropy - Spinach | Spynach - Spintropy | Note |
|---|---|---|---|---|
| `bench` | 5.0e-14 | 2.2e-04 | 2.2e-04 |  |
| `mu_traj` | 9.2e-15 | 9.2e-15 | 0 |  |
| `np` | 0 | 0 | 0 |  |

Spintropy 2.13.1, Python 3.12.5, NumPy 2.6.0, SciPy 1.18.1; 2026-12-30T13:37:08Z.
