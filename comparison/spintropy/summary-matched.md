# Spinach, Spynach and Spintropy on the comparison cases

Written by `comparison/spintropy/compare.py` from the Spintropy runs tagged `matched`; see `docs/spintropy.md`. Differences are `||a - b|| / ||b||` over a whole array.

## noesy_strychnine

| Array | Spynach - Spinach | Spintropy - Spinach | Spynach - Spintropy | Note |
|---|---|---|---|---|
| `fid_cos` | 2.2e-12 | 2.2e-12 | 4.5e-15 |  |
| `fid_sin` | 2.3e-12 | 2.3e-12 | 4.5e-15 |  |
| `spectrum` | 1.3e-12 | 1.3e-12 | 3.6e-15 |  |

Spintropy 2.13.1, Python 3.12.5, NumPy 2.6.0, SciPy 1.18.1; 2026-12-30T13:51:21Z.

## zulf_pf6_1d

| Array | Spynach - Spinach | Spintropy - Spinach | Spynach - Spintropy | Note |
|---|---|---|---|---|
| `coil_x` | 0 | 0 | 0 |  |
| `coil_z` | 0 | 0 | 0 |  |
| `fid` | 1.5e-12 | 1.5e-12 | 5.2e-15 |  |
| `rho0` | 0 | 0 | 0 |  |
| `rho_pulse` | 2.4e-22 | 2.3e-22 | 2.0e-22 |  |
| `spectrum` | 8.1e-11 | 8.1e-11 | 3.9e-13 |  |

Spintropy 2.13.1, Python 3.12.5, NumPy 2.6.0, SciPy 1.18.1; 2026-12-30T13:50:05Z.

## maz_noesy_2

| Array | Spynach - Spinach | Spintropy - Spinach | Spynach - Spintropy | Note |
|---|---|---|---|---|
| `fid_cos` | 1.1e-13 | 2.2e-08 | 2.2e-08 |  |
| `fid_sin` | 1.2e-13 | 2.1e-08 | 2.1e-08 |  |
| `spectrum` | 1.1e-13 | 1.8e-08 | 1.8e-08 |  |

Spintropy 2.13.1, Python 3.12.5, NumPy 2.6.0, SciPy 1.18.1; 2026-12-30T14:13:20Z.

## li_exchange_equilibrium

| Array | Spynach - Spinach | Spintropy - Spinach | Spynach - Spintropy | Note |
|---|---|---|---|---|
| `coh_order` | 3.9e-13 | 3.8e-13 | 5.6e-14 |  |
| `corr_order` | 3.9e-13 | 3.8e-13 | 5.6e-14 |  |
| `rho_eq` | 1.2e-21 | 8.7e-33 | 1.2e-21 |  |
| `rho_eq_ex` | 2.6e-18 | 6.6e-20 | 2.6e-18 |  |
| `rho_final` | 9.9e-18 | 9.9e-18 | 4.4e-23 |  |
| `spin_total` | 3.9e-13 | 3.8e-13 | 5.6e-14 |  |
| `tensors` | 3.9e-13 | 3.8e-13 | 5.6e-14 |  |
| `time_eq` | 1.1e-16 | 1.1e-16 | 0 |  |
| `unit_population` | 0 | 0 | 0 |  |

Spintropy 2.13.1, Python 3.12.5, NumPy 2.6.0, SciPy 1.18.1; 2026-12-30T13:49:15Z.

## product_quadratures_2

| Array | Spynach - Spinach | Spintropy - Spinach | Spynach - Spintropy | Note |
|---|---|---|---|---|
| `bench` | 5.0e-14 | 2.2e-04 | 2.2e-04 |  |
| `mu_traj` | 9.2e-15 | 9.2e-15 | 0 |  |
| `np` | 0 | 0 | 0 |  |

Spintropy 2.13.1, Python 3.12.5, NumPy 2.6.0, SciPy 1.18.1; 2026-12-30T15:46:30Z.
