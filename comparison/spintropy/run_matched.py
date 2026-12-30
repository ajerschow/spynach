"""Run cases in Spintropy with the magnetogyric ratios of Spinach 2.13 (gammas_spinach.json, the values
Spynach carries) put into Spintropy's isotope table in memory. Nothing of the installed package is
changed on disk. Same command line as run_spintropy.py; run.sh --matched calls it with --tag matched.

The table is set at import, outside the main guard, because Spintropy's worker processes import this
file again and need the same values."""

import json
import pathlib

import run_spintropy
import spintropy
from spintropy.kernel import spin as spin_module

spintropy.spin("1H")  # loads the table
table = spin_module._PERSISTENT
for name, gamma in json.loads((pathlib.Path(__file__).parent / "gammas_spinach.json").read_text()).items():
    table["gammas"][table["row_map"][name]] = gamma

if __name__ == "__main__":
    run_spintropy.main()
