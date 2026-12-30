"""Lay the three sides of each comparison case side by side: Spinach, Spynach, Spintropy.

    PYTHONPATH=src python comparison/spintropy/compare.py [--tag matched] [--timings]     (repository root)

Reads comparison/runs/<case>-numba/{spinach,spynach} (the runs of the repository) and
comparison/spintropy/runs/<case>[-<tag>] (made by run.sh, not stored in the repository), and writes
summary[-<tag>].md and .json next to this file: for every saved array the normwise relative difference
of each pair. The stored files hold no timings; --timings prints the wall clock per stage to the terminal.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from comparison.report import load_data  # noqa: E402

CASES = ["noesy_strychnine", "zulf_pf6_1d", "maz_noesy_2", "li_exchange_equilibrium", "product_quadratures_2"]
PAIRS = [("spynach", "spinach"), ("spintropy", "spinach"), ("spynach", "spintropy")]


def difference(x: np.ndarray, y: np.ndarray) -> dict:
    """||x - y|| / ||y||, as comparison/report.py computes it, and where the largest element difference is."""
    x, y = np.asarray(x), np.asarray(y)
    if x.shape != y.shape and np.squeeze(x).shape == np.squeeze(y).shape:
        x, y = np.squeeze(x), np.squeeze(y)
    if x.shape != y.shape:
        return {"rel": None, "note": f"shapes {x.shape} and {y.shape}"}
    diff, ref = np.linalg.norm((x - y).ravel()), np.linalg.norm(y.ravel())
    out = {"rel": float(diff / ref) if ref > 0 else (0.0 if diff == 0 else float("inf"))}
    if x.size:
        where = int(np.argmax(np.abs(x - y)))
        out["max_abs"] = float(np.abs(x - y).ravel()[where])
        out["at"] = [int(i) for i in np.unravel_index(where, x.shape)]
        out["scale"] = float(np.abs(y).max())
    return out


def stages(path: Path) -> dict:
    if not path.exists():
        return {}
    t = json.loads(path.read_text())
    return {r["label"]: r["seconds"] for r in t["stages"]} | {"total": t["total_s"]}


def case_summary(case: str, tag: str | None) -> dict | None:
    repo = ROOT / "comparison" / "runs" / f"{case}-numba"
    third = HERE / "runs" / (case + (f"-{tag}" if tag else ""))
    if not (third / "data.npz").exists():
        return None
    data = {
        "spinach": load_data(repo / "spinach"),
        "spynach": load_data(repo / "spynach"),
        "spintropy": load_data(third),
    }
    times = {
        "spinach": stages(repo / "spinach" / "timings.json"),
        "spynach": stages(repo / "spynach" / "timings.json"),
        "spintropy": stages(third / "timings.json"),
    }
    names = sorted(set().union(*(set(d) for d in data.values())))
    arrays = {}
    for name in names:
        row = {"shapes": {side: list(d[name].shape) for side, d in data.items() if name in d}}
        for a, b in PAIRS:
            if name in data[a] and name in data[b]:
                row[f"{a}-{b}"] = difference(data[a][name], data[b][name])
        arrays[name] = row
    meta = json.loads((third / "meta.json").read_text())
    kept = {k: meta[k] for k in ("spintropy", "python", "numpy", "scipy", "created_utc", "options")}
    return {"case": case, "times": times, "arrays": arrays, "spintropy": kept}


def fmt(x) -> str:
    if x is None:
        return ""
    return "0" if x == 0 else f"{x:.1e}"


def seconds(x) -> str:
    return "" if x is None else (f"{x:.2f}" if x < 10 else f"{x:.0f}")


def timing_table(summaries: list[dict]) -> str:
    out = []
    for s in summaries:
        t = s["times"]
        out += ["", f"{s['case']}: stage, Spinach / s, Spynach / s, Spintropy / s"]
        for label in list(t["spinach"]) or list(t["spintropy"]):
            cells = "  ".join(f"{seconds(t[k].get(label)):>8s}" for k in ("spinach", "spynach", "spintropy"))
            out.append(f"  {label:20s} {cells}")
    return "\n".join(out)


def markdown(summaries: list[dict], tag: str | None) -> str:
    out = ["# Spinach, Spynach and Spintropy on the comparison cases", ""]
    out += [
        "Written by `comparison/spintropy/compare.py`"
        + (f" from the Spintropy runs tagged `{tag}`" if tag else " from the Spintropy runs as installed")
        + "; see `docs/spintropy.md`. Differences are `||a - b|| / ||b||` over a whole array.",
    ]
    for s in summaries:
        out += ["", f"## {s['case']}", ""]
        out += [
            "| Array | Spynach - Spinach | Spintropy - Spinach | Spynach - Spintropy | Note |",
            "|---|---|---|---|---|",
        ]
        for name, row in s["arrays"].items():
            cells, notes = [], []
            for a, b in PAIRS:
                d = row.get(f"{a}-{b}")
                cells.append(fmt(d["rel"]) if d else "")
                if d and d.get("note"):
                    notes.append(f"{a}/{b}: {d['note']}")
            missing = [side for side in ("spinach", "spynach", "spintropy") if side not in row["shapes"]]
            if missing:
                notes.append("not in " + ", ".join(missing))
            out.append(f"| `{name}` | " + " | ".join(cells) + " | " + "; ".join(notes) + " |")
        m = s["spintropy"]
        out += [
            "",
            f"Spintropy {m['spintropy']}, Python {m['python']}, NumPy {m['numpy']}, SciPy {m['scipy']}; "
            f"{m['created_utc']}.",
        ]
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag")
    ap.add_argument("--timings", action="store_true", help="print the wall clock per stage (not stored)")
    args = ap.parse_args()
    summaries = [s for s in (case_summary(c, args.tag) for c in CASES) if s]
    if args.timings:
        print(timing_table(summaries))
    stored = [{k: v for k, v in s.items() if k != "times"} for s in summaries]
    suffix = f"-{args.tag}" if args.tag else ""
    (HERE / f"summary{suffix}.json").write_text(json.dumps(stored, indent=1) + "\n")
    (HERE / f"summary{suffix}.md").write_text(markdown(stored, args.tag))
    print(markdown(stored, args.tag))


if __name__ == "__main__":
    main()
