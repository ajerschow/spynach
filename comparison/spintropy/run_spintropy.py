"""Run comparison cases in Spintropy (a separate Python translation of Spinach), as a third side.

    SPINTROPY_CACHE=$PWD/cache .venv/bin/python run_spintropy.py [case ...] [--option key=value] [--tag NAME]

Each case is cases/<case>_spintropy.py with run(timer, **options) -> data, written from
comparison/cases/<case>/<case>_spinach.m with the same stage labels and array names. Results go to
runs/<case>[-<tag>]/: console.log, timings.json, data.npz, meta.json. Imports nothing of Spynach.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import importlib.util
import json
import os
import platform
import sys
import time
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CASES = ["noesy_strychnine", "zulf_pf6_1d", "maz_noesy_2", "li_exchange_equilibrium", "product_quadratures_2"]


class Timer:
    def __init__(self) -> None:
        self.records: list[dict] = []

    @contextmanager
    def stage(self, label: str):
        t0 = time.perf_counter()
        try:
            yield
        finally:
            seconds = time.perf_counter() - t0
            self.records.append({"label": label, "seconds": seconds})
            print(f"{label:32s} {seconds:8.1f} s", flush=True)


class Tee:
    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, text):
        self.stream.write(text)
        self.log.write(text)

    def flush(self):
        self.stream.flush()
        self.log.flush()


def meta(case: str, options: dict) -> dict:
    import scipy
    from threadpoolctl import threadpool_info

    return {
        "case": case,
        "options": options,
        "created_utc": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "spintropy": importlib.metadata.version("spintropy-lite"),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "threadpools": [
            {k: p.get(k) for k in ("user_api", "internal_api", "num_threads", "version")} for p in threadpool_info()
        ],
        "thread_env": {k: v for k, v in os.environ.items() if k.endswith("NUM_THREADS")},
        "cache": os.environ.get("SPINTROPY_CACHE"),
        "cache_files_before": int(os.environ.get("CACHE_FILES_BEFORE", "-1")),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
    }


def run_case(case: str, options: dict, tag: str | None) -> None:
    out = HERE / "runs" / (case + (f"-{tag}" if tag else ""))
    out.mkdir(parents=True, exist_ok=True)
    spec = importlib.util.spec_from_file_location(f"case_{case}", HERE / "cases" / f"{case}_spintropy.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    cache = Path(os.environ["SPINTROPY_CACHE"])
    os.environ["CACHE_FILES_BEFORE"] = str(sum(1 for p in cache.rglob("*") if p.is_file()))
    with open(out / "console.log", "w") as log:
        stdout, stderr = sys.stdout, sys.stderr
        sys.stdout, sys.stderr = Tee(stdout, log), Tee(stderr, log)
        try:
            print(f"== {case} (Spintropy {importlib.metadata.version('spintropy-lite')}) -> {out}")
            timer = Timer()
            wall = time.perf_counter()
            data = module.run(timer, **options)
            total = time.perf_counter() - wall
            print(f"{'total':32s} {total:8.1f} s")
        finally:
            sys.stdout, sys.stderr = stdout, stderr
    np.savez(out / "data.npz", **{k: np.asarray(v) for k, v in data.items()})
    (out / "timings.json").write_text(json.dumps({"stages": timer.records, "total_s": total}, indent=2))
    (out / "meta.json").write_text(json.dumps(meta(case, options), indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cases", nargs="*")
    ap.add_argument("--option", action="append", default=[])
    ap.add_argument("--tag")
    args = ap.parse_args()
    if "SPINTROPY_CACHE" not in os.environ:
        raise SystemExit("set SPINTROPY_CACHE to a folder inside this directory")
    options = {}
    for pair in args.option:
        key, _, value = pair.partition("=")
        options[key] = json.loads(value)
    import matplotlib

    matplotlib.use("Agg")
    for case in args.cases or CASES:
        run_case(case, options, args.tag)


if __name__ == "__main__":
    main()
