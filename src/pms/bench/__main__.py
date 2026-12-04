"""Entrypoint for `python -m pms.bench`."""

from __future__ import annotations

import argparse
from pathlib import Path

from pms.bench.runner import run_benchmarks, run_scale_benchmark


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="pms.bench")
    parser.add_argument("--scale", action="store_true", help="Run 500-client scale benchmark")
    args = parser.parse_args(argv)
    if args.scale:
        run_scale_benchmark()
        print(Path("benchmarks/scale_500.md").read_text(encoding="utf-8"))
    else:
        run_benchmarks()
        print(Path("benchmarks/results.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
