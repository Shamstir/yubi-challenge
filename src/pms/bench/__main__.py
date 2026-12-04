"""Entrypoint for `python -m pms.bench`."""

from __future__ import annotations

from pathlib import Path

from pms.bench.runner import run_benchmarks


def main() -> None:
    run_benchmarks()
    print(Path("benchmarks/results.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
