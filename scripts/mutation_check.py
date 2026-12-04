"""Exhaustive operator & constant mutation tester across compliance, ledger, execution, and money.

Mutates ONE site at a time:
- Operators (<= <-> <, >= <-> >, + <-> -, and <-> or, == <-> !=) across:
  rules.py, gate.py, ledger/store.py, sim/execution.py, domain/money.py
- Integer constants (+1 and -1) in rules.py

Runs `python -B -m pytest -x -q` for each mutant, restores the file in a finally block,
and prints killed/survived per mutant plus the overall score.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import io
import subprocess
import sys
import tokenize
from dataclasses import dataclass
from pathlib import Path

TARGET_FILES = [
    Path("src/pms/compliance/rules.py"),
    Path("src/pms/compliance/gate.py"),
    Path("src/pms/ledger/store.py"),
    Path("src/pms/sim/execution.py"),
    Path("src/pms/domain/money.py"),
]

INT_CONST_FILES = {
    Path("src/pms/compliance/rules.py"),
}

SWAP_MAP: dict[str, str] = {
    "<=": "<",
    "<": "<=",
    ">=": ">",
    ">": ">=",
    "+": "-",
    "-": "+",
    "and": "or",
    "or": "and",
    "==": "!=",
    "!=": "==",
}


@dataclass(frozen=True)
class Mutant:
    file_path: Path
    line: int
    col: int
    start_idx: int
    end_idx: int
    orig_op: str
    mut_op: str
    snippet: str


def _line_offsets(source: str) -> list[int]:
    offsets = [0]
    for line in source.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line))
    return offsets


def _pos_to_idx(offsets: list[int], lineno: int, col: int) -> int:
    return offsets[lineno - 1] + col


def find_mutants(path: Path) -> list[Mutant]:
    source = path.read_text(encoding="utf-8")
    lines = source.splitlines()
    offsets = _line_offsets(source)
    tree = ast.parse(source)

    tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
    op_spans: list[tuple[int, int, str, str, int, int]] = []

    def _find_token_between(
        s_idx: int, e_idx: int, expected: str
    ) -> tuple[int, int, int, int] | None:
        for tok in tokens:
            if tok.string != expected:
                continue
            ts = _pos_to_idx(offsets, tok.start[0], tok.start[1])
            te = _pos_to_idx(offsets, tok.end[0], tok.end[1])
            if s_idx <= ts and te <= e_idx:
                return ts, te, tok.start[0], tok.start[1]
        return None

    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
            op_str = "+" if isinstance(node.op, ast.Add) else "-"
            s_idx = _pos_to_idx(offsets, node.left.end_lineno, node.left.end_col_offset)
            e_idx = _pos_to_idx(offsets, node.right.lineno, node.right.col_offset)
            found = _find_token_between(s_idx, e_idx, op_str)
            if found:
                ts, te, ln, col = found
                op_spans.append((ts, te, op_str, SWAP_MAP[op_str], ln, col))
        elif isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)):
            op_str = "and" if isinstance(node.op, ast.And) else "or"
            for i in range(len(node.values) - 1):
                left, right = node.values[i], node.values[i + 1]
                s_idx = _pos_to_idx(offsets, left.end_lineno, left.end_col_offset)
                e_idx = _pos_to_idx(offsets, right.lineno, right.col_offset)
                found = _find_token_between(s_idx, e_idx, op_str)
                if found:
                    ts, te, ln, col = found
                    op_spans.append((ts, te, op_str, SWAP_MAP[op_str], ln, col))
        elif isinstance(node, ast.Compare):
            exprs = [node.left, *node.comparators]
            for i, cmp_op in enumerate(node.ops):
                op_map = {
                    ast.LtE: "<=",
                    ast.Lt: "<",
                    ast.GtE: ">=",
                    ast.Gt: ">",
                    ast.Eq: "==",
                    ast.NotEq: "!=",
                }
                op_str = op_map.get(type(cmp_op))
                if op_str is None:
                    continue
                s_idx = _pos_to_idx(offsets, exprs[i].end_lineno, exprs[i].end_col_offset)
                e_idx = _pos_to_idx(offsets, exprs[i + 1].lineno, exprs[i + 1].col_offset)
                found = _find_token_between(s_idx, e_idx, op_str)
                if found:
                    ts, te, ln, col = found
                    op_spans.append((ts, te, op_str, SWAP_MAP[op_str], ln, col))
        elif (
            path in INT_CONST_FILES
            and isinstance(node, ast.Constant)
            and isinstance(node.value, int)
            and not isinstance(node.value, bool)
        ):
            ts = _pos_to_idx(offsets, node.lineno, node.col_offset)
            te = _pos_to_idx(offsets, node.end_lineno, node.end_col_offset)
            raw_tok = source[ts:te]
            if raw_tok.lstrip("-").replace("_", "").isdigit():
                val = node.value
                op_spans.append((ts, te, raw_tok, str(val + 1), node.lineno, node.col_offset))
                op_spans.append((ts, te, raw_tok, str(val - 1), node.lineno, node.col_offset))

    seen: set[tuple[int, int, str]] = set()
    mutants: list[Mutant] = []
    for ts, te, orig_op, mut_op, ln, col in sorted(op_spans):
        if (ts, te, mut_op) in seen:
            continue
        seen.add((ts, te, mut_op))
        mutants.append(
            Mutant(
                file_path=path,
                line=ln,
                col=col,
                start_idx=ts,
                end_idx=te,
                orig_op=orig_op,
                mut_op=mut_op,
                snippet=lines[ln - 1].strip(),
            )
        )
    return mutants


def main() -> int:
    parser = argparse.ArgumentParser(description="Per-file or full operator/constant mutation checker")
    parser.add_argument(
        "--files",
        nargs="+",
        type=Path,
        default=None,
        help="Optional subset of target files to mutate",
    )
    args = parser.parse_args()
    target_files = args.files if args.files is not None else TARGET_FILES

    originals: dict[Path, str] = {}
    orig_hashes: dict[Path, str] = {}
    all_mutants: list[Mutant] = []
    for path in target_files:
        src = path.read_text(encoding="utf-8")
        originals[path] = src
        orig_hashes[path] = hashlib.sha256(src.encode("utf-8")).hexdigest()
        all_mutants.extend(find_mutants(path))

    killed = 0
    survived: list[tuple[int, Mutant]] = []
    total = len(all_mutants)

    for cache_dir in Path("src/pms").rglob("__pycache__"):
        for pyc in cache_dir.glob("*"):
            pyc.unlink(missing_ok=True)

    base_proc = subprocess.run(
        [sys.executable, "-B", "-m", "pytest", "-x", "-q", "--tb=short"],
        capture_output=True,
        text=True,
    )
    if base_proc.returncode != 0:
        print("Baseline pytest failed before mutation testing:\n", base_proc.stdout, base_proc.stderr)
        return 2

    print(f"Found {total} mutants across {[str(p) for p in target_files]}", flush=True)

    try:
        for idx, m in enumerate(all_mutants, start=1):
            src = originals[m.file_path]
            mutated = src[: m.start_idx] + m.mut_op + src[m.end_idx :]
            try:
                m.file_path.write_text(mutated, encoding="utf-8")
                try:
                    proc = subprocess.run(
                        [
                            sys.executable,
                            "-B",
                            "-m",
                            "pytest",
                            "-x",
                            "-q",
                            "--tb=no",
                            "tests/test_mutation_boundaries.py",
                            "tests/test_compliance_rules.py",
                            "tests/test_money_and_models.py",
                            "tests/test_ledger.py",
                            "tests/test_ledger_tamper.py",
                            "tests/test_gate_contracts.py",
                            "tests/test_edge_cases.py",
                            "tests/test_adversarial_and_e2e.py",
                            "tests/test_property_state_machine.py",
                        ],
                        capture_output=True,
                        text=True,
                        timeout=60,
                    )
                    is_killed = proc.returncode != 0
                except subprocess.TimeoutExpired:
                    is_killed = True
            finally:
                m.file_path.write_text(src, encoding="utf-8")

            status = "KILLED" if is_killed else "SURVIVED"
            if is_killed:
                killed += 1
            else:
                survived.append((idx, m))
            print(
                f"[{idx:03d}/{total:03d}] {status:8s} {m.file_path.name}:{m.line}:{m.col} "
                f"({m.orig_op} -> {m.mut_op}) | {m.snippet}",
                flush=True,
            )
    finally:
        for path, src in originals.items():
            path.write_text(src, encoding="utf-8")
            cur_hash = hashlib.sha256(path.read_text(encoding="utf-8").encode("utf-8")).hexdigest()
            assert cur_hash == orig_hashes[path], f"Restore checksum mismatch for {path}"

    git_check = subprocess.run(
        ["git", "rev-parse", "--is-inside-work-tree"],
        capture_output=True,
        text=True,
    )
    if git_check.returncode == 0:
        diff_res = subprocess.run(["git", "diff", "--quiet"])
        print(f"git diff --quiet exit code: {diff_res.returncode}")
    else:
        print("git check: not a git repository; SHA-256 restore verified on all target files.")

    score = (100.0 * killed / total) if total else 100.0
    print(f"\nMUTATION SCORE: {killed}/{total} killed ({score:.2f}%), {len(survived)} survived")
    if survived:
        print("\nSURVIVING MUTANTS:")
        for idx, m in survived:
            print(f"  [{idx:03d}] {m.file_path.name}:{m.line}:{m.col} ({m.orig_op} -> {m.mut_op}) | {m.snippet}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
