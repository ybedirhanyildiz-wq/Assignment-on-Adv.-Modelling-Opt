"""Validate one IHTC 2024 solution with the project's Python checks.

The script prints hard-constraint violations and the weighted soft objective.
It returns exit code 0 only when the solution is feasible.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ihtc_core import Instance, evaluate, load_solution, format_evaluation


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("instance", type=Path)
    parser.add_argument("solution", type=Path)
    parser.add_argument("--log", type=Path, default=None)
    args = parser.parse_args()

    instance = Instance.load(args.instance)
    solution = load_solution(instance, args.solution)
    result = evaluate(instance, solution)
    text = format_evaluation(result, instance)
    print(text)
    if args.log:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        args.log.write_text(text + "\n", encoding="utf-8")
    return 0 if result.feasible else 2


if __name__ == "__main__":
    raise SystemExit(main())
