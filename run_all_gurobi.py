"""Run the complete workflow for one IHTC instance.

The script creates a feasible Gurobi solution, improves it with Simulated
Annealing, validates both files, and writes a small comparison table.
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path

from ihtc_core import Instance, evaluate, load_solution


def run(command: list[str], cwd: Path) -> None:
    print("\n>", " ".join(command))
    completed = subprocess.run(command, cwd=cwd)
    if completed.returncode != 0:
        raise SystemExit(completed.returncode)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("instance", type=Path)
    parser.add_argument("--out-dir", type=Path, default=Path("results/gurobi"))
    parser.add_argument("--milp-time-limit", type=float, default=300.0)
    parser.add_argument("--mip-gap", type=float, default=0.05)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--mip-focus", type=int, choices=(0, 1, 2, 3), default=1)
    parser.add_argument("--sa-iterations", type=int, default=30000)
    parser.add_argument("--sa-time-limit", type=float, default=None)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    instance = args.instance.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = instance.stem

    feasible = out_dir / f"{stem}_feasible_gurobi.json"
    improved = out_dir / f"{stem}_improved_gurobi_sa.json"
    feasible_log = out_dir / f"{stem}_feasible_gurobi.validation.txt"
    improved_log = out_dir / f"{stem}_improved_gurobi_sa.validation.txt"

    run(
        [
            sys.executable,
            "milp_feasible_gurobi.py",
            str(instance),
            str(feasible),
            "--log",
            str(feasible_log),
            "--time-limit",
            str(args.milp_time_limit),
            "--mip-gap",
            str(args.mip_gap),
            "--threads",
            str(args.threads),
            "--mip-focus",
            str(args.mip_focus),
            "--seed",
            str(args.seed),
        ],
        root,
    )

    sa_command = [
        sys.executable,
        "improve_sa.py",
        str(instance),
        str(feasible),
        str(improved),
        "--log",
        str(improved_log),
        "--iterations",
        str(args.sa_iterations),
        "--seed",
        str(args.seed),
    ]
    if args.sa_time_limit is not None:
        sa_command.extend(["--time-limit", str(args.sa_time_limit)])
    run(sa_command, root)

    run([sys.executable, "validate_solution.py", str(instance), str(feasible)], root)
    run([sys.executable, "validate_solution.py", str(instance), str(improved)], root)

    ihtc_instance = Instance.load(instance)
    feasible_eval = evaluate(ihtc_instance, load_solution(ihtc_instance, feasible))
    improved_eval = evaluate(ihtc_instance, load_solution(ihtc_instance, improved))
    if not feasible_eval.feasible or not improved_eval.feasible:
        raise RuntimeError("A saved solution failed the final feasibility check.")
    if improved_eval.total_cost > feasible_eval.total_cost:
        raise RuntimeError("Improvement output is worse than the feasible start.")

    comparison = out_dir / "comparison_gurobi.csv"
    with open(comparison, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["solution", "feasible", "hard_violations", "objective"])
        writer.writerow(["MILP_Gurobi", True, 0, feasible_eval.total_cost])
        writer.writerow(["MILP_Gurobi_plus_SA", True, 0, improved_eval.total_cost])

    results = out_dir / "results.csv"
    with open(results, "w", newline="", encoding="utf-8") as file:
        csv.writer(file).writerow([stem, improved_eval.total_cost])

    print("\nCOMPLETE")
    print("Feasible solution:", feasible)
    print("Improved solution:", improved)
    print("MILP objective:", feasible_eval.total_cost)
    print("Improved objective:", improved_eval.total_cost)
    print("Improvement:", feasible_eval.total_cost - improved_eval.total_cost)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
