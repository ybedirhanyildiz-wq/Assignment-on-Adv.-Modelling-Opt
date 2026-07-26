"""Run the Gurobi and Simulated Annealing workflow for several instances.

Completed and valid instances are skipped unless ``--overwrite`` is used. Each
instance keeps separate feasible and improved files, and the script updates a
master results table after every run.
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path

from ihtc_core import Instance, evaluate, load_solution


def instance_name(index: int) -> str:
    return f"i{index:02d}"


def evaluate_saved(instance_path: Path, solution_path: Path):
    instance = Instance.load(instance_path)
    solution = load_solution(instance, solution_path)
    return evaluate(instance, solution)


def run_command(command: list[str], cwd: Path) -> int:
    print("\n>", " ".join(command), flush=True)
    completed = subprocess.run(command, cwd=cwd)
    return completed.returncode


def write_master_results(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "instance",
        "status",
        "milp_feasible",
        "milp_objective",
        "improved_feasible",
        "improved_objective",
        "improvement",
        "elapsed_seconds",
        "message",
    ]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--instance-dir",
        type=Path,
        default=Path("."),
        help="Folder containing i01.json ... i30.json (default: project folder)",
    )
    parser.add_argument("--start", type=int, default=1, help="First instance number (default: 1)")
    parser.add_argument("--end", type=int, default=30, help="Last instance number (default: 30)")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("results_gurobi"),
        help="Root output folder",
    )
    parser.add_argument("--milp-time-limit", type=float, default=300.0)
    parser.add_argument("--mip-gap", type=float, default=0.05)
    parser.add_argument("--threads", type=int, default=0)
    parser.add_argument("--mip-focus", type=int, choices=(0, 1, 2, 3), default=1)
    parser.add_argument("--sa-iterations", type=int, default=30000)
    parser.add_argument("--sa-time-limit", type=float, default=None)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-run instances even if both valid output files already exist",
    )
    parser.add_argument(
        "--stop-on-error",
        action="store_true",
        help="Stop immediately if an instance fails; otherwise record failure and continue",
    )
    args = parser.parse_args()

    if args.start < 1 or args.end < args.start:
        parser.error("Require 1 <= --start <= --end")

    root = Path(__file__).resolve().parent
    instance_dir = args.instance_dir.resolve()
    out_root = args.out_dir.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    master_csv = out_root / "all_results.csv"

    rows: list[dict[str, object]] = []

    print(f"Starting with {instance_name(args.start)}.json")
    print(f"Ending with   {instance_name(args.end)}.json")
    print(f"Outputs:      {out_root}")
    print("Resume mode:  ON (use --overwrite to rerun completed instances)")

    for index in range(args.start, args.end + 1):
        stem = instance_name(index)
        instance_path = instance_dir / f"{stem}.json"
        instance_out = out_root / stem
        feasible_path = instance_out / f"{stem}_feasible_gurobi.json"
        improved_path = instance_out / f"{stem}_improved_gurobi_sa.json"
        started = time.perf_counter()

        row: dict[str, object] = {
            "instance": stem,
            "status": "",
            "milp_feasible": "",
            "milp_objective": "",
            "improved_feasible": "",
            "improved_objective": "",
            "improvement": "",
            "elapsed_seconds": "",
            "message": "",
        }

        print("\n" + "=" * 72)
        print(f"INSTANCE {stem} ({index - args.start + 1}/{args.end - args.start + 1})")
        print("=" * 72)

        if not instance_path.exists():
            row.update(
                status="MISSING_INSTANCE",
                elapsed_seconds=round(time.perf_counter() - started, 2),
                message=f"File not found: {instance_path}",
            )
            rows.append(row)
            write_master_results(master_csv, rows)
            print(row["message"])
            if args.stop_on_error:
                return 2
            continue

        # Reuse an instance only when both saved solutions still validate.
        if not args.overwrite and feasible_path.exists() and improved_path.exists():
            try:
                feasible_eval = evaluate_saved(instance_path, feasible_path)
                improved_eval = evaluate_saved(instance_path, improved_path)
                if feasible_eval.feasible and improved_eval.feasible:
                    row.update(
                        status="SKIPPED_VALID",
                        milp_feasible=True,
                        milp_objective=feasible_eval.total_cost,
                        improved_feasible=True,
                        improved_objective=improved_eval.total_cost,
                        improvement=feasible_eval.total_cost - improved_eval.total_cost,
                        elapsed_seconds=round(time.perf_counter() - started, 2),
                        message="Valid feasible and improved files already exist.",
                    )
                    rows.append(row)
                    write_master_results(master_csv, rows)
                    print("Already complete and valid; skipping.")
                    continue
            except Exception as exc:  # rerun corrupted/incompatible outputs
                print(f"Existing outputs could not be reused: {exc}")

        instance_out.mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable,
            str(root / "run_all_gurobi.py"),
            str(instance_path),
            "--out-dir",
            str(instance_out),
            "--milp-time-limit",
            str(args.milp_time_limit),
            "--mip-gap",
            str(args.mip_gap),
            "--threads",
            str(args.threads),
            "--mip-focus",
            str(args.mip_focus),
            "--sa-iterations",
            str(args.sa_iterations),
            "--seed",
            str(args.seed + index),
        ]
        if args.sa_time_limit is not None:
            command.extend(["--sa-time-limit", str(args.sa_time_limit)])

        return_code = run_command(command, root)
        elapsed = round(time.perf_counter() - started, 2)

        if return_code != 0:
            row.update(
                status="FAILED",
                elapsed_seconds=elapsed,
                message=f"Pipeline returned exit code {return_code}",
            )
            rows.append(row)
            write_master_results(master_csv, rows)
            print(f"{stem} failed; see its console/log files.")
            if args.stop_on_error:
                return return_code
            continue

        try:
            feasible_eval = evaluate_saved(instance_path, feasible_path)
            improved_eval = evaluate_saved(instance_path, improved_path)
            if not feasible_eval.feasible or not improved_eval.feasible:
                raise RuntimeError("One or both saved outputs failed feasibility validation.")
            if improved_eval.total_cost > feasible_eval.total_cost:
                raise RuntimeError("Improved solution is worse than the saved MILP solution.")

            row.update(
                status="COMPLETE",
                milp_feasible=True,
                milp_objective=feasible_eval.total_cost,
                improved_feasible=True,
                improved_objective=improved_eval.total_cost,
                improvement=feasible_eval.total_cost - improved_eval.total_cost,
                elapsed_seconds=elapsed,
                message="Both files saved and validated.",
            )
            print(
                f"{stem}: MILP={feasible_eval.total_cost}, "
                f"improved={improved_eval.total_cost}, "
                f"gain={feasible_eval.total_cost - improved_eval.total_cost}"
            )
        except Exception as exc:
            row.update(
                status="VALIDATION_FAILED",
                elapsed_seconds=elapsed,
                message=str(exc),
            )
            print(f"Final validation failed for {stem}: {exc}")
            if args.stop_on_error:
                rows.append(row)
                write_master_results(master_csv, rows)
                return 3

        rows.append(row)
        write_master_results(master_csv, rows)

    complete = sum(row["status"] in {"COMPLETE", "SKIPPED_VALID"} for row in rows)
    failures = len(rows) - complete
    print("\n" + "=" * 72)
    print("BATCH FINISHED")
    print("=" * 72)
    print(f"Completed/valid: {complete}")
    print(f"Missing/failed:  {failures}")
    print(f"Summary CSV:     {master_csv}")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
