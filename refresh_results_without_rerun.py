"""Rebuild result tables from existing files without rerunning optimization.

The script reads saved solutions, validation metadata, and instance JSON files.
It adds feasibility, objective, runtime, and instance-size information to the
CSV tables.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

from ihtc_core import Instance, evaluate, load_solution


FIELDS = [
    "instance",
    "status",
    # Instance size
    "days",
    "patients_total",
    "mandatory_patients",
    "optional_patients",
    "occupants",
    "rooms",
    "total_beds",
    "nurses",
    "surgeons",
    "operating_theaters",
    "instance_file_kb",
    # MILP result
    "milp_feasible",
    "milp_hard_violations",
    "milp_objective",
    "milp_runtime_seconds",
    # SA result
    "improved_feasible",
    "improved_hard_violations",
    "improved_objective",
    "sa_runtime_seconds",
    # Runtime summary
    "milp_plus_sa_runtime_seconds",
    "validation_runtime_seconds",
    "pipeline_runtime_seconds",
    "runtime_source",
    # Solution comparison
    "improvement",
    "improvement_percent",
    "milp_solution_file",
    "improved_solution_file",
    "message",
]


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        with path.open("r", encoding="utf-8") as file:
            value = json.load(file)
        return value if isinstance(value, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def backup(path: Path) -> None:
    if not path.exists():
        return
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    target = path.with_name(f"{path.stem}_backup_{stamp}{path.suffix}")
    shutil.copy2(path, target)
    print(f"Backup: {target}")


def read_previous_rows(path: Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        return {}
    try:
        with path.open("r", newline="", encoding="utf-8-sig") as file:
            return {
                row.get("instance", ""): row
                for row in csv.DictReader(file)
                if row.get("instance")
            }
    except (OSError, csv.Error):
        return {}


def instance_metrics(path: Path) -> dict[str, Any]:
    data = load_json(path)
    patients = data.get("patients", []) or []
    rooms = data.get("rooms", []) or []
    mandatory = sum(bool(patient.get("mandatory", False)) for patient in patients)
    return {
        "days": int(data.get("days", 0) or 0),
        "patients_total": len(patients),
        "mandatory_patients": mandatory,
        "optional_patients": len(patients) - mandatory,
        "occupants": len(data.get("occupants", []) or []),
        "rooms": len(rooms),
        "total_beds": sum(int(room.get("capacity", 0) or 0) for room in rooms),
        "nurses": len(data.get("nurses", []) or []),
        "surgeons": len(data.get("surgeons", []) or []),
        "operating_theaters": len(data.get("operating_theaters", []) or []),
        "instance_file_kb": round(path.stat().st_size / 1024.0, 2),
    }


def hard_violation_count(evaluation: Any) -> int:
    hard = getattr(evaluation, "hard", {})
    return int(sum(hard.values())) if isinstance(hard, dict) else 0


def as_number(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def read_runtime_data(instance_out: Path, stem: str, previous: dict[str, str]) -> dict[str, Any]:
    """Read available runtime values from current and older metadata files."""
    run_metadata = load_json(instance_out / f"{stem}_run_metadata.json")
    milp_metadata = load_json(instance_out / f"{stem}_feasible_gurobi.validation.json")
    sa_metadata = load_json(instance_out / f"{stem}_improved_gurobi_sa.validation.json")

    milp = as_number(run_metadata.get("milp_runtime_seconds"))
    sa = as_number(run_metadata.get("sa_runtime_seconds"))
    validation = as_number(run_metadata.get("validation_runtime_seconds"))
    pipeline = as_number(run_metadata.get("total_runtime_seconds"))
    sources: list[str] = []

    if milp is not None or sa is not None or pipeline is not None:
        sources.append("run_metadata")

    if milp is None:
        milp = as_number(milp_metadata.get("runtime_seconds"))
        if milp is not None:
            sources.append("MILP validation metadata")

    if sa is None:
        sa = as_number(sa_metadata.get("runtime_seconds"))
        if sa is not None:
            sources.append("SA validation metadata")

    combined = None
    if milp is not None and sa is not None:
        combined = round(milp + sa, 2)
    elif milp is not None:
        combined = round(milp, 2)
    elif sa is not None:
        combined = round(sa, 2)

    # Use an older measured pipeline time when metadata is unavailable.
    if pipeline is None:
        pipeline = as_number(previous.get("total_runtime_seconds"))
    if pipeline is None:
        pipeline = as_number(previous.get("elapsed_seconds"))
    if pipeline is not None:
        sources.append("previous results table")

    if not sources:
        source = "not available from existing files"
    else:
        source = "; ".join(dict.fromkeys(sources))
        if pipeline is None and combined is not None:
            source += " (MILP+SA only; validation/overhead excluded)"

    return {
        "milp_runtime_seconds": round(milp, 2) if milp is not None else "",
        "sa_runtime_seconds": round(sa, 2) if sa is not None else "",
        "milp_plus_sa_runtime_seconds": combined if combined is not None else "",
        "validation_runtime_seconds": round(validation, 2) if validation is not None else "",
        "pipeline_runtime_seconds": round(pipeline, 2) if pipeline is not None else "",
        "runtime_source": source,
    }


def evaluate_file(instance: Instance, path: Path):
    if not path.exists():
        return None, f"Missing: {path.name}"
    try:
        solution = load_solution(instance, path)
        return evaluate(instance, solution), ""
    except Exception as exc:  # keep table generation alive for other instances
        return None, f"{path.name}: {exc}"


def make_row(
    instance_path: Path,
    instance_out: Path,
    previous: dict[str, str],
) -> dict[str, Any]:
    stem = instance_path.stem
    row: dict[str, Any] = {field: "" for field in FIELDS}
    row["instance"] = stem

    feasible_path = instance_out / f"{stem}_feasible_gurobi.json"
    improved_path = instance_out / f"{stem}_improved_gurobi_sa.json"
    row["milp_solution_file"] = str(feasible_path)
    row["improved_solution_file"] = str(improved_path)

    if not instance_path.exists():
        row["status"] = "MISSING_INSTANCE"
        row["message"] = f"Missing instance file: {instance_path}"
        return row

    try:
        row.update(instance_metrics(instance_path))
    except Exception as exc:
        row["message"] = f"Instance metrics error: {exc}"

    row.update(read_runtime_data(instance_out, stem, previous))

    try:
        instance = Instance.load(instance_path)
    except Exception as exc:
        row["status"] = "INSTANCE_READ_ERROR"
        row["message"] = f"Instance read error: {exc}"
        return row

    feasible_eval, feasible_error = evaluate_file(instance, feasible_path)
    improved_eval, improved_error = evaluate_file(instance, improved_path)

    if feasible_eval is not None:
        row["milp_feasible"] = bool(feasible_eval.feasible)
        row["milp_hard_violations"] = hard_violation_count(feasible_eval)
        row["milp_objective"] = feasible_eval.total_cost

    if improved_eval is not None:
        row["improved_feasible"] = bool(improved_eval.feasible)
        row["improved_hard_violations"] = hard_violation_count(improved_eval)
        row["improved_objective"] = improved_eval.total_cost

    feasible_ok = feasible_eval is not None and feasible_eval.feasible
    improved_ok = improved_eval is not None and improved_eval.feasible

    if feasible_ok and improved_ok:
        improvement = feasible_eval.total_cost - improved_eval.total_cost
        row["improvement"] = improvement
        row["improvement_percent"] = (
            round(100.0 * improvement / feasible_eval.total_cost, 2)
            if feasible_eval.total_cost
            else 0.0
        )
        old_status = previous.get("status", "")
        row["status"] = "SKIPPED_VALID" if old_status == "SKIPPED_VALID" else "COMPLETE"
        row["message"] = "Existing feasible and improved files validated; no rerun performed."
    elif feasible_ok:
        row["status"] = "FEASIBLE_ONLY"
        row["message"] = improved_error or "Only the MILP file is feasible."
    elif improved_ok:
        row["status"] = "IMPROVED_ONLY"
        row["message"] = feasible_error or "Only the improved file is feasible."
    else:
        row["status"] = previous.get("status") or "FAILED"
        errors = [value for value in (feasible_error, improved_error) if value]
        row["message"] = "; ".join(errors) or previous.get("message", "No feasible saved outputs.")

    return row


def write_table(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instance-dir", type=Path, default=Path("."))
    parser.add_argument("--out-dir", type=Path, default=Path("results_gurobi"))
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--end", type=int, default=30)
    parser.add_argument("--no-backup", action="store_true")
    args = parser.parse_args()

    if args.start < 1 or args.end < args.start:
        parser.error("Require 1 <= --start <= --end")

    instance_dir = args.instance_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    all_results = out_dir / "all_results.csv"
    results = out_dir / "results.csv"
    previous_rows = read_previous_rows(all_results if all_results.exists() else results)

    if not args.no_backup:
        backup(all_results)
        backup(results)

    rows: list[dict[str, Any]] = []
    recovered_milp = 0
    recovered_sa = 0
    for index in range(args.start, args.end + 1):
        stem = f"i{index:02d}"
        row = make_row(
            instance_dir / f"{stem}.json",
            out_dir / stem,
            previous_rows.get(stem, {}),
        )
        rows.append(row)
        recovered_milp += row["milp_runtime_seconds"] not in (None, "")
        recovered_sa += row["sa_runtime_seconds"] not in (None, "")

    write_table(all_results, rows)
    write_table(results, rows)

    complete = sum(row["status"] in {"COMPLETE", "SKIPPED_VALID"} for row in rows)
    print("\nTABLE REFRESHED WITHOUT RERUNNING OPTIMIZATION")
    print(f"Valid/complete rows: {complete}/{len(rows)}")
    print(f"Recovered MILP runtimes: {recovered_milp}/{len(rows)}")
    print(f"Recovered SA runtimes:   {recovered_sa}/{len(rows)}")
    print(f"Written: {all_results}")
    print(f"Written: {results}")
    print("Close and reopen the CSV tab in PyCharm to see the updated columns.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
