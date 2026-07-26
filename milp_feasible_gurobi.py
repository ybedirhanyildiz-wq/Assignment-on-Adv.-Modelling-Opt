"""Build a feasible starting timetable with a compact Gurobi MILP.

The model schedules mandatory patients by admission day, room, and operating
theater. Optional patients are left for the improvement stage. Nurse coverage
is added afterward, and the complete solution is validated before it is saved.
The solver stops after the first feasible incumbent to reduce runtime and memory.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

try:
    import gurobipy as gp
    from gurobipy import GRB
except ModuleNotFoundError as exc:  # pragma: no cover - user setup path
    raise SystemExit(
        "gurobipy is not installed in this PyCharm interpreter.\n"
        "Open the PyCharm Terminal and run:\n"
        "  python -m pip install gurobipy"
    ) from exc

from ihtc_core import (
    Instance,
    empty_solution,
    evaluate,
    rebuild_nurses_greedily,
    save_solution,
    write_evaluation_log,
)


AssignmentKey = Tuple[str, int, str, str]  # patient, day, room, operating theater


def build_model(
    instance: Instance,
    output_flag: bool = True,
    include_optional: bool = False,
) -> tuple[gp.Model, gp.tupledict]:
    model = gp.Model("IHTC2024_feasible")
    model.Params.OutputFlag = 1 if output_flag else 0
    model.ModelSense = GRB.MINIMIZE

    # Index variables once so the constraints can be built efficiently.
    patient_keys: Dict[str, List[AssignmentKey]] = defaultdict(list)
    room_day_keys: Dict[Tuple[str, int], List[AssignmentKey]] = defaultdict(list)
    room_day_gender_keys: Dict[Tuple[str, int, str], List[AssignmentKey]] = defaultdict(list)
    surgeon_day_keys: Dict[Tuple[str, int], List[AssignmentKey]] = defaultdict(list)
    ot_day_keys: Dict[Tuple[str, int], List[AssignmentKey]] = defaultdict(list)
    assignment_data: Dict[AssignmentKey, Tuple[int, int, bool]] = {}

    # Create variables only for valid day-room-theater combinations.
    all_keys: List[AssignmentKey] = []
    for patient in instance.patients:
        if not patient["mandatory"] and not include_optional:
            continue
        pid = patient["id"]
        duration = int(patient["surgery_duration"])
        release = int(patient["surgery_release_day"])
        for day, room_id, ot_id in instance.valid_assignment_options(patient):
            key = (pid, int(day), room_id, ot_id)
            all_keys.append(key)
            assignment_data[key] = (duration, release, bool(patient["mandatory"]))
            patient_keys[pid].append(key)

            for occupied_day in range(
                int(day),
                min(instance.days, int(day) + int(patient["length_of_stay"])),
            ):
                room_day_keys[(room_id, occupied_day)].append(key)
                room_day_gender_keys[(room_id, occupied_day, patient["gender"])].append(key)

            surgeon_id = patient["surgeon_id"]
            surgeon_day_keys[(surgeon_id, int(day))].append(key)
            ot_day_keys[(ot_id, int(day))].append(key)

    x = model.addVars(all_keys, vtype=GRB.BINARY, name="x")

    # Use admission delay as the construction objective.
    objective = gp.LinExpr()
    for key in all_keys:
        pid, day, _room_id, _ot_id = key
        _duration, release, mandatory = assignment_data[key]
        coefficient = instance.weights["patient_delay"] * (day - release)
        if not mandatory:
            # Scheduling an optional patient removes one unscheduled-patient penalty.
            coefficient -= instance.weights["unscheduled_optional"]
        objective += coefficient * x[key]

    # Schedule every mandatory patient once; optional patients are excluded by default.
    for patient in instance.patients:
        if not patient["mandatory"] and not include_optional:
            continue
        pid = patient["id"]
        keys = patient_keys[pid]
        if patient["mandatory"] and not keys:
            raise RuntimeError(
                f"Mandatory patient {pid} has no individually valid assignment option."
            )
        expression = gp.quicksum(x[key] for key in keys)
        if patient["mandatory"]:
            model.addConstr(expression == 1, name=f"mandatory[{pid}]")
        else:
            model.addConstr(expression <= 1, name=f"optional[{pid}]")

    # One binary variable selects the gender allowed in each room and day.
    genders = sorted({p["gender"] for p in instance.patients + instance.occupants})
    if len(genders) != 2:
        raise RuntimeError(
            f"This compact formulation expects exactly two genders, found {genders}."
        )
    gender_zero, gender_one = genders
    gender_room = model.addVars(
        [(room_id, day) for room_id in instance.room_ids for day in range(instance.days)],
        vtype=GRB.BINARY,
        name=f"room_gender_{gender_zero}",
    )

    for room_id in instance.room_ids:
        capacity = int(instance.room_by_id[room_id]["capacity"])
        for day in range(instance.days):
            fixed_people = instance.fixed_occupants_by_room_day[(room_id, day)]
            fixed_genders = {
                instance.occupant_by_id[occupant_id]["gender"]
                for occupant_id in fixed_people
            }
            if len(fixed_genders) > 1:
                raise RuntimeError(
                    f"Input occupants already mix genders in room {room_id} on day {day}."
                )
            if gender_zero in fixed_genders:
                model.addConstr(
                    gender_room[room_id, day] == 1,
                    name=f"fixed_gender_zero[{room_id},{day}]",
                )
            elif gender_one in fixed_genders:
                model.addConstr(
                    gender_room[room_id, day] == 0,
                    name=f"fixed_gender_one[{room_id},{day}]",
                )

            # The first gender can use the room only when z = 1.
            model.addConstr(
                gp.quicksum(
                    x[key]
                    for key in room_day_gender_keys[(room_id, day, gender_zero)]
                )
                <= capacity * gender_room[room_id, day],
                name=f"gender_zero_link[{room_id},{day}]",
            )
            # The second gender can use the room only when z = 0.
            model.addConstr(
                gp.quicksum(
                    x[key]
                    for key in room_day_gender_keys[(room_id, day, gender_one)]
                )
                <= capacity * (1 - gender_room[room_id, day]),
                name=f"gender_one_link[{room_id},{day}]",
            )

    # Respect room capacity, including existing occupants.
    for room in instance.rooms:
        room_id = room["id"]
        capacity = int(room["capacity"])
        for day in range(instance.days):
            fixed = len(instance.fixed_occupants_by_room_day[(room_id, day)])
            model.addConstr(
                gp.quicksum(x[key] for key in room_day_keys[(room_id, day)])
                <= capacity - fixed,
                name=f"room_capacity[{room_id},{day}]",
            )

    # Limit each surgeon's total surgery time per day.
    for surgeon in instance.surgeons:
        surgeon_id = surgeon["id"]
        for day in range(instance.days):
            model.addConstr(
                gp.quicksum(
                    assignment_data[key][0] * x[key]
                    for key in surgeon_day_keys[(surgeon_id, day)]
                )
                <= int(surgeon["max_surgery_time"][day]),
                name=f"surgeon_capacity[{surgeon_id},{day}]",
            )

    # Limit daily operating-theater time; SA later handles the soft opening cost.
    for ot in instance.operating_theaters:
        ot_id = ot["id"]
        for day in range(instance.days):
            keys = ot_day_keys[(ot_id, day)]
            model.addConstr(
                gp.quicksum(assignment_data[key][0] * x[key] for key in keys)
                <= int(ot["availability"][day]),
                name=f"ot_capacity[{ot_id},{day}]",
            )
    model.setObjective(objective, GRB.MINIMIZE)
    model.update()
    return model, x


def solve_instance(
    instance_path: Path,
    output_path: Path,
    log_path: Path,
    time_limit: float,
    mip_gap: float,
    threads: int,
    seed: int,
    mip_focus: int,
    output_flag: bool,
    write_lp: Path | None,
    include_optional: bool,
) -> int:
    instance = Instance.load(instance_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    model: gp.Model | None = None
    x: gp.tupledict | None = None
    start = time.perf_counter()
    checkpoint: dict[str, object] = {
        "saved": False,
        "selected": 0,
        "objective": None,
        "source": "",
    }

    def save_values(
        assignment_keys: List[AssignmentKey],
        values: List[float],
        source: str,
    ) -> bool:
        """Convert one incumbent into a validated solution and save it safely."""
        solution = empty_solution(instance)
        selected = 0
        for key, value in zip(assignment_keys, values):
            if value > 0.5:
                pid, day, room_id, ot_id = key
                solution.patient_assignments[pid] = (int(day), room_id, ot_id)
                selected += 1

        rebuild_nurses_greedily(instance, solution)
        evaluation = evaluate(instance, solution)
        if not evaluation.feasible:
            print(
                f"Incumbent from {source} failed internal validation; not saved.",
                file=sys.stderr,
            )
            return False

        save_solution(instance, solution, output_path)
        write_evaluation_log(instance, solution, log_path)
        checkpoint.update(
            saved=True,
            selected=selected,
            objective=evaluation.total_cost,
            source=source,
        )
        print(
            f"Checkpointed feasible incumbent from {source}: {output_path}",
            flush=True,
        )
        print(f"Hard violations: 0; objective: {evaluation.total_cost}", flush=True)
        return True

    try:
        model, x = build_model(
            instance,
            output_flag=output_flag,
            include_optional=include_optional,
        )
        assignment_keys = list(x.keys())
        assignment_vars = [x[key] for key in assignment_keys]

        model.Params.TimeLimit = float(time_limit)
        model.Params.MIPGap = float(mip_gap)
        model.Params.Threads = int(threads)
        model.Params.Seed = int(seed)
        model.Params.MIPFocus = int(mip_focus)

        # The construction stage needs only the first feasible timetable.
        model.Params.SolutionLimit = 1

        # Conservative settings reduce memory use on the largest instances.
        model.Params.Presolve = 0
        model.Params.Aggregate = 0
        model.Params.AggFill = 0
        model.Params.PreSparsify = 1
        model.Params.Method = 1
        model.Params.NodeMethod = 1
        model.Params.Heuristics = 1.0
        model.Params.NoRelHeurTime = min(120.0, max(10.0, float(time_limit) * 0.35))
        model.Params.NodefileStart = 0.25
        node_dir = output_path.parent / "gurobi_nodefiles"
        node_dir.mkdir(parents=True, exist_ok=True)
        model.Params.NodefileDir = str(node_dir)

        if write_lp is not None:
            write_lp.parent.mkdir(parents=True, exist_ok=True)
            model.write(str(write_lp))

        print(f"Gurobi variables: {model.NumVars:,}")
        print(f"Gurobi constraints: {model.NumConstrs:,}")

        def incumbent_callback(cb_model: gp.Model, where: int) -> None:
            if where != GRB.Callback.MIPSOL or bool(checkpoint["saved"]):
                return
            try:
                values = list(cb_model.cbGetSolution(assignment_vars))
                if save_values(assignment_keys, values, "MIPSOL callback"):
                    # Stop after the feasible JSON has been written safely.
                    cb_model.terminate()
            except Exception as callback_error:  # never crash the solver callback
                print(
                    f"Warning: incumbent checkpoint callback failed: {callback_error}",
                    file=sys.stderr,
                    flush=True,
                )

        model.optimize(incumbent_callback)
        runtime = time.perf_counter() - start

    except gp.GurobiError as exc:
        runtime = time.perf_counter() - start
        print(f"Gurobi error {exc.errno}: {exc}", file=sys.stderr)

        # Continue when a feasible checkpoint was saved before the solver error.
        if bool(checkpoint["saved"]) and output_path.exists():
            print(
                "Gurobi terminated with an error after a feasible incumbent "
                "had already been checkpointed. Continuing with the saved file.",
                flush=True,
            )
            return 0

        # Try one final incumbent recovery before reporting failure.
        if model is not None and x is not None:
            try:
                if model.SolCount > 0:
                    keys = list(x.keys())
                    values = [x[key].X for key in keys]
                    if save_values(keys, values, "post-error recovery"):
                        print("Recovered and saved the incumbent after Gurobi error.")
                        return 0
            except Exception as recovery_error:
                print(
                    f"Could not recover incumbent after Gurobi error: {recovery_error}",
                    file=sys.stderr,
                )

        if "too large" in str(exc).lower() or exc.errno == 10010:
            print(
                "This instance needs a full academic/commercial Gurobi license; "
                "the size-limited license is not sufficient.",
                file=sys.stderr,
            )
        return 2

    assert model is not None and x is not None

    # An interrupted status is expected when the callback stops after one solution.
    if bool(checkpoint["saved"]) and output_path.exists():
        print(f"Saved feasible Gurobi solution: {output_path}")
        print("Hard violations: 0")
        print(f"Validator objective: {checkpoint['objective']}")
        print(f"Gurobi status: {model.Status}")
        print(f"Runtime: {runtime:.2f} seconds")
        return 0

    if model.SolCount <= 0:
        print(
            f"Gurobi found no feasible incumbent. Status={model.Status}. "
            "Increase --time-limit or inspect the model log.",
            file=sys.stderr,
        )
        return 3

    assignment_keys = list(x.keys())
    values = [x[key].X for key in assignment_keys]
    if not save_values(assignment_keys, values, "final Gurobi incumbent"):
        return 4

    status_names = {
        GRB.OPTIMAL: "OPTIMAL",
        GRB.TIME_LIMIT: "TIME_LIMIT",
        GRB.INTERRUPTED: "INTERRUPTED",
        GRB.SUBOPTIMAL: "SUBOPTIMAL",
        GRB.SOLUTION_LIMIT: "SOLUTION_LIMIT",
        GRB.MEM_LIMIT: "MEM_LIMIT",
    }
    metadata = {
        "instance": instance_path.name,
        "solution": str(output_path),
        "solver": "Gurobi",
        "construction_mode": "all_patients" if include_optional else "mandatory_only",
        "gurobi_version": ".".join(map(str, gp.gurobi.version())),
        "runtime_seconds": runtime,
        "solver_status": int(model.Status),
        "solver_status_name": status_names.get(model.Status, str(model.Status)),
        "solution_count": int(model.SolCount),
        "checkpoint_source": checkpoint["source"],
        "scheduled_patients": int(checkpoint["selected"]),
        "total_patients": len(instance.patients),
        "feasible": True,
        "validator_equivalent_objective": checkpoint["objective"],
    }
    metadata_path = log_path.with_suffix(".json")
    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)
        file.write("\n")

    print(f"Saved feasible Gurobi solution: {output_path}")
    print("Hard violations: 0")
    print(f"Validator objective: {checkpoint['objective']}")
    print(f"Gurobi status: {metadata['solver_status_name']}")
    print(f"Runtime: {runtime:.2f} seconds")
    return 0

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("instance", type=Path, help="IHTC instance JSON")
    parser.add_argument("output", type=Path, help="Output feasible solution JSON")
    parser.add_argument("--log", type=Path, default=None, help="Validation log path")
    parser.add_argument("--time-limit", type=float, default=300.0)
    parser.add_argument("--mip-gap", type=float, default=0.05)
    parser.add_argument("--threads", type=int, default=0, help="0 lets Gurobi choose")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--mip-focus",
        type=int,
        choices=(0, 1, 2, 3),
        default=1,
        help="1 prioritizes finding feasible incumbents",
    )
    parser.add_argument("--quiet", action="store_true", help="Hide Gurobi log")
    parser.add_argument("--write-lp", type=Path, default=None, help="Optional LP model file")
    parser.add_argument(
        "--include-optional",
        action="store_true",
        help=(
            "Also include optional patients in the MILP. Not recommended for "
            "large instances; by default only mandatory patients are modeled."
        ),
    )
    args = parser.parse_args()

    log_path = args.log or args.output.with_suffix(".validation.txt")
    return solve_instance(
        instance_path=args.instance,
        output_path=args.output,
        log_path=log_path,
        time_limit=args.time_limit,
        mip_gap=args.mip_gap,
        threads=args.threads,
        seed=args.seed,
        mip_focus=args.mip_focus,
        output_flag=not args.quiet,
        write_lp=args.write_lp,
        include_optional=args.include_optional,
    )


if __name__ == "__main__":
    raise SystemExit(main())
