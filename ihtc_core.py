"""Core data, validation, scoring, and JSON tools for IHTC 2024.

This module is shared by the MILP, Simulated Annealing, and reporting scripts.
It reads instances and solutions, checks feasibility, calculates the weighted
objective, and repairs nurse coverage after assignment changes.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Optional, Sequence, Set, Tuple
import copy
import json
import math


PatientAssignment = Optional[Tuple[int, str, str]]  # (admission_day, room_id, operating_theater_id)
NurseKey = Tuple[int, str, str]  # (day, shift_name, room_id)


@dataclass
class Solution:
    patient_assignments: Dict[str, PatientAssignment]
    nurse_assignments: Dict[NurseKey, str]

    def clone(self) -> "Solution":
        return Solution(dict(self.patient_assignments), dict(self.nurse_assignments))


@dataclass
class Evaluation:
    hard: Dict[str, int]
    soft_raw: Dict[str, int]
    soft_weighted: Dict[str, int]
    total_cost: int

    @property
    def feasible(self) -> bool:
        return sum(self.hard.values()) == 0


class Instance:
    def __init__(self, data: Mapping[str, Any]):
        self.data = dict(data)
        self.days: int = int(data["days"])
        self.shift_types: List[str] = list(data["shift_types"])
        self.age_groups: List[str] = list(data["age_groups"])
        self.age_index = {name: i for i, name in enumerate(self.age_groups)}
        self.weights: Dict[str, int] = {k: int(v) for k, v in data["weights"].items()}

        self.patients: List[Dict[str, Any]] = [dict(x) for x in data["patients"]]
        self.occupants: List[Dict[str, Any]] = [dict(x) for x in data["occupants"]]
        self.rooms: List[Dict[str, Any]] = [dict(x) for x in data["rooms"]]
        self.nurses: List[Dict[str, Any]] = [dict(x) for x in data["nurses"]]
        self.surgeons: List[Dict[str, Any]] = [dict(x) for x in data["surgeons"]]
        self.operating_theaters: List[Dict[str, Any]] = [dict(x) for x in data["operating_theaters"]]

        self.patient_by_id = {x["id"]: x for x in self.patients}
        self.occupant_by_id = {x["id"]: x for x in self.occupants}
        self.room_by_id = {x["id"]: x for x in self.rooms}
        self.nurse_by_id = {x["id"]: x for x in self.nurses}
        self.surgeon_by_id = {x["id"]: x for x in self.surgeons}
        self.ot_by_id = {x["id"]: x for x in self.operating_theaters}

        self.room_ids = [x["id"] for x in self.rooms]
        self.nurse_ids = [x["id"] for x in self.nurses]
        self.ot_ids = [x["id"] for x in self.operating_theaters]

        self.nurse_work: Dict[Tuple[str, int, str], int] = {}
        self.available_nurses: Dict[Tuple[int, str], List[str]] = {
            (d, sh): [] for d in range(self.days) for sh in self.shift_types
        }
        for nurse in self.nurses:
            nid = nurse["id"]
            for ws in nurse["working_shifts"]:
                key = (nid, int(ws["day"]), ws["shift"])
                self.nurse_work[key] = int(ws["max_load"])
                self.available_nurses[(int(ws["day"]), ws["shift"])].append(nid)

        self.fixed_occupants_by_room_day: Dict[Tuple[str, int], List[str]] = {
            (r, d): [] for r in self.room_ids for d in range(self.days)
        }
        for occ in self.occupants:
            for d in range(min(self.days, int(occ["length_of_stay"]))):
                self.fixed_occupants_by_room_day[(occ["room_id"], d)].append(occ["id"])

    @classmethod
    def load(cls, path: str | Path) -> "Instance":
        with open(path, "r", encoding="utf-8") as f:
            return cls(json.load(f))

    def feasible_days(self, patient: Mapping[str, Any]) -> range:
        release = int(patient["surgery_release_day"])
        last = int(patient["surgery_due_day"]) if patient["mandatory"] else self.days - 1
        last = min(last, self.days - 1)
        return range(release, last + 1)

    def compatible_rooms(self, patient: Mapping[str, Any]) -> List[str]:
        bad = set(patient.get("incompatible_room_ids") or [])
        return [rid for rid in self.room_ids if rid not in bad]

    def valid_assignment_options(self, patient: Mapping[str, Any]) -> List[Tuple[int, str, str]]:
        """Return valid day-room-theater options before shared capacities are checked."""
        options: List[Tuple[int, str, str]] = []
        surgeon = self.surgeon_by_id[patient["surgeon_id"]]
        duration = int(patient["surgery_duration"])
        for day in self.feasible_days(patient):
            if int(surgeon["max_surgery_time"][day]) < duration:
                continue
            for ot in self.operating_theaters:
                if int(ot["availability"][day]) < duration:
                    continue
                for room_id in self.compatible_rooms(patient):
                    options.append((day, room_id, ot["id"]))
        return options


def empty_solution(instance: Instance) -> Solution:
    return Solution({p["id"]: None for p in instance.patients}, {})


def load_solution(instance: Instance, path: str | Path) -> Solution:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    sol = empty_solution(instance)
    for row in data.get("patients", []):
        pid = row["id"]
        value = row.get("admission_day", "none")
        if value == "none" or value is None:
            sol.patient_assignments[pid] = None
        else:
            sol.patient_assignments[pid] = (
                int(value),
                row["room"],
                row["operating_theater"],
            )

    for nurse_row in data.get("nurses", []):
        nid = nurse_row["id"]
        for assignment in nurse_row.get("assignments", []):
            day = int(assignment["day"])
            shift = assignment["shift"]
            for room_id in assignment.get("rooms", []):
                sol.nurse_assignments[(day, shift, room_id)] = nid
    return sol


def solution_to_json(instance: Instance, solution: Solution) -> Dict[str, Any]:
    patients: List[Dict[str, Any]] = []
    for patient in instance.patients:
        pid = patient["id"]
        assignment = solution.patient_assignments.get(pid)
        if assignment is None:
            patients.append({"id": pid, "admission_day": "none"})
        else:
            day, room_id, ot_id = assignment
            patients.append(
                {
                    "id": pid,
                    "admission_day": int(day),
                    "room": room_id,
                    "operating_theater": ot_id,
                }
            )

    grouped: Dict[str, Dict[Tuple[int, str], List[str]]] = {
        nid: {} for nid in instance.nurse_ids
    }
    for (day, shift, room_id), nid in sorted(solution.nurse_assignments.items()):
        grouped[nid].setdefault((day, shift), []).append(room_id)

    nurses: List[Dict[str, Any]] = []
    shift_pos = {s: i for i, s in enumerate(instance.shift_types)}
    for nid in instance.nurse_ids:
        assignments = []
        for (day, shift), room_ids in sorted(
            grouped[nid].items(), key=lambda x: (x[0][0], shift_pos[x[0][1]])
        ):
            assignments.append(
                {
                    "day": int(day),
                    "shift": shift,
                    "rooms": sorted(set(room_ids)),
                }
            )
        nurses.append({"id": nid, "assignments": assignments})

    return {"patients": patients, "nurses": nurses}


def save_solution(instance: Instance, solution: Solution, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(solution_to_json(instance, solution), f, indent=2)
        f.write("\n")


def _presence(instance: Instance, solution: Solution):
    """Build the occupancy and surgery data used during evaluation."""
    room_day_people: Dict[Tuple[str, int], List[Tuple[str, bool]]] = {
        (r, d): [] for r in instance.room_ids for d in range(instance.days)
    }
    for occ in instance.occupants:
        for d in range(min(instance.days, int(occ["length_of_stay"]))):
            room_day_people[(occ["room_id"], d)].append((occ["id"], True))

    surgeon_day_duration: Dict[Tuple[str, int], int] = {}
    ot_day_duration: Dict[Tuple[str, int], int] = {}
    ot_day_patients: Dict[Tuple[str, int], List[str]] = {}
    surgeon_day_ots: Dict[Tuple[str, int], Set[str]] = {}

    for patient in instance.patients:
        pid = patient["id"]
        assignment = solution.patient_assignments.get(pid)
        if assignment is None:
            continue
        day, room_id, ot_id = assignment
        los = int(patient["length_of_stay"])
        for d in range(max(0, day), min(instance.days, day + los)):
            if room_id in instance.room_by_id:
                room_day_people[(room_id, d)].append((pid, False))
        surgeon_id = patient["surgeon_id"]
        duration = int(patient["surgery_duration"])
        surgeon_day_duration[(surgeon_id, day)] = surgeon_day_duration.get((surgeon_id, day), 0) + duration
        ot_day_duration[(ot_id, day)] = ot_day_duration.get((ot_id, day), 0) + duration
        ot_day_patients.setdefault((ot_id, day), []).append(pid)
        surgeon_day_ots.setdefault((surgeon_id, day), set()).add(ot_id)

    return room_day_people, surgeon_day_duration, ot_day_duration, ot_day_patients, surgeon_day_ots


def _person_data(instance: Instance, person_id: str, is_occupant: bool) -> Mapping[str, Any]:
    return instance.occupant_by_id[person_id] if is_occupant else instance.patient_by_id[person_id]


def _relative_shift_index(
    instance: Instance,
    solution: Solution,
    person_id: str,
    is_occupant: bool,
    day: int,
    shift: str,
) -> int:
    shift_i = instance.shift_types.index(shift)
    if is_occupant:
        return day * len(instance.shift_types) + shift_i
    assignment = solution.patient_assignments[person_id]
    assert assignment is not None
    admission_day = assignment[0]
    return (day - admission_day) * len(instance.shift_types) + shift_i


def evaluate(instance: Instance, solution: Solution) -> Evaluation:
    room_day_people, surgeon_day_duration, ot_day_duration, ot_day_patients, surgeon_day_ots = _presence(instance, solution)

    hard = {
        "RoomGenderMix": 0,
        "PatientRoomCompatibility": 0,
        "SurgeonOvertime": 0,
        "OperatingTheaterOvertime": 0,
        "MandatoryUnscheduledPatients": 0,
        "AdmissionDay": 0,
        "RoomCapacity": 0,
        "NursePresence": 0,
        "UncoveredRoom": 0,
    }

    # Check each patient's admission and assignment.
    for patient in instance.patients:
        pid = patient["id"]
        assignment = solution.patient_assignments.get(pid)
        if assignment is None:
            if bool(patient["mandatory"]):
                hard["MandatoryUnscheduledPatients"] += 1
            continue
        day, room_id, ot_id = assignment
        release = int(patient["surgery_release_day"])
        last = int(patient["surgery_due_day"]) if patient["mandatory"] else instance.days - 1
        if day < release or day > last:
            hard["AdmissionDay"] += 1
        if room_id not in instance.room_by_id or room_id in set(patient.get("incompatible_room_ids") or []):
            hard["PatientRoomCompatibility"] += 1
        if ot_id not in instance.ot_by_id:
            hard["OperatingTheaterOvertime"] += int(patient["surgery_duration"])

    # Check room capacity and gender compatibility.
    for room in instance.rooms:
        rid = room["id"]
        cap = int(room["capacity"])
        for day in range(instance.days):
            people = room_day_people[(rid, day)]
            hard["RoomCapacity"] += max(0, len(people) - cap)
            count_a = sum(_person_data(instance, pid, occ)["gender"] == "A" for pid, occ in people)
            count_b = sum(_person_data(instance, pid, occ)["gender"] == "B" for pid, occ in people)
            hard["RoomGenderMix"] += min(count_a, count_b)

    # Check surgeon and operating-theater capacity.
    for surgeon in instance.surgeons:
        sid = surgeon["id"]
        for day in range(instance.days):
            load = surgeon_day_duration.get((sid, day), 0)
            cap = int(surgeon["max_surgery_time"][day])
            hard["SurgeonOvertime"] += max(0, load - cap)
    for ot in instance.operating_theaters:
        tid = ot["id"]
        for day in range(instance.days):
            load = ot_day_duration.get((tid, day), 0)
            cap = int(ot["availability"][day])
            hard["OperatingTheaterOvertime"] += max(0, load - cap)

    # Check that every occupied room has an on-duty nurse.
    for key, nid in solution.nurse_assignments.items():
        day, shift, room_id = key
        if (
            nid not in instance.nurse_by_id
            or room_id not in instance.room_by_id
            or shift not in instance.shift_types
            or not (0 <= day < instance.days)
            or (nid, day, shift) not in instance.nurse_work
        ):
            hard["NursePresence"] += 1
    for room_id in instance.room_ids:
        for day in range(instance.days):
            if not room_day_people[(room_id, day)]:
                continue
            for shift in instance.shift_types:
                key = (day, shift, room_id)
                nid = solution.nurse_assignments.get(key)
                if nid is None:
                    hard["UncoveredRoom"] += 1
                elif (nid, day, shift) not in instance.nurse_work:
                    # The invalid nurse assignment was already counted above.
                    pass

    soft_raw = {
        "room_mixed_age": 0,
        "room_nurse_skill": 0,
        "continuity_of_care": 0,
        "nurse_eccessive_workload": 0,
        "open_operating_theater": 0,
        "surgeon_transfer": 0,
        "patient_delay": 0,
        "unscheduled_optional": 0,
    }

    # S1: age-group mixing in each occupied room.
    for room_id in instance.room_ids:
        for day in range(instance.days):
            people = room_day_people[(room_id, day)]
            if people:
                ages = [instance.age_index[_person_data(instance, pid, occ)["age_group"]] for pid, occ in people]
                soft_raw["room_mixed_age"] += max(ages) - min(ages)

    # S2 and S4: nurse skill shortage and workload.
    nurse_shift_load: Dict[Tuple[str, int, str], int] = {}
    caregivers: Dict[Tuple[str, bool], Set[str]] = {}
    for room_id in instance.room_ids:
        for day in range(instance.days):
            people = room_day_people[(room_id, day)]
            if not people:
                continue
            for shift in instance.shift_types:
                nid = solution.nurse_assignments.get((day, shift, room_id))
                if nid is None or nid not in instance.nurse_by_id:
                    continue
                nurse = instance.nurse_by_id[nid]
                skill = int(nurse["skill_level"])
                room_load = 0
                for pid, is_occ in people:
                    pdata = _person_data(instance, pid, is_occ)
                    idx = _relative_shift_index(instance, solution, pid, is_occ, day, shift)
                    if idx < 0 or idx >= len(pdata["workload_produced"]):
                        continue
                    req = int(pdata["skill_level_required"][idx])
                    room_load += int(pdata["workload_produced"][idx])
                    soft_raw["room_nurse_skill"] += max(0, req - skill)
                    caregivers.setdefault((pid, is_occ), set()).add(nid)
                nurse_shift_load[(nid, day, shift)] = nurse_shift_load.get((nid, day, shift), 0) + room_load

    # S3: number of different nurses seen by each person.
    for occ in instance.occupants:
        soft_raw["continuity_of_care"] += len(caregivers.get((occ["id"], True), set()))
    for patient in instance.patients:
        if solution.patient_assignments.get(patient["id"]) is not None:
            soft_raw["continuity_of_care"] += len(caregivers.get((patient["id"], False), set()))

    # S4: workload above each nurse's shift limit.
    for nurse in instance.nurses:
        nid = nurse["id"]
        for ws in nurse["working_shifts"]:
            day, shift = int(ws["day"]), ws["shift"]
            load = nurse_shift_load.get((nid, day, shift), 0)
            soft_raw["nurse_eccessive_workload"] += max(0, load - int(ws["max_load"]))

    # S5-S8: theater use, surgeon transfers, delay, and optional patients.
    soft_raw["open_operating_theater"] = sum(1 for patients in ot_day_patients.values() if patients)
    for ots in surgeon_day_ots.values():
        soft_raw["surgeon_transfer"] += max(0, len(ots) - 1)
    for patient in instance.patients:
        assignment = solution.patient_assignments.get(patient["id"])
        if assignment is None:
            if not patient["mandatory"]:
                soft_raw["unscheduled_optional"] += 1
        else:
            soft_raw["patient_delay"] += max(0, assignment[0] - int(patient["surgery_release_day"]))

    soft_weighted = {k: soft_raw[k] * int(instance.weights[k]) for k in soft_raw}
    return Evaluation(hard, soft_raw, soft_weighted, sum(soft_weighted.values()))


def occupied_room_keys(instance: Instance, solution: Solution) -> Set[NurseKey]:
    room_day_people, *_ = _presence(instance, solution)
    keys: Set[NurseKey] = set()
    for room_id in instance.room_ids:
        for day in range(instance.days):
            if room_day_people[(room_id, day)]:
                for shift in instance.shift_types:
                    keys.add((day, shift, room_id))
    return keys


def repair_nurse_coverage(instance: Instance, solution: Solution) -> None:
    """Repair nurse coverage while keeping useful existing assignments.

    Missing assignments are filled with the nurse that adds the smallest weighted
    skill, workload, and continuity cost.
    """
    room_day_people, *_ = _presence(instance, solution)
    required = occupied_room_keys(instance, solution)

    # Remove assignments that are no longer valid or needed.
    solution.nurse_assignments = {
        key: nid
        for key, nid in solution.nurse_assignments.items()
        if key in required and (nid, key[0], key[1]) in instance.nurse_work
    }

    # Recalculate loads and caregiver history for the kept assignments.
    current_load: Dict[Tuple[str, int, str], int] = {}
    caregivers: Dict[Tuple[str, bool], Set[str]] = {}
    for (day, shift, room_id), nid in solution.nurse_assignments.items():
        load = 0
        for pid, is_occ in room_day_people[(room_id, day)]:
            pdata = _person_data(instance, pid, is_occ)
            idx = _relative_shift_index(instance, solution, pid, is_occ, day, shift)
            if 0 <= idx < len(pdata["workload_produced"]):
                load += int(pdata["workload_produced"][idx])
                caregivers.setdefault((pid, is_occ), set()).add(nid)
        current_load[(nid, day, shift)] = current_load.get((nid, day, shift), 0) + load

    # Cover heavier rooms first within each day and shift.
    for day in range(instance.days):
        for shift in instance.shift_types:
            missing = [key for key in required if key[0] == day and key[1] == shift and key not in solution.nurse_assignments]
            def room_work(key: NurseKey) -> int:
                total = 0
                for pid, is_occ in room_day_people[(key[2], day)]:
                    pdata = _person_data(instance, pid, is_occ)
                    idx = _relative_shift_index(instance, solution, pid, is_occ, day, shift)
                    if 0 <= idx < len(pdata["workload_produced"]):
                        total += int(pdata["workload_produced"][idx])
                return total
            missing.sort(key=room_work, reverse=True)

            available = instance.available_nurses[(day, shift)]
            if missing and not available:
                raise RuntimeError(f"No nurse works on day {day}, shift {shift}; H8 cannot be satisfied.")

            for key in missing:
                room_id = key[2]
                people = room_day_people[(room_id, day)]
                best_nurse = None
                best_delta = math.inf
                best_load = 0
                for nid in available:
                    nurse = instance.nurse_by_id[nid]
                    skill = int(nurse["skill_level"])
                    room_load = 0
                    skill_penalty = 0
                    continuity_delta = 0
                    for pid, is_occ in people:
                        pdata = _person_data(instance, pid, is_occ)
                        idx = _relative_shift_index(instance, solution, pid, is_occ, day, shift)
                        if not (0 <= idx < len(pdata["workload_produced"])):
                            continue
                        room_load += int(pdata["workload_produced"][idx])
                        skill_penalty += max(0, int(pdata["skill_level_required"][idx]) - skill)
                        if nid not in caregivers.get((pid, is_occ), set()):
                            continuity_delta += 1
                    old_load = current_load.get((nid, day, shift), 0)
                    max_load = instance.nurse_work[(nid, day, shift)]
                    overload_delta = max(0, old_load + room_load - max_load) - max(0, old_load - max_load)
                    delta = (
                        instance.weights["room_nurse_skill"] * skill_penalty
                        + instance.weights["nurse_eccessive_workload"] * overload_delta
                        + instance.weights["continuity_of_care"] * continuity_delta
                    )
                    if delta < best_delta:
                        best_delta = delta
                        best_nurse = nid
                        best_load = room_load
                assert best_nurse is not None
                solution.nurse_assignments[key] = best_nurse
                current_load[(best_nurse, day, shift)] = current_load.get((best_nurse, day, shift), 0) + best_load
                for pid, is_occ in people:
                    caregivers.setdefault((pid, is_occ), set()).add(best_nurse)


def rebuild_nurses_greedily(instance: Instance, solution: Solution) -> None:
    solution.nurse_assignments = {}
    repair_nurse_coverage(instance, solution)


def format_evaluation(evaluation: Evaluation, instance: Instance | None = None) -> str:
    lines = ["VIOLATIONS:"]
    for name, value in evaluation.hard.items():
        lines.append(f"{name:.<32}{value:>8}")
    lines.append(f"{'Total violations':.<32}{sum(evaluation.hard.values()):>8}")
    lines.append("")
    lines.append("COSTS (weight x raw):")
    for name, raw in evaluation.soft_raw.items():
        weighted = evaluation.soft_weighted[name]
        weight = instance.weights[name] if instance is not None else (0 if raw == 0 else weighted // raw)
        lines.append(f"{name:.<32}{weighted:>8} ({weight} x {raw})")
    lines.append(f"Total cost = {evaluation.total_cost}")
    return "\n".join(lines)


def instance_weight_label(name: str, raw: int, weighted: int) -> str:
    # Recover the displayed weight directly from the raw and weighted values.
    weight = 0 if raw == 0 else weighted // raw
    return f"{weight} x {raw}"


def write_evaluation_log(instance: Instance, solution: Solution, path: str | Path) -> Evaluation:
    evaluation = evaluate(instance, solution)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(format_evaluation(evaluation, instance))
        f.write("\n")
    return evaluation
