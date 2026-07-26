"""Improve a feasible IHTC 2024 timetable with Simulated Annealing.

The search changes patient, operating-theater, and nurse assignments. Every
candidate is checked before acceptance, so hard feasibility is preserved. The
best solution found is saved separately from the MILP starting solution.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from ihtc_core import (
    Evaluation,
    Instance,
    Solution,
    evaluate,
    load_solution,
    occupied_room_keys,
    repair_nurse_coverage,
    save_solution,
    write_evaluation_log,
)


class SimulatedAnnealingImprover:
    def __init__(self, instance: Instance, seed: int = 42) -> None:
        self.instance = instance
        self.rng = random.Random(seed)
        self.options: Dict[str, List[Tuple[int, str, str]]] = {
            p["id"]: instance.valid_assignment_options(p) for p in instance.patients
        }
        self.optional_ids = [p["id"] for p in instance.patients if not p["mandatory"]]

    def _nurse_candidate(self, current: Solution) -> Optional[Solution]:
        occupied = list(occupied_room_keys(self.instance, current))
        if not occupied:
            return None
        key = self.rng.choice(occupied)
        day, shift, _ = key
        available = self.instance.available_nurses[(day, shift)]
        current_nurse = current.nurse_assignments.get(key)
        alternatives = [n for n in available if n != current_nurse]
        if not alternatives:
            return None
        candidate = current.clone()
        candidate.nurse_assignments[key] = self.rng.choice(alternatives)
        return candidate

    def _patient_candidate(self, current: Solution) -> Optional[Solution]:
        patient = self.rng.choice(self.instance.patients)
        pid = patient["id"]
        old = current.patient_assignments.get(pid)
        options = self.options[pid]
        if not options:
            return None

        candidate = current.clone()

        # Optional patients may be postponed; otherwise change one assignment detail.
        if not patient["mandatory"] and old is not None and self.rng.random() < 0.015:
            candidate.patient_assignments[pid] = None
        elif old is None:
            candidate.patient_assignments[pid] = self.rng.choice(options)
        else:
            old_day, old_room, old_ot = old
            mode = self.rng.random()
            if mode < 0.35:
                pool = [x for x in options if x[0] == old_day and x[2] == old_ot and x[1] != old_room]
            elif mode < 0.55:
                pool = [x for x in options if x[0] == old_day and x[1] == old_room and x[2] != old_ot]
            elif mode < 0.80:
                pool = [x for x in options if x[1] == old_room and x[2] == old_ot and x[0] != old_day]
            else:
                pool = [x for x in options if x != old]
            if not pool:
                pool = [x for x in options if x != old]
            if not pool:
                return None
            # Prefer nearby days because they are more likely to remain feasible.
            sample = self.rng.sample(pool, min(12, len(pool)))
            candidate.patient_assignments[pid] = min(
                sample,
                key=lambda x: abs(x[0] - old_day) + self.rng.random() * 2.0,
            )

        repair_nurse_coverage(self.instance, candidate)
        return candidate

    def _operating_theater_candidate(self, current: Solution) -> Optional[Solution]:
        scheduled = [
            p["id"] for p in self.instance.patients
            if current.patient_assignments.get(p["id"]) is not None
        ]
        if not scheduled or len(self.instance.ot_ids) < 2:
            return None
        pid = self.rng.choice(scheduled)
        old = current.patient_assignments[pid]
        assert old is not None
        day, room, ot = old
        alternatives = [x for x in self.options[pid] if x[0] == day and x[1] == room and x[2] != ot]
        if not alternatives:
            return None
        candidate = current.clone()
        candidate.patient_assignments[pid] = self.rng.choice(alternatives)
        return candidate

    def make_candidate(self, current: Solution) -> Optional[Solution]:
        draw = self.rng.random()
        if draw < 0.50:
            return self._nurse_candidate(current)
        if draw < 0.92:
            return self._patient_candidate(current)
        return self._operating_theater_candidate(current)

    def nurse_descent(self, solution: Solution, max_passes: int = 4) -> Tuple[Solution, Evaluation]:
        """Improve nurse assignments with a short first-improvement local search."""
        current = solution.clone()
        current_eval = evaluate(self.instance, current)
        for _ in range(max_passes):
            improved = False
            keys = list(occupied_room_keys(self.instance, current))
            self.rng.shuffle(keys)
            for key in keys:
                day, shift, _ = key
                old_nurse = current.nurse_assignments[key]
                best_nurse = old_nurse
                best_eval = current_eval
                candidates = list(self.instance.available_nurses[(day, shift)])
                self.rng.shuffle(candidates)
                for nid in candidates:
                    if nid == old_nurse:
                        continue
                    trial = current.clone()
                    trial.nurse_assignments[key] = nid
                    trial_eval = evaluate(self.instance, trial)
                    if trial_eval.feasible and trial_eval.total_cost < best_eval.total_cost:
                        best_nurse = nid
                        best_eval = trial_eval
                if best_nurse != old_nurse:
                    current.nurse_assignments[key] = best_nurse
                    current_eval = best_eval
                    improved = True
            if not improved:
                break
        return current, current_eval

    def run(
        self,
        initial: Solution,
        output_path: Path,
        iterations: int,
        start_temperature: float,
        end_temperature: float,
        progress_every: int,
        time_limit: Optional[float],
    ) -> Tuple[Solution, Evaluation, Dict[str, float]]:
        initial_eval = evaluate(self.instance, initial)
        if not initial_eval.feasible:
            raise ValueError("The input solution is infeasible. Run milp_feasible.py first.")

        current, current_eval = self.nurse_descent(initial)
        best = current.clone()
        best_eval = current_eval
        save_solution(self.instance, best, output_path)

        accepted = 0
        feasible_candidates = 0
        start = time.perf_counter()
        cooling = (end_temperature / start_temperature) ** (1.0 / max(1, iterations - 1))
        temperature = start_temperature

        for iteration in range(1, iterations + 1):
            if time_limit is not None and time.perf_counter() - start >= time_limit:
                break
            candidate = self.make_candidate(current)
            if candidate is None:
                temperature *= cooling
                continue
            candidate_eval = evaluate(self.instance, candidate)
            if not candidate_eval.feasible:
                temperature *= cooling
                continue
            feasible_candidates += 1
            delta = candidate_eval.total_cost - current_eval.total_cost
            if delta <= 0 or self.rng.random() < math.exp(-delta / max(temperature, 1e-12)):
                current = candidate
                current_eval = candidate_eval
                accepted += 1
                if current_eval.total_cost < best_eval.total_cost:
                    best = current.clone()
                    best_eval = current_eval
                    save_solution(self.instance, best, output_path)
            temperature *= cooling

            if progress_every > 0 and iteration % progress_every == 0:
                print(
                    f"iteration={iteration:,} current={current_eval.total_cost} "
                    f"best={best_eval.total_cost} temperature={temperature:.3f}"
                )

        runtime = time.perf_counter() - start
        # Keep the original solution when no better feasible result was found.
        if best_eval.total_cost > initial_eval.total_cost:
            best = initial.clone()
            best_eval = initial_eval
        save_solution(self.instance, best, output_path)
        stats = {
            "runtime_seconds": runtime,
            "accepted_moves": float(accepted),
            "feasible_candidates": float(feasible_candidates),
            "initial_objective": float(initial_eval.total_cost),
            "final_objective": float(best_eval.total_cost),
            "improvement": float(initial_eval.total_cost - best_eval.total_cost),
        }
        return best, best_eval, stats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("instance", type=Path, help="IHTC instance JSON")
    parser.add_argument("initial_solution", type=Path, help="Feasible solution generated by milp_feasible.py")
    parser.add_argument("output", type=Path, help="Improved solution JSON")
    parser.add_argument("--log", type=Path, default=None, help="Validation log path")
    parser.add_argument("--iterations", type=int, default=30000)
    parser.add_argument("--start-temperature", type=float, default=40.0)
    parser.add_argument("--end-temperature", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--progress-every", type=int, default=2000)
    parser.add_argument("--time-limit", type=float, default=None, help="Optional SA time limit in seconds")
    args = parser.parse_args()

    instance = Instance.load(args.instance)
    initial = load_solution(instance, args.initial_solution)
    improver = SimulatedAnnealingImprover(instance, seed=args.seed)
    best, best_eval, stats = improver.run(
        initial=initial,
        output_path=args.output,
        iterations=args.iterations,
        start_temperature=args.start_temperature,
        end_temperature=args.end_temperature,
        progress_every=args.progress_every,
        time_limit=args.time_limit,
    )
    log_path = args.log or args.output.with_suffix(".validation.txt")
    write_evaluation_log(instance, best, log_path)
    with open(log_path.with_suffix(".json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "instance": args.instance.name,
                "initial_solution": str(args.initial_solution),
                "improved_solution": str(args.output),
                "feasible": best_eval.feasible,
                "objective": best_eval.total_cost,
                "soft_raw": best_eval.soft_raw,
                **stats,
            },
            f,
            indent=2,
        )
        f.write("\n")

    print(f"Saved improved solution: {args.output}")
    print(f"Feasible: {best_eval.feasible}")
    print(f"Initial objective: {int(stats['initial_objective'])}")
    print(f"Improved objective: {best_eval.total_cost}")
    print(f"Improvement: {int(stats['improvement'])}")
    print(f"Runtime: {stats['runtime_seconds']:.2f} seconds")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
