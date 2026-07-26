# IHTC 2024 Code Guide

This folder contains the complete MILP + Simulated Annealing workflow. The code logic has not been changed; only file names, comments, and explanations were cleaned up.

## Files

### `ihtc_core.py`
Contains the shared data model, JSON input/output functions, feasibility checks, objective calculation, and nurse-coverage repair logic. All other scripts use this file.

### `milp_feasible_gurobi.py`
Builds the initial feasible timetable with Gurobi. It schedules mandatory patients, adds nurse coverage, validates the result, and saves the feasible solution.

### `improve_sa.py`
Uses Simulated Annealing to improve the feasible MILP solution. It changes patient, theater, and nurse assignments while rejecting every infeasible candidate.

### `validate_solution.py`
Checks one saved solution and prints all hard violations and soft costs. A return code of 0 means the solution is feasible.

### `run_all_gurobi.py`
Runs the full workflow for one instance: MILP, Simulated Annealing, validation, and comparison output.

### `run_all_instances_gurobi.py`
Runs the workflow for a range of instances such as `i01.json` to `i30.json`. It supports resume mode and skips completed valid instances.

### `refresh_results_without_rerun.py`
Rebuilds the final CSV result tables from existing solution and metadata files. It does not run Gurobi or Simulated Annealing again.

## Workflow

```text
Instance JSON
    -> Gurobi MILP feasible solution
    -> Simulated Annealing improved solution
    -> Validation
    -> Combined result tables
```

## Main commands

One instance:

```bash
python run_all_gurobi.py i01.json --out-dir results_gurobi/i01
```

All instances:

```bash
python run_all_instances_gurobi.py --instance-dir . --start 1 --end 30 --out-dir results_gurobi
```

Refresh tables without optimization:

```bash
python refresh_results_without_rerun.py --instance-dir . --out-dir results_gurobi --start 1 --end 30
```
