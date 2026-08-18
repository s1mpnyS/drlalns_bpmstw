"""Solve the paper's BPM mixed-integer model with IBM CPLEX."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping, Sequence

from docplex.mp.model import Model

from data.instance import Instance
from data.loader import load_instance_from_excel


@dataclass(frozen=True)
class MIPSolveResult:
    """Store one CPLEX solve result and its decoded batch schedule."""

    instance: str
    status: str
    objective: float | None
    best_bound: float | None
    mip_gap: float | None
    node_count: int | None
    runtime_s: float
    backend: str
    message: str
    schedule: list[dict[str, object]]

    @property
    def has_solution(self) -> bool:
        """Return whether CPLEX produced a feasible incumbent schedule."""
        return self.objective is not None and bool(self.schedule)


@dataclass(frozen=True)
class _ModelVariables:
    x: dict[tuple[int, int, int], object]
    y: dict[tuple[int, int, int], object]
    start: dict[tuple[int, int], object]
    finish: dict[tuple[int, int], object]
    cmax: object


class PaperMIPSolver:
    """Build and solve constraints (2)-(12) using DOcplex and IBM CPLEX."""

    def __init__(
        self,
        instance: Instance,
        max_batches: int | None = None,
        cplex_executable: str | Path | None = None,
    ) -> None:
        """Initialize an exact batch-slot formulation for one BPM instance."""
        self.instance = instance
        self.n_batches = max_batches or instance.n_lots
        self.cplex_executable = _resolve_cplex_executable(cplex_executable)
        if self.n_batches < 1:
            raise ValueError("max_batches must be positive")
        self._validate_instance()

    def solve(
        self,
        time_limit: float = 3600.0,
        mip_gap: float = 0.0,
        threads: int = 0,
        solver_log: bool = False,
    ) -> MIPSolveResult:
        """Solve with the CPLEX Python API or the local CPLEX executable fallback."""
        model, variables = self._build_model()
        start_time = time.perf_counter()
        if importlib.util.find_spec("cplex") is not None:
            model.parameters.timelimit = float(time_limit)
            model.parameters.mip.tolerances.mipgap = float(mip_gap)
            model.parameters.threads = int(threads)
            result = self._solve_python_api(model, variables, solver_log)
        else:
            result = self._solve_command_line(model, variables, time_limit, mip_gap, threads, solver_log)
        runtime = time.perf_counter() - start_time
        schedule = self._decode_schedule(variables, result["values"])
        objective = _optional_float(result["objective"])
        status = str(result["status"])
        best_bound = _optional_float(result["best_bound"])
        relative_gap = _optional_float(result["mip_gap"])
        if status == "optimal" and objective is not None:
            best_bound = objective if best_bound is None else best_bound
            relative_gap = 0.0 if relative_gap is None else relative_gap
        if schedule:
            self._validate_schedule(schedule, objective)
        return MIPSolveResult(
            instance=self.instance.name,
            status=status,
            objective=objective,
            best_bound=best_bound,
            mip_gap=relative_gap,
            node_count=_optional_int(result["node_count"]),
            runtime_s=runtime,
            backend=str(result["backend"]),
            message=str(result["message"]),
            schedule=schedule,
        )

    def _validate_instance(self) -> None:
        minimum_slots = math.ceil(self.instance.n_lots / max(self.instance.n_machines, 1))
        if self.n_batches < minimum_slots:
            raise ValueError("max_batches is too small to guarantee an exact formulation")
        processing_by_recipe: dict[int, float] = {}
        for lot in self.instance.lots:
            previous = processing_by_recipe.setdefault(lot.recipe, lot.processing_time)
            if not math.isclose(previous, lot.processing_time, abs_tol=1e-9):
                raise ValueError(f"Recipe {lot.recipe} has inconsistent processing times")
            if lot.size > self.instance.get_capacity(lot.recipe) + 1e-9:
                raise ValueError(f"Lot {lot.idx} exceeds recipe {lot.recipe} capacity")

    def _build_model(self) -> tuple[Model, _ModelVariables]:
        instance = self.instance
        machines = range(instance.n_machines)
        batches = range(self.n_batches)
        lots = range(instance.n_lots)
        recipes = range(instance.n_recipes)

        latest_finish = max(
            (lot.deadline + lot.processing_time for lot in instance.lots),
            default=1.0,
        )
        horizon = max(float(latest_finish), 1.0)
        earliest_deadline = min((lot.deadline for lot in instance.lots), default=0.0)
        big_m = horizon + max(0.0, -float(earliest_deadline))

        model = Model(name=_safe_name(instance.name))
        x_keys = [(machine, batch, lot) for machine in machines for batch in batches for lot in lots]
        y_keys = [
            (machine, batch, recipe)
            for machine in machines
            for batch in batches
            for recipe in recipes
        ]
        slot_keys = [(machine, batch) for machine in machines for batch in batches]
        x = model.binary_var_dict(x_keys, name="x")
        y = model.binary_var_dict(y_keys, name="y")
        start = model.continuous_var_dict(slot_keys, lb=0.0, ub=horizon, name="S")
        finish = model.continuous_var_dict(slot_keys, lb=0.0, ub=horizon, name="F")
        cmax = model.continuous_var(lb=0.0, ub=horizon, name="Cmax")
        variables = _ModelVariables(x=x, y=y, start=start, finish=finish, cmax=cmax)

        model.minimize(cmax)

        # (2) Every lot is assigned to exactly one batch on one machine.
        for lot in lots:
            model.add_constraint(
                model.sum(x[machine, batch, lot] for machine in machines for batch in batches) == 1
            )

        lots_by_recipe = {
            recipe: [lot for lot in lots if instance.lots[lot].recipe == recipe]
            for recipe in recipes
        }
        processing_by_recipe = {
            recipe: instance.lots[recipe_lots[0]].processing_time
            for recipe, recipe_lots in lots_by_recipe.items()
            if recipe_lots
        }

        for machine in machines:
            for batch in batches:
                # (3)-(5) Recipe activation and recipe-dependent capacity.
                for recipe in recipes:
                    recipe_lots = lots_by_recipe[recipe]
                    assigned_count = model.sum(x[machine, batch, lot] for lot in recipe_lots)
                    model.add_constraint(assigned_count <= instance.n_lots * y[machine, batch, recipe])
                    model.add_constraint(assigned_count >= y[machine, batch, recipe])
                    model.add_constraint(
                        model.sum(
                            instance.lots[lot].size * x[machine, batch, lot]
                            for lot in recipe_lots
                        )
                        <= instance.get_capacity(recipe) * y[machine, batch, recipe]
                    )

                # (6) A batch uses at most one recipe.
                used = model.sum(y[machine, batch, recipe] for recipe in recipes)
                model.add_constraint(used <= 1)

                # (7)-(9) Start windows and processing duration.
                for lot, lot_data in enumerate(instance.lots):
                    assignment = x[machine, batch, lot]
                    model.add_constraint(start[machine, batch] >= lot_data.release_time * assignment)
                    model.add_constraint(
                        start[machine, batch]
                        <= lot_data.deadline + big_m * (1 - assignment)
                    )
                    model.add_constraint(
                        finish[machine, batch] - start[machine, batch]
                        >= lot_data.processing_time * assignment
                    )
                    # Redundant strengthening of paper constraints (3)-(6).
                    model.add_constraint(assignment <= y[machine, batch, lot_data.recipe])

                # Stronger equivalent duration bound for the active recipe.
                model.add_constraint(
                    finish[machine, batch] - start[machine, batch]
                    >= model.sum(
                        processing_by_recipe.get(recipe, 0.0) * y[machine, batch, recipe]
                        for recipe in recipes
                    )
                )

                # (12) Makespan dominates every batch finish time.
                model.add_constraint(finish[machine, batch] <= cmax)

            for batch in range(self.n_batches - 1):
                # (10)-(11) Consecutive slots cannot overlap.
                model.add_constraint(finish[machine, batch] <= start[machine, batch + 1])
                model.add_constraint(
                    start[machine, batch + 1]
                    <= finish[machine, batch]
                    + big_m * model.sum(x[machine, batch + 1, lot] for lot in lots)
                )

                # Valid symmetry break: used slots precede empty slots.
                model.add_constraint(
                    model.sum(y[machine, batch + 1, recipe] for recipe in recipes)
                    <= model.sum(y[machine, batch, recipe] for recipe in recipes)
                )

        # Identical machines can be ordered by their number of used slots.
        for machine in range(instance.n_machines - 1):
            model.add_constraint(
                model.sum(y[machine + 1, batch, recipe] for batch in batches for recipe in recipes)
                <= model.sum(y[machine, batch, recipe] for batch in batches for recipe in recipes)
            )

        return model, variables

    def _solve_python_api(
        self,
        model: Model,
        variables: _ModelVariables,
        solver_log: bool,
    ) -> dict[str, object]:
        solution = model.solve(log_output=solver_log)
        details = model.solve_details
        if solution is None:
            return {
                "status": _normalize_status(details.status),
                "objective": None,
                "best_bound": getattr(details, "best_bound", None),
                "mip_gap": getattr(details, "mip_relative_gap", None),
                "node_count": getattr(details, "nb_nodes_processed", None),
                "values": {},
                "backend": "cplex_python_api",
                "message": details.status,
            }
        all_variables = _all_variables(variables)
        return {
            "status": _normalize_status(details.status),
            "objective": solution.objective_value,
            "best_bound": getattr(details, "best_bound", None),
            "mip_gap": getattr(details, "mip_relative_gap", None),
            "node_count": getattr(details, "nb_nodes_processed", None),
            "values": {variable.name: solution.get_value(variable) for variable in all_variables},
            "backend": "cplex_python_api",
            "message": details.status,
        }

    def _solve_command_line(
        self,
        model: Model,
        variables: _ModelVariables,
        time_limit: float,
        mip_gap: float,
        threads: int,
        solver_log: bool,
    ) -> dict[str, object]:
        if self.cplex_executable is None:
            raise RuntimeError(
                "CPLEX Python API is unavailable and cplex.exe was not found. "
                "Use the Python 3.10 kernel bundled with CPLEX Studio or pass --cplex-executable."
            )
        with tempfile.TemporaryDirectory(prefix="bpm_cplex_") as temp_dir:
            model_path = Path(temp_dir) / "model.lp"
            solution_path = Path(temp_dir) / "solution.sol"
            model.export_as_lp(str(model_path))
            commands = [
                f'read "{model_path}"',
                f"set timelimit {float(time_limit)}",
                f"set mip tolerances mipgap {float(mip_gap)}",
                f"set threads {int(threads)}",
                "optimize",
                f'write "{solution_path}"',
                "quit",
            ]
            completed = subprocess.run(
                [str(self.cplex_executable), "-c", *commands],
                check=False,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                cwd=temp_dir,
            )
            output = "\n".join(part for part in (completed.stdout, completed.stderr) if part)
            if solver_log:
                print(output, flush=True)
            if not solution_path.exists():
                raise RuntimeError(f"CPLEX did not write a solution file:\n{output[-4000:]}")
            parsed = _parse_cplex_solution(solution_path)
            parsed["backend"] = "cplex_command_line"
            parsed["message"] = parsed.get("raw_status", output[-1000:])
            expected_names = {variable.name for variable in _all_variables(variables)}
            parsed["values"] = {
                name: value
                for name, value in dict(parsed["values"]).items()
                if name in expected_names
            }
            return parsed

    def _decode_schedule(
        self,
        variables: _ModelVariables,
        values: Mapping[str, float],
    ) -> list[dict[str, object]]:
        schedule: list[dict[str, object]] = []
        for machine in range(self.instance.n_machines):
            for batch in range(self.n_batches):
                assigned = [
                    lot
                    for lot in range(self.instance.n_lots)
                    if values.get(variables.x[machine, batch, lot].name, 0.0) > 0.5
                ]
                if not assigned:
                    continue
                recipe = self.instance.lots[assigned[0]].recipe
                schedule.append(
                    {
                        "machine": machine,
                        "batch_slot": batch,
                        "recipe": recipe,
                        "lot_indices": [self.instance.lots[lot].idx for lot in assigned],
                        "total_size": sum(self.instance.lots[lot].size for lot in assigned),
                        "capacity": self.instance.get_capacity(recipe),
                        "start_time": values[variables.start[machine, batch].name],
                        "finish_time": values[variables.finish[machine, batch].name],
                    }
                )
        return schedule

    def _validate_schedule(self, schedule: list[dict[str, object]], objective: float | None) -> None:
        tolerance = 1e-5
        assigned_lots: list[int] = []
        by_machine: dict[int, list[dict[str, object]]] = {}
        lots_by_id = {lot.idx: lot for lot in self.instance.lots}
        for batch in schedule:
            machine = int(batch["machine"])
            by_machine.setdefault(machine, []).append(batch)
            lot_ids = [int(value) for value in batch["lot_indices"]]
            assigned_lots.extend(lot_ids)
            lots = [lots_by_id[lot_id] for lot_id in lot_ids]
            if len({lot.recipe for lot in lots}) != 1:
                raise RuntimeError("CPLEX returned a mixed-recipe batch")
            if sum(lot.size for lot in lots) > float(batch["capacity"]) + tolerance:
                raise RuntimeError("CPLEX returned an over-capacity batch")
            start = float(batch["start_time"])
            finish = float(batch["finish_time"])
            for lot in lots:
                if start < lot.release_time - tolerance or start > lot.deadline + tolerance:
                    raise RuntimeError(f"CPLEX returned a time-window violation for lot {lot.idx}")
                if finish - start < lot.processing_time - tolerance:
                    raise RuntimeError(f"CPLEX returned insufficient processing time for lot {lot.idx}")

        if sorted(assigned_lots) != sorted(lot.idx for lot in self.instance.lots):
            raise RuntimeError("CPLEX schedule does not assign every lot exactly once")
        for batches in by_machine.values():
            batches.sort(key=lambda batch: int(batch["batch_slot"]))
            for previous, current in zip(batches, batches[1:]):
                if float(previous["finish_time"]) > float(current["start_time"]) + tolerance:
                    raise RuntimeError("CPLEX returned overlapping batches")
        if objective is not None:
            max_finish = max(float(batch["finish_time"]) for batch in schedule)
            if objective + tolerance < max_finish:
                raise RuntimeError("CPLEX objective is smaller than the decoded makespan")


def solve_files(
    files: Sequence[str | Path],
    output_path: str | Path,
    time_limit: float = 3600.0,
    mip_gap: float = 0.0,
    threads: int = 0,
    solver_log: bool = False,
    cplex_executable: str | Path | None = None,
    n_machines: int | None = None,
    write_schedules: bool = True,
) -> list[MIPSolveResult]:
    """Solve Excel instances and persist incremental CSV and optional schedules."""
    summary_path = Path(output_path)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    schedule_dir = summary_path.parent / f"{summary_path.stem}_schedules"
    if write_schedules:
        schedule_dir.mkdir(parents=True, exist_ok=True)
    results: list[MIPSolveResult] = []
    for number, file in enumerate(files, start=1):
        source = Path(file)
        print(f"[mip] instance={number}/{len(files)} file={source}", flush=True)
        instance = load_instance_from_excel(source, n_machines=n_machines)
        result = PaperMIPSolver(instance, cplex_executable=cplex_executable).solve(
            time_limit,
            mip_gap,
            threads,
            solver_log,
        )
        results.append(result)
        _write_summary(results, summary_path)
        if write_schedules:
            _write_schedule(result, source, schedule_dir)
        print(
            f"[mip] status={result.status} cmax={result.objective} bound={result.best_bound} "
            f"gap={result.mip_gap} runtime_s={result.runtime_s:.3f} backend={result.backend}",
            flush=True,
        )
    return results


def parse_args() -> argparse.Namespace:
    """Parse CPLEX exact-solver command-line arguments."""
    parser = argparse.ArgumentParser(description="Solve BPM benchmark instances with IBM CPLEX")
    parser.add_argument("files", nargs="+", help="Excel instance paths or folders")
    parser.add_argument("--time-limit", type=float, default=3600.0, help="Seconds per instance")
    parser.add_argument("--mip-gap", type=float, default=0.0, help="Relative optimality gap target")
    parser.add_argument("--threads", type=int, default=0, help="CPLEX threads; 0 lets CPLEX decide")
    parser.add_argument("--output-path", default="test_results/mip_results.csv")
    parser.add_argument("--cplex-executable", default=None)
    parser.add_argument("--machines", type=int, default=None, help="Override/inject machine count")
    parser.add_argument("--solver-log", action="store_true")
    parser.add_argument("--csv-only", action="store_true", help="Do not write per-instance JSON schedules")
    return parser.parse_args()


def main() -> None:
    """Solve requested files and print a compact CPLEX summary."""
    args = parse_args()
    results = solve_files(
        _expand_excel_inputs(args.files),
        args.output_path,
        time_limit=args.time_limit,
        mip_gap=args.mip_gap,
        threads=args.threads,
        solver_log=args.solver_log,
        cplex_executable=args.cplex_executable,
        n_machines=args.machines,
        write_schedules=not args.csv_only,
    )
    print("Instance | Status | Cmax | Bound | Gap | Runtime(s) | Backend")
    for result in results:
        print(
            f"{result.instance} | {result.status} | {result.objective} | {result.best_bound} | "
            f"{result.mip_gap} | {result.runtime_s:.3f} | {result.backend}"
        )


def _expand_excel_inputs(inputs: Sequence[str | Path]) -> list[Path]:
    """Expand input files and folders into naturally sorted Excel paths."""
    files: list[Path] = []
    for value in inputs:
        path = Path(value)
        if path.is_dir():
            files.extend(path.glob("*.xlsx"))
        elif path.is_file():
            files.append(path)
        else:
            raise FileNotFoundError(f"Excel input does not exist: {path}")
    if not files:
        raise ValueError("No .xlsx files found in the requested inputs")
    return sorted(
        files,
        key=lambda path: re.sub(
            r"\d+",
            lambda match: f"{int(match.group()):020d}",
            str(path).casefold(),
        ),
    )


def _all_variables(variables: _ModelVariables) -> list[object]:
    return [
        *variables.x.values(),
        *variables.y.values(),
        *variables.start.values(),
        *variables.finish.values(),
        variables.cmax,
    ]


def _resolve_cplex_executable(explicit: str | Path | None) -> Path | None:
    candidates: list[str | Path | None] = [explicit, shutil.which("cplex")]
    studio_binaries = os.environ.get("CPLEX_STUDIO_BINARIES")
    if studio_binaries:
        candidates.append(Path(studio_binaries) / "cplex.exe")
    candidates.extend(
        [
            Path(r"D:\Cplex\cplex\bin\x64_win64\cplex.exe"),
            Path(r"C:\Program Files\IBM\ILOG\CPLEX_Studio2211\cplex\bin\x64_win64\cplex.exe"),
        ]
    )
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return Path(candidate)
    return None


def _parse_cplex_solution(path: Path) -> dict[str, object]:
    root = ET.parse(path).getroot()
    header = root.find("header")
    if header is None:
        raise RuntimeError(f"Invalid CPLEX solution file: {path}")
    raw_status = header.attrib.get("solutionStatusString", "unknown")
    values = {
        variable.attrib["name"]: float(variable.attrib["value"])
        for variable in root.findall("./variables/variable")
    }
    return {
        "status": _normalize_status(raw_status),
        "raw_status": raw_status,
        "objective": header.attrib.get("objectiveValue"),
        "best_bound": header.attrib.get("bestObjective"),
        "mip_gap": header.attrib.get("MIPRelativeGap"),
        "node_count": header.attrib.get("MIPNodes"),
        "values": values,
    }


def _normalize_status(status: object) -> str:
    text = str(status).casefold()
    if "optimal" in text:
        return "optimal"
    if "time limit" in text or "node limit" in text or "abort" in text:
        return "limit_reached"
    if "infeasible" in text:
        return "infeasible"
    if "unbounded" in text:
        return "unbounded"
    return str(status)


def _write_summary(results: Sequence[MIPSolveResult], path: Path) -> None:
    fields = [field for field in asdict(results[0]) if field != "schedule"]
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for result in results:
            row = asdict(result)
            row.pop("schedule")
            writer.writerow(row)


def _write_schedule(result: MIPSolveResult, source: Path, schedule_dir: Path) -> None:
    path = schedule_dir / f"{_safe_name(source.stem)}.json"
    payload = {**asdict(result), "source_file": str(source.resolve())}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_")


def _optional_float(value: object) -> float | None:
    if value is None or value == "":
        return None
    converted = float(value)
    if not math.isfinite(converted):
        return None
    nearest_integer = round(converted)
    return float(nearest_integer) if math.isclose(converted, nearest_integer, abs_tol=1e-6) else converted


def _optional_int(value: object) -> int | None:
    if value is None or value == "":
        return None
    converted = float(value)
    return int(converted) if math.isfinite(converted) else None


if __name__ == "__main__":
    main()
