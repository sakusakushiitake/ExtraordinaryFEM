"""Server-free, sequential experiments using the existing isolated solver worker."""

import time
import uuid
from pathlib import Path

from pydantic import Field, JsonValue

from .config import Model, Strict
from .jobs import TERMINAL, Jobs, read_json
from .project import VERSION, Project
from .refinement import Refinement
from .result import numerically_acceptable
from .worker import write_json


class BudgetExhausted(RuntimeError):
    """No worker may be started within the remaining experiment budget."""


class Budget(Strict):
    max_jobs: int = Field(default=8, ge=1, le=256)
    timeout_s: int = Field(default=1800, ge=1)
    memory_mb: int = Field(default=8192, ge=1)
    max_nodes: int = Field(default=120000, ge=100, le=500000)


class Case(Strict):
    changes: dict[str, JsonValue] = Field(default_factory=dict)
    reason: str = ""
    refine_levels: int | None = Field(default=None, ge=2, le=9)
    retry_iterations: int | None = Field(default=None, ge=2, le=3000)


class Plan(Strict):
    model: str | Model = Field(description="Template name or complete model object")
    budget: Budget = Field(default_factory=Budget)
    cases: list[Case] = Field(min_length=1, max_length=256)


def _prepare(base, case, budget):
    project = Project(base).set_parameters(**case.changes)
    if project.model.mesh.max_nodes > budget.max_nodes:
        project.set_parameters(max_nodes=budget.max_nodes)
    validation = project.validate()
    if case.retry_iterations is not None:
        if case.refine_levels or case.retry_iterations <= project.model.parameters.max_iterations:
            raise ValueError("retry_iterations must increase max_iterations for a single solve")
        Project(project.model).set_parameters(max_iterations=case.retry_iterations).validate()
    if case.refine_levels:
        study = Refinement(model=project.model, levels=case.refine_levels)
        spec = {"kind": "refinement", "study": study.model_dump(mode="json")}
    else:
        spec = {"kind": "solve", "model": project.model.model_dump(mode="json")}
    return spec, validation


class Experiment:
    """Use with a context manager. Each run starts from the same base model."""

    def __init__(self, model: str | Model, *, budget=None, root="runs/agent"):
        self.base = (Project.from_template(model) if isinstance(model, str) else Project(model)).model
        self.budget = Budget.model_validate({} if budget is None else budget).model_copy()
        self.path = Path(root).resolve() / uuid.uuid4().hex
        self.cases = []
        self.attempts = []
        self.jobs = None

    def __enter__(self):
        self.path.mkdir(parents=True)
        self.jobs = Jobs(self.path, timeout=self.budget.timeout_s, memory_mb=self.budget.memory_mb)
        self.deadline = time.monotonic() + self.budget.timeout_s
        return self

    def __exit__(self, *exc):
        self.jobs.close()
        self.jobs = None

    def _attempt(self, spec, validation, retry):
        remaining = self.deadline - time.monotonic()
        if remaining <= 0 or len(self.attempts) >= self.budget.max_jobs:
            raise BudgetExhausted("Experiment budget exhausted")
        key = self.jobs.submit(spec, timeout=remaining)
        folder = self.jobs.directory(key)
        row = {
            "case": len(self.cases) - 1,
            "retry": retry,
            "id": key,
            "validation": validation,
            "directory": str(folder),
            "state": "submitted",
        }
        self.attempts.append(row)
        self._save()
        try:
            while True:
                info = self.jobs.status(key)
                if info["state"] in TERMINAL:
                    break
                time.sleep(0.1)
        except BaseException:
            self.jobs.cancel(key)
            raise
        row.update(
            {k: info[k] for k in ("state", "elapsed", "peak_rss_bytes", "exit_code", "error") if k in info}
        )
        if info["state"] == "completed":
            summary = read_json(folder / "summary.json")
            row.update(
                {
                    k: summary[k]
                    for k in (
                        "convergence",
                        "assessment",
                        "warnings",
                        "mesh",
                        "power_balance",
                        "stats",
                        "wafer",
                    )
                }
            )
            if summary.get("electron_energy"):
                row["electron_energy"] = summary["electron_energy"]
            if (summary.get("metadata") or {}).get("ar_n2_kinetics"):
                row["ar_n2_kinetics"] = summary["metadata"]["ar_n2_kinetics"]
            row["result"] = str(folder / "result.h5")
            row["ok"] = bool(
                numerically_acceptable(summary["assessment"])
                and (spec["kind"] != "refinement" or summary["assessment"]["verification"]["mesh"] == "passed")
            )
        else:
            row["ok"] = False
        self._save()
        return row

    def _save(self):
        write_json(self.path / "history.json", {"version": VERSION, "attempts": self.attempts})

    def run(self, case: Case | dict):
        if self.jobs is None:
            raise RuntimeError("Use 'with Experiment(...) as experiment:'")
        case = Case.model_validate(case)
        return self._run(case, *_prepare(self.base, case, self.budget))

    def _run(self, case, spec, validation):
        if len(self.attempts) >= self.budget.max_jobs or time.monotonic() >= self.deadline:
            raise BudgetExhausted("Experiment budget exhausted")
        self.cases.append(case)
        plan = Plan(model=self.base, budget=self.budget, cases=self.cases)
        write_json(self.path / "plan.json", plan.model_dump(mode="json"))
        row = self._attempt(spec, validation, False)
        if (
            case.retry_iterations
            and row["state"] == "completed"
            and not row["convergence"]["converged"]
            and len(self.attempts) < self.budget.max_jobs
            and time.monotonic() < self.deadline
        ):
            retry = Case(changes=case.changes | {"max_iterations": case.retry_iterations})
            try:
                row = self._attempt(*_prepare(self.base, retry, self.budget), True)
            except BudgetExhausted:
                pass  # Keep the non-converged result when no time remains to retry.
        return row


def run_plan(plan: Plan | dict, *, root="runs/agent"):
    """Validate every case before launching workers. Stop on a worker or resource failure."""
    plan = Plan.model_validate(plan)
    if len(plan.cases) > plan.budget.max_jobs:
        raise ValueError("More cases than max_jobs")
    results = []
    experiment = Experiment(plan.model, budget=plan.budget, root=root)
    prepared = [_prepare(experiment.base, case, plan.budget) for case in plan.cases]
    stop_reason = None
    with experiment:
        write_json(experiment.path / "input.json", plan.model_dump(mode="json"))
        for case, (spec, validation) in zip(plan.cases, prepared, strict=True):
            try:
                row = experiment._run(case, spec, validation)
            except BudgetExhausted:
                stop_reason = "budget_exhausted"
                break
            results.append(row)
            if row["state"] != "completed":
                stop_reason = row["state"]
                break
        complete = len(results) == len(plan.cases) and all(r["state"] == "completed" for r in results)
        return {
            "directory": str(experiment.path),
            "complete": complete,
            "jobs": len(experiment.attempts),
            "stop_reason": stop_reason,
            "ok": complete and all(r["ok"] for r in results),
            "results": results,
        }
