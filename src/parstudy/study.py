"""The study: sweep independently-defined `ModelParameter`s and collect the results.

Every run calls a single user callable::

    evaluate(values)             -> (evaluated, raw)
    evaluate(values, context)    -> (evaluated, raw)      # optional 2nd argument

`values` is `{parameter_name: value}` for that run. Parameters that declare
`affects` (with `auto_apply`) are pushed into the model by the `Study` first;
`evaluate` does the rest - any remaining setting, the simulation, reducing the
output - and returns

- `evaluated`: a flat mapping of **scalar** results (the metric columns), and
- `raw`: the full artefact of the run (a time-series DataFrame, an array, ...), kept in memory or written to `raw_store` on disk.

If `evaluate` returns a bare mapping instead of a 2-tuple, `raw` is `None`.

The default strategy is one-at-a-time; see `parstudy.strategies`. `StudyResults`
turns the runs into a tidy table with MultiIndex columns and offers correlation,
regression, Sobol indices and plotting on top.
"""

from __future__ import annotations

import inspect
import json
import pickle
import warnings
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from parstudy.parameters import ModelParameter
from parstudy.results import RunRecord, StudyResults
from parstudy.strategies import resolve_strategy


@dataclass
class RunContext:
    """Passed to `evaluate` as an optional second argument."""

    run: int  # 0-based index of this run
    n_runs: int  # total number of runs in the study
    varied: str | None  # parameter being swept, or None
    raw_dir: Path | None  # where raw artefacts are written, or None


# --------------------------------------------------------------------------- #
# helpers shared by serial and parallel execution
# --------------------------------------------------------------------------- #


def _wants_context(evaluate: Callable) -> bool:
    try:
        params = [
            p
            for p in inspect.signature(evaluate).parameters.values()
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        ]
    except (TypeError, ValueError):  # builtins etc.
        return False
    return len(params) >= 2


def _unpack(returned: Any) -> tuple[Mapping[str, Any], Any]:
    if isinstance(returned, Mapping):
        return returned, None
    if isinstance(returned, tuple) and len(returned) == 2 and isinstance(returned[0], Mapping):
        return returned[0], returned[1]
    raise TypeError(
        "evaluate must return a mapping of scalar results, or a "
        "(evaluated_mapping, raw) tuple; got " + type(returned).__name__
    )


def _store_raw(raw_dir: Path, index: int, raw: Any, raw_format: str) -> None:
    if raw is None:
        return
    stem = raw_dir / f"run_{index:05d}"
    import pandas as pd

    if raw_format == "parquet" and isinstance(raw, pd.DataFrame):
        try:
            raw.to_parquet(stem.with_suffix(".parquet"))
            return
        except (ImportError, ValueError):
            pass  # no parquet engine / unsupported dtypes - fall back to pickle
    elif raw_format == "csv" and isinstance(raw, (pd.DataFrame, pd.Series)):
        raw.to_csv(stem.with_suffix(".csv"))
        return
    with open(stem.with_suffix(".pkl"), "wb") as fh:
        pickle.dump(raw, fh)


def _execute_run(
    evaluate: Callable,
    values: dict[str, Any],
    context: RunContext,
    wants_context: bool,
    raw_format: str,
) -> tuple[dict[str, Any], Any]:
    returned = evaluate(values, context) if wants_context else evaluate(values)
    evaluated, raw = _unpack(returned)
    if context.raw_dir is not None:
        _store_raw(context.raw_dir, context.run, raw, raw_format)
        raw = None  # freed; StudyResults reloads it from disk on demand
    return dict(evaluated), raw


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (np.ndarray, list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {k: _jsonable(v) for k, v in value.items()}
    return value


# --------------------------------------------------------------------------- #
# study
# --------------------------------------------------------------------------- #


class Study:
    """Sweep `ModelParameter`s through a single `evaluate` callable.

    Before each serial run, every parameter that declares `affects` and keeps
    `auto_apply` on has its value for that run written into those model attributes
    (per its `mode`); `evaluate` then does the rest. All affected attributes are
    snapshotted once at the start and restored when `run()` returns, even on error.
    Parallel runs are isolated and skip this (see `run(parallel=...)`).

    Args:
        parameters: the parameters to vary (defined independently of each other).
        evaluate: `evaluate(values[, context]) -> (evaluated, raw)`. Does the remaining parameter setting, the simulation and the evaluation for one run.
        strategy: `"one_at_a_time"` (default), `"grid"`, or a callable / `latin_hypercube(...)` / `sobol(...)` / `from_design(...)` (see `parstudy.strategies`).
        raw_store: directory for raw artefacts. If given, each run's `raw` is written there instead of kept in memory, and `run(resume=True)` can continue an interrupted study.
        raw_format: `"pickle"` (default, anything), `"parquet"` or `"csv"` (pandas objects only; falls back to pickle otherwise).
        on_error: `"raise"` (default) or `"skip"` - a run whose `evaluate` raises is recorded with NaN results and the study continues.
    """

    def __init__(
        self,
        parameters: Iterable[ModelParameter],
        evaluate: Callable,
        *,
        strategy: str | Callable = "one_at_a_time",
        raw_store: str | Path | None = None,
        raw_format: str = "pickle",
        on_error: str = "raise",
    ) -> None:
        self.parameters = list(parameters)
        self.evaluate = evaluate
        self.strategy = resolve_strategy(strategy)
        self._strategy_arg = strategy
        self.raw_store = Path(raw_store) if raw_store is not None else None
        self.raw_format = raw_format
        if on_error not in ("raise", "skip"):
            raise ValueError("on_error must be 'raise' or 'skip'")
        self.on_error = on_error
        self._wants_context = _wants_context(evaluate)

    # ---- inspection ---------------------------------------------------- #
    def default_parameters(self) -> dict[str, Any]:
        """`{name: default}` for every parameter."""
        return {p.name: p.default for p in self.parameters}

    def plan(self) -> list[tuple[str | None, dict[str, Any]]]:
        """The `(varied, values)` list the strategy will run - inspect it without evaluating."""
        return [(v, dict(vals)) for v, vals in self.strategy(self.parameters)]

    def design(self) -> Any:
        """The planned run matrix as a DataFrame (`run`, `varied`, one column per parameter)."""
        import pandas as pd

        rows = []
        for i, (varied, values) in enumerate(self.plan()):
            rows.append({"run": i, "varied": varied or "baseline", **values})
        return pd.DataFrame(rows).set_index("run")

    def export_design(self, path: str | Path) -> None:
        """Write `design()` to a CSV that `from_design(path)` can replay."""
        self.design().to_csv(path)

    # ---- put the model into a chosen state (debugging / inspection) ---- #
    def apply_values(self, values: Mapping[str, Any]) -> None:
        """Write one run's `values` into every auto-applying parameter's `affects` targets.

        Handy outside `run()` - to reproduce a single run's model state in the
        GUI, say. The affected attributes are snapshotted on first use so
        `restore_model()` can undo it. `values` may be a row of `plan()` /
        `StudyResults.evaluations["parameters"]`; missing names fall back to the
        parameter default.
        """
        if not hasattr(self, "_manual_snapshots"):
            self._manual_snapshots: dict[int, list[Any]] = {
                id(p): p.snapshot() for p in self.parameters
            }
        for p in self.parameters:
            if p.affects:
                p.apply(values.get(p.name, p.default), self._manual_snapshots[id(p)])

    def restore_model(self) -> None:
        """Undo `apply_values()` - restore every affected attribute to its snapshot."""
        snaps = getattr(self, "_manual_snapshots", None)
        if snaps is None:
            return
        for p in self.parameters:
            if p.affects:
                p.restore(snaps[id(p)])

    # ---- execution --------------------------------------------------- #
    def run(
        self,
        *,
        verbose: int = 0,
        parallel: int | None = None,
        resume: bool = False,
    ) -> StudyResults:
        """Execute the study.

        Args:
            verbose: `0` silent, `1` one line per run (`"[k/n] varied=value"`), `2` also the evaluated dict.
            parallel: number of worker processes (needs `joblib`). Isolated workers - no model snapshot/restore and no `affected_values`; `evaluate` must be picklable and self-contained.
            resume: with `raw_store`, skip runs already recorded there.
        """
        plan = self.plan()
        n = len(plan)
        records: list[RunRecord] = []
        done: set[int] = set()

        if self.raw_store is not None:
            self.raw_store.mkdir(parents=True, exist_ok=True)
            if resume:
                records = _load_records(self.raw_store)
                done = {r.index for r in records}
                if done and verbose:
                    print(f"resuming: {len(done)}/{n} runs already done")

        if parallel and parallel > 1:
            new = self._run_parallel(plan, done, parallel, verbose, n)
        else:
            new = self._run_serial(plan, done, verbose, n)
        records.extend(new)
        records.sort(key=lambda r: r.index)

        results = StudyResults(self, records)
        if self.raw_store is not None:
            results.save_design(self.raw_store / "design.csv")
        return results

    # ---- serial ----------------------------------------------------- #
    def _run_serial(self, plan, done, verbose, n) -> list[RunRecord]:
        width = len(str(n))
        snapshots = {id(p): p.snapshot() for p in self.parameters}
        new: list[RunRecord] = []
        try:
            for i, (varied, values) in enumerate(plan):
                if i in done:
                    continue
                if verbose:
                    print(f"[{i + 1:>{width}}/{n}] {_fmt_run(varied, values)}")
                context = RunContext(run=i, n_runs=n, varied=varied, raw_dir=self.raw_store)
                for p in self.parameters:
                    if p.affects:
                        p.apply(values[p.name], snapshots[id(p)])
                try:
                    evaluated, raw = _execute_run(
                        self.evaluate, values, context, self._wants_context, self.raw_format
                    )
                    failed = False
                except Exception as exc:
                    if self.on_error == "raise":
                        raise
                    warnings.warn(f"run {i} failed: {exc!r}", RuntimeWarning, stacklevel=2)
                    evaluated, raw, failed = {}, None, True
                affected: dict[str, Any] = {}
                for p in self.parameters:
                    affected.update(p.affected_values())
                record = RunRecord(
                    index=i,
                    varied=varied,
                    values=dict(values),
                    evaluated=evaluated,
                    affected=affected,
                    failed=failed,
                    raw=raw,
                )
                new.append(record)
                if self.raw_store is not None:
                    _append_record(self.raw_store, record)
                if verbose >= 2:
                    print(f"        -> {evaluated}")
        finally:
            for p in self.parameters:
                p.restore(snapshots[id(p)])
        return new

    # ---- parallel --------------------------------------------------- #
    def _run_parallel(self, plan, done, parallel, verbose, n) -> list[RunRecord]:
        try:
            from joblib import Parallel, delayed
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "parallel execution needs joblib - pip install parstudy[parallel]"
            ) from exc
        if any(p.affects for p in self.parameters):
            warnings.warn(
                "parallel runs are isolated: model snapshot/restore and affected_values "
                "are skipped. Restore the model yourself if needed.",
                RuntimeWarning,
                stacklevel=2,
            )
        pending = [(i, v, vals) for i, (v, vals) in enumerate(plan) if i not in done]
        if verbose:
            print(f"running {len(pending)} runs on {parallel} workers")

        def job(i, varied, values):
            context = RunContext(run=i, n_runs=n, varied=varied, raw_dir=self.raw_store)
            evaluated, raw = _execute_run(
                self.evaluate, values, context, self._wants_context, self.raw_format
            )
            return i, varied, values, evaluated, raw

        outcomes = Parallel(n_jobs=parallel)(
            delayed(job)(i, v, vals) for i, v, vals in pending
        )
        new: list[RunRecord] = []
        for i, varied, values, evaluated, raw in outcomes:
            record = RunRecord(
                index=i,
                varied=varied,
                values=dict(values),
                evaluated=evaluated,
                affected={},
                failed=False,
                raw=raw,
            )
            new.append(record)
            if self.raw_store is not None:
                _append_record(self.raw_store, record)
        return new


# --------------------------------------------------------------------------- #
# resume bookkeeping
# --------------------------------------------------------------------------- #

_RECORDS_FILE = "_runs.jsonl"


def _append_record(raw_store: Path, record: RunRecord) -> None:
    line = json.dumps(
        {
            "run": record.index,
            "varied": record.varied,
            "values": _jsonable(record.values),
            "results": _jsonable({k: v for k, v in record.evaluated.items() if _is_scalar(v)}),
            "affected": [
                [obj, attr, _jsonable(value)]
                for (obj, attr), value in record.affected.items()
            ],
            "failed": record.failed,
        }
    )
    with open(raw_store / _RECORDS_FILE, "a") as fh:
        fh.write(line + "\n")


def _load_records(raw_store: Path) -> list[RunRecord]:
    path = raw_store / _RECORDS_FILE
    if not path.exists():
        return []
    records: list[RunRecord] = []
    seen: set[int] = set()
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        if obj["run"] in seen:  # a re-run overwrote it; keep the last
            records = [r for r in records if r.index != obj["run"]]
        seen.add(obj["run"])
        records.append(
            RunRecord(
                index=obj["run"],
                varied=obj["varied"],
                values=obj["values"],
                evaluated=obj["results"],
                affected={(o, a): v for o, a, v in obj.get("affected", [])},
                failed=obj.get("failed", False),
                raw=None,
            )
        )
    return records


def _is_scalar(value: Any) -> bool:
    if isinstance(value, bool):
        return True
    if isinstance(value, (int, float)):
        return True
    if isinstance(value, np.generic):
        return np.ndim(value) == 0
    return False


def _fmt_run(varied: str | None, values: dict[str, Any]) -> str:
    if varied is None:
        return "baseline" if not values else "sample"
    return f"{varied}={values[varied]}"
