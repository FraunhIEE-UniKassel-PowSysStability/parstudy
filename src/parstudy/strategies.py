"""How a study visits the parameter space.

A *strategy* turns the list of `ModelParameter`s into a sequence of runs. Each run
is a `(varied, values)` pair: `varied` is the name of the parameter being swept
(`None` for a run that is not a one-at-a-time sweep point, e.g. a grid corner or a
sample), and `values` maps every parameter name to its value for that run.

Built-in strategies:

- `"one_at_a_time"` (default) - a baseline run with every parameter at its default, then each parameter swept over its `values` with the others held at default. Mirrors a classic sensitivity table.
- `"grid"` - the full Cartesian product of every parameter's `values`.
- `latin_hypercube(n, seed=...)` - `n` space-filling samples over each parameter's `[min(values), max(values)]` range.
- `sobol(n, seed=...)` - a Saltelli sample (`n * (d + 2)` runs) that `StudyResults.sobol_indices()` turns into first-order and total-effect sensitivity indices. Needs `scipy` (`pip install parstudy[sampling]`).
- `from_design(csv_or_frame)` - replay an explicit run matrix, e.g. one written by `Study.export_design()`.

A strategy can also be **any callable** `parameters -> iterable of (varied, values)`.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from parstudy.parameters import ModelParameter

RunSpec = tuple["str | None", dict[str, Any]]
StrategyFn = Callable[[list[ModelParameter]], Iterable[RunSpec]]


def _defaults(parameters: list[ModelParameter]) -> dict[str, Any]:
    return {p.name: p.default for p in parameters}


# --------------------------------------------------------------------------- #
# named strategies
# --------------------------------------------------------------------------- #


def one_at_a_time(parameters: list[ModelParameter]) -> Iterator[RunSpec]:
    base = _defaults(parameters)
    yield None, dict(base)
    for p in parameters:
        for value in p.values:
            yield p.name, {**base, p.name: value}


def grid(parameters: list[ModelParameter]) -> Iterator[RunSpec]:
    swept = [p for p in parameters if p.values]
    names = [p.name for p in swept]
    base = _defaults(parameters)
    for combo in itertools.product(*[p.values for p in swept]):
        yield None, {**base, **dict(zip(names, combo))}


# --------------------------------------------------------------------------- #
# samplers
# --------------------------------------------------------------------------- #


class LatinHypercube:
    """`n` Latin-hypercube samples over every parameter's `[min, max]` range."""

    def __init__(self, n: int, *, seed: int | None = None) -> None:
        self.n = int(n)
        self.seed = seed

    def __call__(self, parameters: list[ModelParameter]) -> Iterator[RunSpec]:
        rng = np.random.default_rng(self.seed)
        n, d = self.n, len(parameters)
        unit = np.empty((n, d))
        for j in range(d):
            unit[:, j] = (rng.permutation(n) + rng.uniform(size=n)) / n
        lo = np.array([p.range[0] for p in parameters])
        hi = np.array([p.range[1] for p in parameters])
        points = lo + unit * (hi - lo)
        names = [p.name for p in parameters]
        for row in points:
            yield None, {name: float(v) for name, v in zip(names, row)}


def latin_hypercube(n: int, *, seed: int | None = None) -> LatinHypercube:
    return LatinHypercube(n, seed=seed)


class Sobol:
    """Saltelli sample for variance-based sensitivity analysis.

    Emits the `A` matrix, then `B`, then the `d` mixed matrices `A_B^{(i)}`
    (column `i` taken from `B`) - `n * (d + 2)` runs in total, in that order.
    `StudyResults.sobol_indices()` relies on this layout.
    """

    def __init__(self, n: int, *, seed: int | None = None) -> None:
        self.n = int(n)
        self.seed = seed

    def __call__(self, parameters: list[ModelParameter]) -> Iterator[RunSpec]:
        try:
            from scipy.stats import qmc
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "the 'sobol' strategy needs scipy - pip install parstudy[sampling]"
            ) from exc
        d = len(parameters)
        names = [p.name for p in parameters]
        lo = np.array([p.range[0] for p in parameters])
        hi = np.array([p.range[1] for p in parameters])
        sample = qmc.Sobol(d=2 * d, seed=self.seed).random(self.n)
        a, b = sample[:, :d], sample[:, d:]

        def scale(unit_row: np.ndarray) -> dict[str, float]:
            return {name: float(v) for name, v in zip(names, lo + unit_row * (hi - lo))}

        for row in a:
            yield None, scale(row)
        for row in b:
            yield None, scale(row)
        for i in range(d):
            mixed = a.copy()
            mixed[:, i] = b[:, i]
            for row in mixed:
                yield None, scale(row)


def sobol(n: int, *, seed: int | None = None) -> Sobol:
    return Sobol(n, seed=seed)


# --------------------------------------------------------------------------- #
# replay an explicit design
# --------------------------------------------------------------------------- #


class FromDesign:
    """Replay a run matrix (a DataFrame or a CSV path).

    Recognised columns: one per parameter name, plus an optional `varied` column
    (`"baseline"` is read as `None`). Extra columns are ignored.
    """

    def __init__(self, source: str | Path | pd.DataFrame) -> None:
        self.source = source

    def _frame(self) -> pd.DataFrame:
        if isinstance(self.source, pd.DataFrame):
            return self.source
        return pd.read_csv(self.source)

    def __call__(self, parameters: list[ModelParameter]) -> Iterator[RunSpec]:
        frame = self._frame()
        names = [p.name for p in parameters if p.name in frame.columns]
        base = _defaults(parameters)
        has_varied = "varied" in frame.columns
        for _, row in frame.iterrows():
            varied = None
            if has_varied and pd.notna(row["varied"]) and row["varied"] != "baseline":
                varied = str(row["varied"])
            values = {**base, **{name: row[name] for name in names}}
            yield varied, values


def from_design(source: str | Path | pd.DataFrame) -> FromDesign:
    return FromDesign(source)


# --------------------------------------------------------------------------- #
# resolution
# --------------------------------------------------------------------------- #

STRATEGIES: dict[str, StrategyFn] = {
    "one_at_a_time": one_at_a_time,
    "grid": grid,
}


def resolve_strategy(strategy: str | Callable) -> Callable:
    if isinstance(strategy, str):
        try:
            return STRATEGIES[strategy]
        except KeyError:
            raise ValueError(
                f"unknown strategy {strategy!r}; use one of {sorted(STRATEGIES)} "
                "or pass a callable / latin_hypercube(...) / sobol(...) / from_design(...)"
            ) from None
    if callable(strategy):
        return strategy
    raise TypeError(f"strategy must be a name or a callable, got {type(strategy).__name__}")
