"""What a study produced: the run records plus the analysis and plotting helpers.

`StudyResults.evaluations` is the tidy table - one row per run, MultiIndex columns
with a `"parameters"` block and a `"results"` block. `StudyResults.varied` is a
`Series` alongside it naming the swept parameter per run. On top of the table:
`correlation`, `regression`, `sobol_indices`, and the plots `plot`, `tornado`,
`parallel_coordinates`, `scatter_matrix`, `ensemble_bands`.
"""

from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from parstudy.parameters import ModelParameter


@dataclass
class RunRecord:
    """One executed run. `raw` is `None` when the artefact lives in `raw_store`."""

    index: int
    varied: str | None
    values: dict[str, Any]
    evaluated: dict[str, Any]
    affected: dict[str, Any] = field(default_factory=dict)
    failed: bool = False
    raw: Any = None

    @property
    def label(self) -> str:
        if self.varied is None:
            return "baseline" if self.index == 0 else f"run {self.index}"
        return f"{self.varied}={_fmt(self.values[self.varied])}"


class StudyResults:
    def __init__(self, study: Any, records: list[RunRecord]) -> None:
        self.study = study
        self.records = records
        self.raw_store: Path | None = getattr(study, "raw_store", None)

    # ------------------------------------------------------------------ #
    # names
    # ------------------------------------------------------------------ #
    @property
    def parameter_names(self) -> list[str]:
        return [p.name for p in self.study.parameters]

    @property
    def metrics(self) -> list[str]:
        names: set[str] = set()
        for r in self.records:
            names.update(k for k, v in r.evaluated.items() if _is_scalar(v))
        return sorted(names)

    def swept_parameters(self) -> list[ModelParameter]:
        flat = self._flat()
        return [
            p
            for p in self.study.parameters
            if p.name in flat and flat[p.name].nunique(dropna=True) > 1
        ]

    # ------------------------------------------------------------------ #
    # tables
    # ------------------------------------------------------------------ #
    def _flat(self) -> pd.DataFrame:
        """Internal single-level-column view used by the analysis helpers."""
        rows = []
        for r in self.records:
            row = {"run": r.index, "varied": r.varied or "baseline"}
            row.update(r.values)
            row.update({k: v for k, v in r.evaluated.items() if _is_scalar(v)})
            rows.append(row)
        return pd.DataFrame(rows).set_index("run").sort_index()

    @property
    def evaluations(self) -> pd.DataFrame:
        """One row per run. MultiIndex columns: `("parameters", name)` and `("results", metric)`."""
        flat = self._flat()
        params = self.parameter_names
        metrics = self.metrics
        columns = pd.MultiIndex.from_tuples(
            [("parameters", p) for p in params] + [("results", m) for m in metrics]
        )
        data = flat.reindex(columns=params + metrics)
        data.columns = columns
        return data

    @property
    def varied(self) -> pd.Series:
        """Which parameter was swept for each run (`"baseline"` for the one-at-a-time baseline)."""
        return self._flat()["varied"].rename("varied")

    @property
    def failed(self) -> pd.Series:
        return pd.Series(
            {r.index: r.failed for r in self.records}, name="failed"
        ).sort_index()

    @property
    def affected_values(self) -> pd.DataFrame:
        """Value of every `affects` attribute at every run - MultiIndex columns `(object, attribute)`.

        Empty if no parameter declares `affects`.
        """
        rows = {r.index: r.affected for r in self.records if r.affected}
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame.from_dict(rows, orient="index").sort_index().rename_axis("run")
        df.columns = pd.MultiIndex.from_tuples(
            [tuple(c) for c in df.columns], names=["object", "attribute"]
        )
        return df

    @property
    def evaluations_normalized(self) -> pd.DataFrame:
        """`evaluations` as z-scores (per column). Constant columns become 0."""
        df = self.evaluations.astype(float)
        std = df.std(ddof=0)
        out = (df - df.mean()) / std.replace(0.0, np.nan)
        return out.fillna(0.0)

    # ------------------------------------------------------------------ #
    # raw access
    # ------------------------------------------------------------------ #
    def raw(self, run: int) -> Any:
        """The raw artefact of a run - from memory, or loaded from `raw_store`."""
        record = self._record(run)
        if record.raw is not None:
            return record.raw
        if self.raw_store is None:
            return None
        for suffix, loader in (
            (".parquet", pd.read_parquet),
            (".csv", lambda p: pd.read_csv(p, index_col=0)),
            (".pkl", _unpickle),
        ):
            path = self.raw_store / f"run_{run:05d}{suffix}"
            if path.exists():
                return loader(path)
        return None

    def evaluated(self, run: int) -> dict[str, Any]:
        """The full evaluated mapping of a run, including any non-scalar entries."""
        return dict(self._record(run).evaluated)

    def _record(self, run: int) -> RunRecord:
        for r in self.records:
            if r.index == run:
                return r
        raise KeyError(f"no run {run}")

    def ensemble(self, column: str) -> pd.DataFrame:
        """One `column` of every run's raw DataFrame, side by side. Columns are run labels."""
        out: dict[str, pd.Series] = {}
        for r in self.records:
            raw = self.raw(r.index)
            if isinstance(raw, pd.DataFrame) and column in raw:
                out[r.label] = raw[column]
            elif isinstance(raw, pd.Series):
                out[r.label] = raw
        return pd.DataFrame(out)

    # ------------------------------------------------------------------ #
    # analysis
    # ------------------------------------------------------------------ #
    def _metric_names(self, metrics: str | list[str] | None = None, numeric_only: bool = False) -> list[str]:
        """The metrics an analysis uses: `metrics` (one name or a list; default all), without the boolean ones if `numeric_only`."""
        names = _as_list(metrics, self.metrics)
        unknown = [m for m in names if m not in self.metrics]
        if unknown:
            raise KeyError(f"unknown metric(s) {unknown}; available: {self.metrics}")
        if numeric_only:
            names = [m for m in names if not self._is_boolean_metric(m)]
        return names

    def _is_boolean_metric(self, name: str) -> bool:
        """True if every recorded value of metric `name` is a boolean (a flag such as "stable")."""
        values = [r.evaluated[name] for r in self.records if name in r.evaluated]
        return bool(values) and all(isinstance(v, (bool, np.bool_)) for v in values)

    def correlation(
        self,
        method: str = "pearson",
        *,
        metrics: str | list[str] | None = None,
        numeric_only: bool = False,
    ) -> pd.DataFrame:
        """Correlation of each swept parameter with each metric.

        For `one_at_a_time` each row uses only the runs where that parameter was
        varied plus the baseline. `method`: `"pearson"`, `"spearman"`, `"kendall"`.

        `metrics` restricts the columns to one metric or a list of metrics (in that
        order; default: all). `numeric_only=True` leaves out boolean metrics (flags).
        """
        names = self._metric_names(metrics, numeric_only)
        flat = self._flat()
        out: dict[str, dict[str, float]] = {}
        for p in self.swept_parameters():
            sub = _rows_for(flat, p.name)
            if sub[p.name].nunique() < 2:
                continue
            out[p.name] = {
                m: (
                    float(sub[p.name].corr(sub[m], method=method))
                    if m in sub and sub[m].nunique() > 1
                    else float("nan")
                )
                for m in names
            }
        return pd.DataFrame(out, index=names).T.rename_axis("parameter")

    def regression(
        self,
        *,
        standardized: bool = False,
        metrics: str | list[str] | None = None,
        numeric_only: bool = False,
        value: str | None = None,
    ) -> pd.DataFrame:
        """OLS of each metric versus each swept parameter.

        Long DataFrame with `slope`, `intercept`, `r_squared` per (parameter, metric).
        With `standardized=True` both sides are z-scored first, so `slope` is the
        standardized coefficient (comparable across parameters) and `intercept` is 0.

        `metrics` restricts the fit to one metric or a list of metrics (default: all);
        `numeric_only=True` leaves out boolean metrics (flags). With `value` set to
        `"slope"`, `"intercept"` or `"r_squared"` the result is instead a wide
        parameter x metric table of that quantity (like `correlation()`), with the
        metric columns in the order of `metrics`; a pair that could not be fitted
        (constant parameter or metric) is `NaN`.
        """
        if value not in (None, "slope", "intercept", "r_squared"):
            raise ValueError("value must be None, 'slope', 'intercept' or 'r_squared'")
        names = self._metric_names(metrics, numeric_only)
        flat = self._flat()
        records = []
        for p in self.swept_parameters():
            sub = _rows_for(flat, p.name)
            x = sub[p.name].to_numpy(dtype=float)
            if len(np.unique(x[np.isfinite(x)])) < 2:
                continue
            for m in names:
                y = sub[m].to_numpy(dtype=float)
                mask = np.isfinite(x) & np.isfinite(y)
                if mask.sum() < 2:
                    continue
                xm, ym = x[mask], y[mask]
                if standardized:
                    xs, ys = xm.std(), ym.std()
                    if xs == 0 or ys == 0:
                        continue
                    xm, ym = (xm - xm.mean()) / xs, (ym - ym.mean()) / ys
                slope, intercept = np.polyfit(xm, ym, 1)
                y_hat = slope * xm + intercept
                ss_res = float(np.sum((ym - y_hat) ** 2))
                ss_tot = float(np.sum((ym - ym.mean()) ** 2))
                records.append(
                    {
                        "parameter": p.name,
                        "metric": m,
                        "slope": float(slope),
                        "intercept": float(intercept),
                        "r_squared": (1 - ss_res / ss_tot) if ss_tot else float("nan"),
                    }
                )
        long = pd.DataFrame(records, columns=["parameter", "metric", "slope", "intercept", "r_squared"])
        if value is None:
            return long
        parameters = [p.name for p in self.swept_parameters()]
        wide = long.pivot(index="parameter", columns="metric", values=value)
        return wide.reindex(index=[p for p in parameters if p in wide.index], columns=names).rename_axis(
            index="parameter", columns="metric"
        )

    def sobol_indices(self) -> pd.DataFrame:
        """First-order (`S1`) and total-effect (`ST`) Sobol indices per parameter and metric.

        Requires the study to have been run with the `sobol(n)` strategy - that
        strategy lays out the runs as the Saltelli `A / B / A_B^{(i)}` matrices this
        method needs. Returns a DataFrame indexed by parameter with MultiIndex
        columns `(metric, "S1")` / `(metric, "ST")`.
        """
        from parstudy.strategies import Sobol

        strategy = self.study.strategy
        if not isinstance(strategy, Sobol):
            raise RuntimeError(
                "sobol_indices() needs a study run with strategy=sobol(n); "
                f"this study used {type(strategy).__name__}"
            )
        names = self.parameter_names
        n, d = strategy.n, len(names)
        flat = self._flat().sort_index()
        blocks: dict[str, pd.DataFrame] = {}
        for m in self.metrics:
            y = flat[m].to_numpy(dtype=float)
            if len(y) < n * (d + 2):
                raise RuntimeError("incomplete Sobol sample - some runs are missing")
            y_a = y[:n]
            y_b = y[n : 2 * n]
            var = np.var(np.concatenate([y_a, y_b]), ddof=0)
            s1, st = [], []
            for i in range(d):
                y_abi = y[2 * n + i * n : 2 * n + (i + 1) * n]
                if var == 0:
                    s1.append(np.nan)
                    st.append(np.nan)
                    continue
                s1.append(float(np.mean(y_b * (y_abi - y_a)) / var))
                st.append(float(np.mean((y_a - y_abi) ** 2) / (2 * var)))
            blocks[m] = pd.DataFrame({"S1": s1, "ST": st}, index=names)
        return pd.concat(blocks, axis=1).rename_axis("parameter")

    def diff(self, other: StudyResults, **kwargs) -> pd.DataFrame:
        """`diff(self, other)` - see module-level `parstudy.diff`."""
        return diff(self, other, **kwargs)

    # ------------------------------------------------------------------ #
    # design export
    # ------------------------------------------------------------------ #
    def design_matrix(self) -> pd.DataFrame:
        """The realised run matrix (`varied` + one column per parameter)."""
        flat = self._flat()
        return flat[["varied"] + self.parameter_names]

    def save_design(self, path: str | Path) -> None:
        self.design_matrix().to_csv(path)

    # ------------------------------------------------------------------ #
    # plots
    # ------------------------------------------------------------------ #
    def plot(self, metrics: str | list[str] | None = None):
        """Grid of metric versus parameter value (one row per metric, one column per swept parameter)."""
        plt = _pyplot()
        flat = self._flat()
        params = self.swept_parameters()
        metric_names = _as_list(metrics, self.metrics)
        fig, axes = plt.subplots(
            len(metric_names),
            len(params),
            figsize=(3.6 * len(params), 2.8 * len(metric_names)),
            squeeze=False,
            sharex="col",
        )
        for col, p in enumerate(params):
            sub = _rows_for(flat, p.name).sort_values(p.name)
            for row, m in enumerate(metric_names):
                ax = axes[row][col]
                ax.plot(sub[p.name], sub[m], marker="o")
                if row == len(metric_names) - 1:
                    ax.set_xlabel(p.name)
                if col == 0:
                    ax.set_ylabel(m)
                ax.grid(True, alpha=0.3)
        fig.tight_layout()
        return fig

    def tornado(self, metric: str, ax=None):
        """Horizontal bar chart of each swept parameter's low/high swing of `metric`.

        Uses the one-at-a-time rows: for each parameter the metric at its smallest
        and largest value, relative to the baseline. Bars sorted by total swing.
        """
        plt = _pyplot()
        flat = self._flat()
        base = flat.loc[flat["varied"] == "baseline", metric]
        base_val = float(base.iloc[0]) if len(base) else float(flat[metric].mean())
        rows = []
        for p in self.swept_parameters():
            sub = _rows_for(flat, p.name).sort_values(p.name)
            lo = float(sub[metric].iloc[0]) - base_val
            hi = float(sub[metric].iloc[-1]) - base_val
            rows.append((p.name, lo, hi, abs(hi - lo)))
        rows.sort(key=lambda r: r[3])
        if ax is None:
            _, ax = plt.subplots(figsize=(7, 0.6 * len(rows) + 1))
        for y, (name, lo, hi, _) in enumerate(rows):
            ax.barh(y, abs(hi - lo), left=min(lo, hi), color="#4C72B0")
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([r[0] for r in rows])
        ax.axvline(0.0, color="k", lw=0.8)
        ax.set_xlabel(f"{metric}  (deviation from baseline {base_val:.3g})")
        ax.set_title(f"tornado - {metric}")
        ax.figure.tight_layout()
        return ax.figure

    def parallel_coordinates(self, color: str | None = None, ax=None):
        """Parallel-coordinates plot of every run over all parameters and metrics."""
        plt = _pyplot()
        flat = self._flat()
        cols = self.parameter_names + self.metrics
        data = flat[cols].astype(float)
        norm = (data - data.min()) / (data.max() - data.min()).replace(0.0, np.nan)
        norm = norm.fillna(0.5)
        if ax is None:
            _, ax = plt.subplots(figsize=(1.6 * len(cols) + 2, 4.5))
        xs = np.arange(len(cols))
        cvals = flat[color].astype(float) if color else None
        cmap = plt.get_cmap("viridis")
        if cvals is not None:
            lo, hi = cvals.min(), cvals.max()
            span = (hi - lo) or 1.0
        for run_id, row in norm.iterrows():
            c = cmap((cvals[run_id] - lo) / span) if cvals is not None else "#4C72B0"
            ax.plot(xs, row.to_numpy(), color=c, alpha=0.6, lw=1.0)
        for x in xs:
            ax.axvline(x, color="0.8", lw=0.8, zorder=0)
        ax.set_xticks(xs)
        ax.set_xticklabels(cols, rotation=30, ha="right")
        ax.set_yticks([])
        ax.set_title("parallel coordinates" + (f" - colour: {color}" if color else ""))
        if cvals is not None:
            sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(lo, hi))
            ax.figure.colorbar(sm, ax=ax, label=color)
        ax.figure.tight_layout()
        return ax.figure

    def scatter_matrix(self, metric: str, parameters: list[str] | None = None, color: str | None = None):
        """A row of scatter plots: `metric` against each parameter, coloured by `color`."""
        plt = _pyplot()
        flat = self._flat()
        params = parameters or [p.name for p in self.swept_parameters()]
        fig, axes = plt.subplots(
            1, len(params), figsize=(3.4 * len(params), 3.2), squeeze=False, layout="constrained"
        )
        cvals = flat[color].astype(float) if color else None
        for ax, name in zip(axes[0], params):
            sc = ax.scatter(flat[name], flat[metric], c=cvals, cmap="viridis", s=25)
            ax.set_xlabel(name)
            ax.grid(True, alpha=0.3)
        axes[0][0].set_ylabel(metric)
        if cvals is not None:
            fig.colorbar(sc, ax=axes[0].tolist(), label=color)
        fig.suptitle(f"{metric} vs parameters")
        return fig

    def ensemble_bands(self, column: str, quantiles=(0.1, 0.5, 0.9), ax=None):
        """Median line and a percentile band of `column` across all runs' raw time series."""
        plt = _pyplot()
        ens = self.ensemble(column)
        if ens.empty:
            raise ValueError(f"no run has a raw series {column!r}")
        lo, mid, hi = quantiles
        q = ens.quantile([lo, mid, hi], axis=1).T
        if ax is None:
            _, ax = plt.subplots(figsize=(8, 4))
        ax.fill_between(q.index, q[lo], q[hi], alpha=0.3, label=f"{int(lo * 100)}-{int(hi * 100)}%")
        ax.plot(q.index, q[mid], color="#C44E52", label=f"median ({column})")
        ax.set_xlabel(ens.index.name or "index")
        ax.set_ylabel(column)
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.figure.tight_layout()
        return ax.figure

    def __repr__(self) -> str:
        n_fail = int(self.failed.sum()) if self.records else 0
        tail = f", {n_fail} failed" if n_fail else ""
        return f"StudyResults({len(self.records)} runs{tail}, metrics={self.metrics})"


# --------------------------------------------------------------------------- #
# study diff
# --------------------------------------------------------------------------- #


def diff(
    before: StudyResults,
    after: StudyResults,
    *,
    relative: bool = False,
) -> pd.DataFrame:
    """Metric changes between two studies that ran the same design.

    Runs are matched on their parameter values. Returns a DataFrame indexed by the
    parameter combination, one column per shared metric, holding `after - before`
    (or the relative change if `relative=True`). Handy for "run the same sweep
    before and after a model change and see which metrics moved".
    """
    params = [p for p in before.parameter_names if p in after.parameter_names]
    metrics = [m for m in before.metrics if m in after.metrics]
    fb = before._flat().set_index(params)
    fa = after._flat().set_index(params)
    fb = fb[~fb.index.duplicated(keep="last")]
    fa = fa[~fa.index.duplicated(keep="last")]
    common = fb.index.intersection(fa.index)
    delta = fa.loc[common, metrics] - fb.loc[common, metrics]
    if relative:
        delta = delta / fb.loc[common, metrics].replace(0.0, np.nan)
    return delta.sort_index()


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def _rows_for(flat: pd.DataFrame, parameter: str) -> pd.DataFrame:
    if "varied" not in flat:
        return flat
    mask = flat["varied"].isin([parameter, "baseline"])
    return flat[mask] if mask.any() else flat


def _is_scalar(value: Any) -> bool:
    if isinstance(value, bool):
        return True
    if value is None or isinstance(value, (str, bytes)):
        return False
    if isinstance(value, (int, float)):
        return True
    if isinstance(value, np.generic):
        return np.ndim(value) == 0
    return False


def _fmt(value: Any, sig: int = 3) -> str:
    if isinstance(value, float):
        if value == 0:
            return "0"
        if value == int(value) and abs(value) < 1e15:
            return str(int(value))
        import math

        digits = math.floor(math.log10(abs(value))) + 1
        return f"{value:.{max(sig - digits, 0)}f}"
    return str(value)


def _as_list(value, default):
    if value is None:
        return list(default)
    return [value] if isinstance(value, str) else list(value)


def _unpickle(path: Path) -> Any:
    with open(path, "rb") as fh:
        return pickle.load(fh)


def _pyplot():
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise ImportError("plotting needs matplotlib - pip install parstudy[viz]") from exc
    return plt
