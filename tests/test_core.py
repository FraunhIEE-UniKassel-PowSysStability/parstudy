"""Core tests - a trivial model, no simulation backend."""

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")

import parstudy as ps


class Model:
    """y = offset + gain * exp(-t / tau) over a fixed time grid."""

    def __init__(self):
        self.gain = 2.0
        self.tau = 1.0
        self.offset = 0.0

    def response(self):
        t = np.linspace(0, 5, 50)
        y = self.offset + self.gain * np.exp(-t / self.tau)
        return pd.DataFrame({"y": y}, index=pd.Index(t, name="t"))


@pytest.fixture
def model():
    return Model()


def _study(model, **kw):
    def evaluate(values):
        model.gain = values["gain"]
        model.tau = values["tau"]
        model.offset = values["offset"]
        raw = model.response()
        y = raw["y"]
        return {"peak": float(y.max()), "final": float(y.iloc[-1])}, raw

    params = [
        ps.ModelParameter("gain", [1.0, 2.0, 3.0], affects=[(model, "gain")]),
        ps.ModelParameter("tau", ps.linspace(0.5, 2.0, 4)),
        ps.ModelParameter("offset", [0.0, 1.0], default=0.0),
    ]
    return ps.Study(params, evaluate, **kw)


# --------------------------------------------------------------------------- #
# parameters
# --------------------------------------------------------------------------- #


def test_parameter_default_mean_with_fallback():
    assert ps.ModelParameter("a", [1.0, 2.0, 3.0]).default == pytest.approx(2.0)
    assert ps.ModelParameter("a", [1.0, 2.0], default=0.3).default == 0.3
    # non-numeric values -> first item
    assert ps.ModelParameter("mode", ["rms", "emt"]).default == "rms"


def test_default_parameters(model):
    study = _study(model)
    assert study.default_parameters() == {"gain": 2.0, "tau": pytest.approx(1.25), "offset": 0.0}


# --------------------------------------------------------------------------- #
# planning / one-at-a-time
# --------------------------------------------------------------------------- #


def test_one_at_a_time_plan(model):
    plan = _study(model).plan()
    assert len(plan) == 1 + 3 + 4 + 2
    assert plan[0][0] is None
    assert plan[0][1] == {"gain": 2.0, "tau": pytest.approx(1.25), "offset": 0.0}
    assert plan[1][0] == "gain"


def test_evaluations_multiindex_and_varied(model):
    res = _study(model).run()
    ev = res.evaluations
    assert isinstance(ev.columns, pd.MultiIndex)
    assert set(ev.columns.get_level_values(0)) == {"parameters", "results"}
    assert ("results", "peak") in ev.columns
    assert "seconds" not in ev.columns.get_level_values(1)
    assert list(res.varied)[:2] == ["baseline", "gain"]
    assert len(res.varied) == len(ev)


# --------------------------------------------------------------------------- #
# affects: restore + per-run frame
# --------------------------------------------------------------------------- #


def test_auto_apply_modes_and_restore():
    class M:
        def __init__(self):
            self.a = 10.0
            self.b = 4.0
            self.c = 100.0

    m = M()
    seen = []

    def evaluate(values, context):
        seen.append((context.varied, m.a, m.b, m.c))
        return {"s": m.a + m.b + m.c}, None

    params = [
        ps.ModelParameter("mul", [0.5, 2.0], default=1.0, mode="multiply", affects=[(m, "a")]),
        ps.ModelParameter("add", [1.0, 3.0], default=0.0, mode="add", affects=[(m, "b")]),
        ps.ModelParameter("man", [7.0, 9.0], default=8.0, auto_apply=False, affects=[(m, "c")]),
    ]
    res = ps.Study(params, evaluate).run()
    # baseline: mul=1.0*10, add=0.0+4, man untouched (auto_apply off)
    assert seen[0] == (None, 10.0, 4.0, 100.0)
    # the multiply sweep combines with the captured baseline (10.0)
    mul_rows = [s for s in seen if s[0] == "mul"]
    assert sorted(r[1] for r in mul_rows) == [5.0, 20.0]
    # the add sweep offsets the captured baseline (4.0)
    add_rows = [s for s in seen if s[0] == "add"]
    assert sorted(r[2] for r in add_rows) == [5.0, 7.0]
    # auto_apply=False parameter is never written by the Study
    assert all(s[3] == 100.0 for s in seen)
    # everything restored
    assert (m.a, m.b, m.c) == (10.0, 4.0, 100.0)
    assert res.affected_values.loc[1, ("M", "a")] == 5.0


def test_apply_values_and_restore_model():
    class M:
        def __init__(self):
            self.x = 3.0

    m = M()
    study = ps.Study(
        [ps.ModelParameter("k", [1.0, 2.0], default=1.0, mode="multiply", affects=[(m, "x")])],
        lambda v: {"y": m.x},
    )
    study.apply_values({"k": 5.0})
    assert m.x == 15.0
    study.restore_model()
    assert m.x == 3.0


def test_invalid_mode_rejected():
    with pytest.raises(ValueError):
        ps.ModelParameter("a", [1.0], mode="scale")


def test_affects_restore_and_frame(model):
    res = _study(model).run()
    assert model.gain == 2.0  # restored via affects; tau/offset have no affects
    af = res.affected_values
    assert not af.empty
    assert list(af.columns.names) == ["object", "attribute"]
    col = ("Model", "gain")
    assert col in af.columns
    gain_runs = res.varied[res.varied == "gain"].index
    assert sorted(af.loc[gain_runs, col]) == [1.0, 2.0, 3.0]


# --------------------------------------------------------------------------- #
# raw store, disk, resume
# --------------------------------------------------------------------------- #


def test_raw_in_memory(model):
    res = _study(model).run()
    raw = res.raw(2)
    assert isinstance(raw, pd.DataFrame) and "y" in raw


def test_raw_on_disk_and_resume(model, tmp_path):
    study = _study(model, raw_store=tmp_path)
    res = study.run()
    assert (tmp_path / "run_00002.pkl").exists()
    assert (tmp_path / "_runs.jsonl").exists()
    assert isinstance(res.raw(2), pd.DataFrame)

    # resume: nothing left to do, same number of records
    res2 = _study(model, raw_store=tmp_path).run(resume=True)
    assert len(res2.records) == len(res.records)


def test_resume_after_partial(model, tmp_path):
    calls = {"n": 0}

    def evaluate(values):
        calls["n"] += 1
        if calls["n"] == 3:
            raise RuntimeError("boom")
        return {"v": values["gain"] + values["tau"]}, None

    params = [
        ps.ModelParameter("gain", [1.0, 2.0, 3.0]),
        ps.ModelParameter("tau", [1.0, 2.0]),
    ]
    with pytest.raises(RuntimeError):
        ps.Study(params, evaluate, raw_store=tmp_path).run()
    done_before = calls["n"]
    res = ps.Study(params, evaluate, raw_store=tmp_path).run(resume=True)
    assert len(res.records) == len(res.evaluations)
    assert calls["n"] > done_before  # only the remaining runs executed


# --------------------------------------------------------------------------- #
# normalization / analysis
# --------------------------------------------------------------------------- #


def test_evaluations_normalized(model):
    norm = _study(model).run().evaluations_normalized
    varying = norm.loc[:, norm.std() > 0]
    assert np.allclose(varying.mean(), 0.0, atol=1e-9)
    assert np.allclose(varying.std(ddof=0), 1.0, atol=1e-9)


def test_correlation_and_regression(model):
    res = _study(model).run()
    corr = res.correlation()
    assert corr.loc["gain", "peak"] == pytest.approx(1.0)
    reg = res.regression(standardized=True)
    row = reg[(reg.parameter == "gain") & (reg.metric == "peak")].iloc[0]
    assert row.intercept == pytest.approx(0.0, abs=1e-9)
    assert row.slope == pytest.approx(1.0)


def _flag_study():
    """A study whose evaluate also returns a flag and a bookkeeping value."""
    params = [ps.ModelParameter("a", [1.0, 2.0, 3.0], default=0.0), ps.ModelParameter("b", [1.0, 4.0], default=0.0)]

    def evaluate(values):
        y = 2.0 * values["a"] - values["b"]
        return {"y": y, "z": values["a"] ** 2, "ok": bool(y > 0), "wall time": 1.0}, None

    return ps.Study(params, evaluate).run()


def test_analysis_metric_selection():
    res = _flag_study()
    assert set(res.metrics) == {"y", "z", "ok", "wall time"}
    # metrics: one name or a list, in the given order
    corr = res.correlation(metrics=["z", "y"])
    assert list(corr.columns) == ["z", "y"]
    assert corr.loc["a", "y"] == pytest.approx(1.0)
    assert list(res.correlation(metrics="y").columns) == ["y"]
    reg = res.regression(metrics=["y"])
    assert set(reg["metric"]) == {"y"}
    with pytest.raises(KeyError):
        res.regression(metrics=["nope"])
    # numeric_only drops the boolean flag, keeps the rest
    assert "ok" in res.correlation().columns
    assert "ok" not in res.correlation(numeric_only=True).columns
    assert set(res.regression(numeric_only=True)["metric"]) == {"y", "z", "wall time"}


def test_regression_wide_table():
    res = _flag_study()
    slopes = res.regression(standardized=True, metrics=["y", "z", "wall time"], value="slope")
    assert list(slopes.index) == ["a", "b"]
    assert list(slopes.columns) == ["y", "z", "wall time"]
    assert slopes.loc["a", "y"] == pytest.approx(1.0)
    assert slopes.loc["b", "y"] == pytest.approx(-1.0)
    assert np.isnan(slopes.loc["a", "wall time"])  # constant metric cannot be fitted
    r2 = res.regression(metrics="y", value="r_squared")
    assert r2.loc["a", "y"] == pytest.approx(1.0)
    long = res.regression(metrics="y")
    assert long.loc[long.parameter == "a", "slope"].iloc[0] == pytest.approx(2.0)  # unstandardized
    with pytest.raises(ValueError):
        res.regression(value="bogus")


# --------------------------------------------------------------------------- #
# strategies
# --------------------------------------------------------------------------- #


def test_grid_strategy(model):
    res = _study(model, strategy="grid").run()
    assert len(res.records) == 3 * 4 * 2
    assert (res.varied == "baseline").all()


def test_latin_hypercube(model):
    res = _study(model, strategy=ps.latin_hypercube(20, seed=1)).run()
    ev = res.evaluations["parameters"]
    assert len(ev) == 20
    assert ev["gain"].between(1.0, 3.0).all()
    again = _study(model, strategy=ps.latin_hypercube(20, seed=1)).run()
    assert np.allclose(ev["gain"], again.evaluations["parameters"]["gain"])


def test_sobol_indices():
    def evaluate(values):
        return {"y": 3.0 * values["a"] + 2.0 * values["b"] + 0.0 * values["c"]}, None

    params = [
        ps.ModelParameter("a", [0.0, 1.0]),
        ps.ModelParameter("b", [0.0, 1.0]),
        ps.ModelParameter("c", [0.0, 1.0]),
    ]
    res = ps.Study(params, evaluate, strategy=ps.sobol(128, seed=0)).run()
    s = res.sobol_indices()
    assert list(s.index) == ["a", "b", "c"]
    assert s[("y", "S1")]["a"] > s[("y", "S1")]["b"] > s[("y", "S1")]["c"]
    assert s[("y", "S1")]["a"] == pytest.approx(s[("y", "ST")]["a"], abs=0.05)  # additive
    assert s[("y", "S1")].sum() == pytest.approx(1.0, abs=0.1)


# --------------------------------------------------------------------------- #
# context arg, errors, parallel
# --------------------------------------------------------------------------- #


def test_evaluate_context_argument():
    seen = []

    def evaluate(values, context):
        seen.append((context.run, context.varied, context.n_runs))
        return {"v": values["g"]}, None

    ps.Study([ps.ModelParameter("g", [1.0, 2.0])], evaluate).run()
    assert seen[0] == (0, None, 3)
    assert seen[1][1] == "g"


def test_on_error_skip():
    def evaluate(values):
        if values["g"] == 5.0:
            raise ValueError("bad")
        return {"v": values["g"]}, None

    with pytest.warns(RuntimeWarning):
        res = ps.Study([ps.ModelParameter("g", [1.0, 3.0, 5.0])], evaluate, on_error="skip").run()
    assert res.failed.sum() == 1
    assert len(res.records) == 4


def _module_evaluate(values):
    t = np.linspace(0, 1, 10)
    y = values["k"] * t
    return {"area": float(np.trapezoid(y, t))}, None


def test_parallel_matches_serial():
    params = [ps.ModelParameter("k", [1.0, 2.0, 3.0, 4.0])]
    serial = ps.Study(params, _module_evaluate).run()
    par = ps.Study(params, _module_evaluate).run(parallel=2)
    pd.testing.assert_frame_equal(
        serial.evaluations.sort_index(), par.evaluations.sort_index()
    )


# --------------------------------------------------------------------------- #
# design export/import, diff
# --------------------------------------------------------------------------- #


def test_design_export_and_replay(model, tmp_path):
    study = _study(model)
    path = tmp_path / "design.csv"
    study.export_design(path)
    replayed = _study(model, strategy=ps.from_design(path)).plan()
    assert len(replayed) == len(study.plan())
    assert replayed[1][1]["gain"] == study.plan()[1][1]["gain"]


def test_study_diff(model):
    before = _study(model, strategy="grid").run()

    model2 = Model()

    def evaluate2(values):
        model2.gain = values["gain"] + 0.5
        model2.tau = values["tau"]
        model2.offset = values["offset"]
        raw = model2.response()
        y = raw["y"]
        return {"peak": float(y.max()), "final": float(y.iloc[-1])}, raw

    params2 = [
        ps.ModelParameter("gain", [1.0, 2.0, 3.0]),
        ps.ModelParameter("tau", ps.linspace(0.5, 2.0, 4)),
        ps.ModelParameter("offset", [0.0, 1.0], default=0.0),
    ]
    after = ps.Study(params2, evaluate2, strategy="grid").run()
    d = ps.diff(before, after)
    assert (d["peak"] > 0).all()  # every run's peak moved up by the +0.5 gain shift


# --------------------------------------------------------------------------- #
# plots (smoke)
# --------------------------------------------------------------------------- #


def test_plots_smoke(model):
    res = _study(model).run()
    res.plot()
    res.tornado("peak")
    res.parallel_coordinates(color="peak")
    res.scatter_matrix("peak", color="tau")
    res.ensemble_bands("y")


def test_tornado_bar_spans_lo_to_hi_regardless_of_direction(model):
    """Regression test: ax.barh needs abs(hi - lo) as its width, not the signed
    hi - lo, or a parameter whose metric *decreases* as the parameter increases
    gets a bar that lands entirely on the wrong side of the baseline (0)."""

    def evaluate(values):
        model.gain = values["gain"]
        raw = model.response()
        peak = float(raw["y"].max())
        return {"peak": peak, "neg_peak": -peak}, raw

    params = [ps.ModelParameter("gain", [1.0, 2.0, 3.0], affects=[(model, "gain")])]
    res = ps.Study(params, evaluate).run()
    flat = res._flat()

    # "peak" increases with "gain" in this model; "neg_peak" is its exact
    # negation, so it decreases - exercising both branches of min(lo, hi).
    assert flat.loc[flat["varied"] == "gain", "peak"].is_monotonic_increasing

    for metric in ["peak", "neg_peak"]:
        base_val = float(flat.loc[flat["varied"] == "baseline", metric].iloc[0])
        sub = flat[flat["varied"] == "gain"].sort_values("gain")
        lo = float(sub[metric].iloc[0]) - base_val
        hi = float(sub[metric].iloc[-1]) - base_val

        fig = res.tornado(metric)
        patch = fig.axes[0].patches[0]
        x0, x1 = patch.get_x(), patch.get_x() + patch.get_width()
        assert min(x0, x1) == pytest.approx(min(lo, hi))
        assert max(x0, x1) == pytest.approx(max(lo, hi))
