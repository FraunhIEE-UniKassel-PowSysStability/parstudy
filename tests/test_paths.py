"""Values in nested data by dotted path (parstudy.paths), and parameters that
affect them."""

import pytest

import parstudy as ps

CONFIG = {"grid": {"scr": 3.0, "rx": 0.1}, "events": [{"type": "dip", "depth": 0.5}], "name": "base"}


def config():
    """A fresh copy of `CONFIG` (the tests change it)."""
    return ps.with_paths(CONFIG, {})


def test_get_and_set_nested_values():
    data = config()
    assert ps.get_path(data, "grid.scr") == 3.0
    assert ps.get_path(data, "events.0.depth") == 0.5
    ps.set_path(data, "events.0.depth", 0.2)
    ps.set_path(data, "name", "varied")
    assert data["events"][0]["depth"] == 0.2 and data["name"] == "varied"


@pytest.mark.parametrize(("path", "message"), [
    ("grid.sc", "has no key 'sc'"),
    ("events.3.depth", "has no item 3"),
    ("name.first", "is str, not a mapping or a list"),
    ("", "empty path"),
])
def test_missing_values_are_errors(path, message):
    with pytest.raises(KeyError, match=message):
        ps.get_path(config(), path)
    with pytest.raises(KeyError, match=message):
        ps.set_path(config(), path, 1.0)


def test_set_only_existing_values():
    with pytest.raises(KeyError, match="has no key 'src'"):  # a typo is not a new key
        ps.set_path(config(), "grid.src", 5.0)


def test_unchangeable_container():
    with pytest.raises(TypeError, match="cannot be changed"):
        ps.set_path({"points": (1, 2)}, "points.0", 5)


def test_with_paths_leaves_the_data_alone():
    varied = ps.with_paths(CONFIG, {"grid.scr": 5.0, "events.0.depth": 0.2})
    assert varied["grid"]["scr"] == 5.0 and varied["events"][0]["depth"] == 0.2
    assert CONFIG["grid"]["scr"] == 3.0 and CONFIG["events"][0]["depth"] == 0.5


def test_parameters_affect_nested_values():
    data = config()
    seen = []

    def evaluate(values):
        """Record the configuration the run sees."""
        seen.append((data["grid"]["scr"], data["events"][0]["depth"]))
        return {"scr_times_depth": data["grid"]["scr"] * data["events"][0]["depth"]}

    study = ps.Study(
        [ps.ModelParameter("scr", [2.0, 5.0], affects=[(data, "grid.scr")]),
         ps.ModelParameter("depth", [0.5, 2.0], default=1.0, mode="multiply", affects=[(data, "events.0.depth")])],
        evaluate,
        strategy="grid",
    )
    results = study.run()
    assert seen == [(2.0, 0.25), (2.0, 1.0), (5.0, 0.25), (5.0, 1.0)]
    assert results.evaluations[("results", "scr_times_depth")].tolist() == [0.5, 2.0, 1.25, 5.0]
    assert data == CONFIG  # restored after the study


def test_affected_values_of_nested_data():
    data = config()
    parameter = ps.ModelParameter("scr", [2.0, 5.0], affects=[(data, "grid.scr")])
    assert parameter.snapshot() == [3.0]
    assert parameter.affected_values() == {("dict", "grid.scr"): 3.0}
