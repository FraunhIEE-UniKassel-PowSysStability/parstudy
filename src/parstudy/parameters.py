"""Model parameters.

A `ModelParameter` is a declaration, not a piece of behaviour:

- `name` - identifier, used as a column in the results table;
- `values` - the values to sweep;
- `default` - optional; the value the parameter holds while *another* parameter is varied. If omitted it is the **mean of `values`**, falling back to `values[0]` when the values are not numeric;
- `affects` - optional list of `(object, "attribute")` pairs in the model that this parameter changes (for a nested dict or list, the "attribute" is a dotted path such as ``"grid.shortCircuitRatio"``, see `parstudy.paths`). parstudy records their values before the study and restores them afterwards, and (if given) reads them back on every run into `StudyResults.affected_values`.
- `mode` - how a swept value reaches the affected attributes: `"set"` writes it verbatim, `"multiply"` / `"add"` combine it with each attribute's captured baseline (so `values` are then multipliers / offsets, one sweep axis for many differently-valued objects). Only used when `auto_apply` is on.
- `auto_apply` - if true (default) and `affects` is given, the serial `Study` writes the value into every affected attribute (respecting `mode`) *before* calling `evaluate`, and restores them afterwards. Turn it off for a parameter whose model mutation `evaluate` does itself (a per-object gradient, a DSL array) while still declaring `affects` for snapshot / restore / audit.
- `affects_simulation` - a hint (parstudy only stores and exposes it) that a consumer can read to skip re-running an expensive simulation for a parameter that only changes post-processing.

A single `evaluate(values)` callable - given to the `Study` - does the remaining
parameter setting, the simulating and the result evaluation (see `parstudy.study`).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from parstudy.paths import get_path, is_path_target, set_path


class _Unset:
    """Sentinel meaning 'no value given' - distinct from None, which can be a real default."""

    _instance: _Unset | None = None

    def __new__(cls) -> _Unset:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def __repr__(self) -> str:
        return "UNSET"

    def __bool__(self) -> bool:
        return False


UNSET: Any = _Unset()


def linspace(start: float, stop: float, num: int = 5) -> list[float]:
    """`num` evenly spaced values from `start` to `stop` (inclusive), as a plain list."""
    return [float(x) for x in np.linspace(start, stop, num)]


def arange(start: float, stop: float, step: float) -> list[float]:
    """Values from `start` to `stop` (exclusive) spaced by `step`, as a plain list."""
    return [float(x) for x in np.arange(start, stop, step)]


# --------------------------------------------------------------------------- #
# reading / writing an attribute on a model object
# --------------------------------------------------------------------------- #
# PowerFactory objects use GetAttribute / SetAttribute; plain Python objects use
# getattr / setattr; nested dicts and lists (e.g. a configuration read from
# JSON) are addressed by a dotted path (see `parstudy.paths`). parstudy never
# imports PowerFactory - it just probes for the methods.


def get_attribute(obj: Any, attr: str) -> Any:
    """The value of `attr` of `obj`: `GetAttribute`, a path into a dict or list, or `getattr`."""
    if is_path_target(obj):
        return get_path(obj, attr)
    getter = getattr(obj, "GetAttribute", None)
    if callable(getter):
        return getter(attr)
    return getattr(obj, attr)


def set_attribute(obj: Any, attr: str, value: Any) -> None:
    """Set `attr` of `obj` to `value`: `SetAttribute`, a path into a dict or list, or `setattr`."""
    if is_path_target(obj):
        set_path(obj, attr, value)
        return
    setter = getattr(obj, "SetAttribute", None)
    if callable(setter):
        setter(attr, value)
    else:
        setattr(obj, attr, value)


def _object_label(obj: Any) -> str:
    for name_attr in ("loc_name", "name", "__name__"):
        value = getattr(obj, name_attr, None)
        if isinstance(value, str) and value:
            return value
    return type(obj).__name__


class ModelParameter:
    """One quantity of a simulation model that a study varies.

    Args:
        name: identifier; used as a column name in the results table.
        values: the values to sweep.
        default: the value held while another parameter is varied. Defaults to `mean(values)`, or `values[0]` if the values are not numeric.
        affects: `(object, "attribute")` pairs the parameter changes in the model. Their original values are captured when the study starts and restored when it ends (via `GetAttribute`/`SetAttribute` if the object has them, a dotted path such as ``"grid.scr"`` into a dict or list, else `getattr`/`setattr`). State that cannot be written as `(object, attribute)` - a DSL array, say - is the user's responsibility to restore.
        mode: `"set"` (default), `"multiply"` or `"add"` - how `auto_apply` combines a swept value with each affected attribute's captured baseline.
        auto_apply: if true (default), a serial `Study` writes the swept value into every `affects` target before `evaluate` runs. Set false to keep `affects` for restore/audit only and let `evaluate` do the mutation.
        affects_simulation: hint for consumers (parstudy just stores it); false marks a parameter that only influences post-processing.
    """

    def __init__(
        self,
        name: str,
        values: Sequence[Any],
        *,
        default: Any = UNSET,
        affects: Sequence[tuple[Any, str]] | None = None,
        mode: str = "set",
        auto_apply: bool = True,
        affects_simulation: bool = True,
    ) -> None:
        if mode not in ("set", "multiply", "add"):
            raise ValueError("mode must be 'set', 'multiply' or 'add'")
        self.name = name
        self.values: list[Any] = list(values)
        self._default = default
        self.affects: list[tuple[Any, str]] = [tuple(a) for a in affects] if affects else []
        self.mode = mode
        self.auto_apply = auto_apply
        self.affects_simulation = affects_simulation

    # ---- default ---------------------------------------------------- #
    @property
    def default(self) -> Any:
        if self._default is not UNSET:
            return self._default
        if not self.values:
            raise ValueError(f"parameter {self.name!r}: no values and no default")
        try:
            return float(np.mean(np.asarray(self.values, dtype=float)))
        except (TypeError, ValueError):
            return self.values[0]

    @default.setter
    def default(self, value: Any) -> None:
        self._default = value

    # ---- affected model attributes -------------------------------- #
    @property
    def range(self) -> tuple[float, float]:
        """`(min(values), max(values))` - the continuous range for samplers."""
        numeric = [float(v) for v in self.values]
        return min(numeric), max(numeric)

    def snapshot(self) -> list[Any]:
        """Current value of every affected attribute, in `affects` order."""
        return [get_attribute(obj, attr) for obj, attr in self.affects]

    def restore(self, snapshot: Sequence[Any]) -> None:
        for (obj, attr), value in zip(self.affects, snapshot):
            set_attribute(obj, attr, value)

    def combine(self, baseline: Any, value: Any) -> Any:
        """A swept `value` combined with an attribute `baseline` per `mode`."""
        if self.mode == "multiply":
            return baseline * value
        if self.mode == "add":
            return baseline + value
        return value

    def apply(self, value: Any, baseline: Sequence[Any]) -> None:
        """Write `value` (combined with `baseline` per `mode`) into every affected attribute.

        `baseline` is this parameter's `snapshot()` taken at the start of the study
        (one entry per `affects` pair). A no-op unless `auto_apply` is on.
        """
        if not self.auto_apply:
            return
        for (obj, attr), base in zip(self.affects, baseline):
            set_attribute(obj, attr, self.combine(base, value))

    def affected_values(self) -> dict[tuple[str, str], Any]:
        """`{(object_label, attribute): current value}` for every affected attribute.

        `object_label` is the object's `loc_name` / `name` / class name; distinct
        objects that share a label are disambiguated with a `#k` suffix. These
        become the `(object, attribute)` MultiIndex columns of
        `StudyResults.affected_values`.
        """
        out: dict[tuple[str, str], Any] = {}
        label_for_id: dict[int, str] = {}
        ids_per_label: dict[str, list[int]] = {}
        for obj, attr in self.affects:
            oid = id(obj)
            if oid not in label_for_id:
                base = _object_label(obj)
                seen = ids_per_label.setdefault(base, [])
                seen.append(oid)
                label_for_id[oid] = base if len(seen) == 1 else f"{base}#{len(seen) - 1}"
            out[(label_for_id[oid], attr)] = get_attribute(obj, attr)
        return out

    def __repr__(self) -> str:
        return f"ModelParameter({self.name!r}, {len(self.values)} values)"
