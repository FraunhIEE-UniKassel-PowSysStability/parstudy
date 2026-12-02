"""Values in nested, JSON-like data, addressed by a dotted path.

Simulation configurations are often nested dicts and lists, read from JSON or
YAML. A path names one value in them: ``"grid.shortCircuitRatio"``, or
``"events.0.retainedVoltage"`` (a part made of digits indexes a list). A
`ModelParameter` can affect such a value directly - ``affects=[(config,
"grid.shortCircuitRatio")]`` - and `with_paths` builds a varied copy, e.g. in
`evaluate` for a model that is validated or immutable, or for parallel runs.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, MutableMapping, MutableSequence, Sequence
from typing import Any

__all__ = ["get_path", "is_path_target", "set_path", "with_paths"]


def is_path_target(obj: Any) -> bool:
    """Whether `obj` is addressed by paths: a mapping or a list (not a string)."""
    return isinstance(obj, (Mapping, MutableSequence))


def _keys(path: str) -> list[str | int]:
    """The parts of `path`; digits index lists."""
    if not path:
        raise KeyError("empty path")
    return [int(part) if part.isdigit() else part for part in path.split(".")]


def _step(node: Any, key: str | int, path: str, where: str) -> Any:
    """The value at `key` of `node`, with an error that names `path` and `where`."""
    if isinstance(key, int) and isinstance(node, Sequence) and not isinstance(node, str):
        if not -len(node) <= key < len(node):
            raise KeyError(f"{path!r}: {where} has no item {key} (length {len(node)})")
        return node[key]
    if isinstance(node, Mapping):
        if key not in node:
            raise KeyError(f"{path!r}: {where} has no key {key!r}; keys: {sorted(map(str, node))}")
        return node[key]
    raise KeyError(f"{path!r}: {where} is {type(node).__name__}, not a mapping or a list")


def get_path(data: Any, path: str) -> Any:
    """The value at `path` in `data`.

    Raises:
        KeyError: if a part of the path does not exist.
    """
    node = data
    keys = _keys(path)
    for i, key in enumerate(keys):
        node = _step(node, key, path, ".".join(map(str, keys[:i])) or "the data")
    return node


def set_path(data: Any, path: str, value: Any) -> None:
    """Set the existing value at `path` in `data` to `value`, in place.

    Only existing values are set, so a misspelt path is an error rather
    than a new, unused key.

    Raises:
        KeyError: if a part of the path does not exist.
        TypeError: if the container holding the value cannot be changed.
    """
    keys = _keys(path)
    parent = get_path(data, ".".join(map(str, keys[:-1]))) if len(keys) > 1 else data
    where = ".".join(map(str, keys[:-1])) or "the data"
    _step(parent, keys[-1], path, where)  # exists
    if not isinstance(parent, (MutableMapping, MutableSequence)):
        raise TypeError(f"{path!r}: {where} is {type(parent).__name__}, which cannot be changed")
    parent[keys[-1]] = value


def with_paths(data: Any, values: Mapping[str, Any]) -> Any:
    """A deep copy of `data` with each path in `values` set to its value.

    Raises:
        KeyError: if a path does not exist.
    """
    varied = copy.deepcopy(data)
    for path, value in values.items():
        set_path(varied, path, value)
    return varied
