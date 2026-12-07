# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
version numbers follow [Semantic Versioning](https://semver.org/).

## [0.3.0] - 2026-12-07

### Added

- `StudyResults.correlation()` and `StudyResults.regression()` take `metrics=` (one name or a list, in that order; default: all metrics) and `numeric_only=True` (leave out boolean metrics such as status flags), like `plot(metrics=...)`.
- `StudyResults.regression(value="slope" | "intercept" | "r_squared")` returns a wide parameter x metric table of that quantity instead of the long format.
- Nested, JSON-like data (dicts and lists, e.g. a configuration read from JSON or YAML): `affects=[(config, "grid.shortCircuitRatio")]` addresses a value by a dotted path (a part of digits indexes a list), with the same snapshot, `mode` and restore as object attributes. `get_path`, `set_path` and `with_paths` (a varied deep copy, e.g. for a validated or immutable model, or parallel runs) work on such data directly; a path must name an existing value.

## [0.2.0] - 2026-09-14

Initial public release.
