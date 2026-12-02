"""parstudy - parameter and variant studies for simulation models, independent of the backend.

Declare each quantity to vary as a `ModelParameter` (`name`, `values`, an optional
`default` and an optional list of model attributes it `affects`). Give a `Study`
one `evaluate(values)` callable that sets the parameters, simulates and reduces the
output to `(evaluated, raw)`. `Study.run()` sweeps the parameters (one-at-a-time by
default), restores the affected model attributes afterwards, and returns a
`StudyResults` with a MultiIndex table plus correlation, regression, Sobol indices
and plotting helpers.

The core runs on numpy + pandas alone. `plot*` needs matplotlib (`parstudy[viz]`),
`sobol(...)` needs scipy (`parstudy[sampling]`), `run(parallel=...)` needs joblib
(`parstudy[parallel]`).
"""

from parstudy.parameters import UNSET, ModelParameter, arange, linspace
from parstudy.paths import get_path, set_path, with_paths
from parstudy.results import RunRecord, StudyResults, diff
from parstudy.strategies import (
    FromDesign,
    LatinHypercube,
    Sobol,
    from_design,
    grid,
    latin_hypercube,
    one_at_a_time,
    sobol,
)
from parstudy.study import RunContext, Study

__version__ = "0.2.0"

__all__ = [
    "UNSET",
    "FromDesign",
    "LatinHypercube",
    "ModelParameter",
    "RunContext",
    "RunRecord",
    "Sobol",
    "Study",
    "StudyResults",
    "arange",
    "diff",
    "from_design",
    "get_path",
    "grid",
    "latin_hypercube",
    "linspace",
    "one_at_a_time",
    "set_path",
    "sobol",
    "with_paths",
]
