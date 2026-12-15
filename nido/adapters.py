"""One-call bridge for deterministic scientific simulators."""
from collections.abc import Mapping, Callable
import numpy as np
from .core import Problem

def simulator_problem(name, lower, upper, simulator: Callable, objectives,
                      constraints=(), directions=(), *, revision):
    """Simulator(x) -> mapping of scalar metric names to values.

    Constraint metrics are residuals, not booleans. A nonpositive residual
    is feasible; scale each residual to a comparable dimensionless quantity.
    Revision must identify the simulator and metric semantics for resumption.
    """
    objectives, constraints = tuple(objectives),tuple(constraints)
    keys=objectives+constraints
    if len(set(keys))!=len(keys) or not all(isinstance(k,str) and k for k in keys):
        raise ValueError("metric names must be distinct nonempty strings")
    if not isinstance(revision,str) or not revision:
        raise ValueError("a simulator revision is required")
    def joint(x):
        values=simulator(x)
        if not isinstance(values,Mapping):
            raise ValueError("simulator must return a metric mapping")
        try:
            return np.array([values[k] for k in objectives],float),np.array([values[k] for k in constraints],float)
        except KeyError as exc:
            raise ValueError(f"missing simulator metric: {exc}") from exc
    return Problem(name,lower,upper,lambda x:joint(x)[0],len(objectives),
                   lambda x:joint(x)[1],tuple(directions),revision+":"+repr(keys),joint)
