from .core import Problem, Config, Result, optimize
from .metrics import hypervolume_2d, igd
__all__ = ["Problem", "Config", "Result", "optimize", "hypervolume_2d", "igd"]
from .adapters import simulator_problem
__all__.append("simulator_problem")
