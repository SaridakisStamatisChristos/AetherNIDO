"""Analytic benchmark problems, not validated physical models."""
import numpy as np
from .core import Problem

def zdt1(dim=30):
    if dim < 2:
        raise ValueError("ZDT1 requires at least two variables")
    def objective(x):
        g = 1 + 9 * np.mean(x[1:])
        return np.array([x[0], g * (1 - np.sqrt(x[0] / g))])
    return Problem("zdt1", np.zeros(dim), np.ones(dim), objective, 2)

def zdt2(dim=30):
    if dim < 2:
        raise ValueError("ZDT2 requires at least two variables")
    def objective(x):
        g = 1 + 9 * np.mean(x[1:])
        return np.array([x[0], g * (1 - (x[0] / g)**2)])
    return Problem("zdt2", np.zeros(dim), np.ones(dim), objective, 2)

def dtlz2(dim=12, objectives=3):
    if not 2 <= objectives <= dim:
        raise ValueError("invalid DTLZ2 dimensions")
    def objective(x):
        g = np.sum((x[objectives-1:] - .5)**2)
        angles = x[:objectives-1] * np.pi/2
        f = []
        for i in range(objectives):
            v = (1+g)*np.prod(np.cos(angles[:objectives-i-1]))
            if i:
                v *= np.sin(angles[objectives-i-1])
            f.append(v)
        return np.array(f)
    return Problem("dtlz2", np.zeros(dim), np.ones(dim), objective, objectives)

def shifted_sphere(dim=8):
    def objective(x):
        return np.array([np.sum((x-.5)**2-10*np.cos(2*np.pi*(x-.5)))+10*dim,
                         np.sum((x-.2)**2)])
    return Problem("shifted-rastrigin-sphere", np.zeros(dim), np.ones(dim),
                   objective, 2, lambda x: np.array([x.sum()-.7*dim]))

def truss_toy(dim=8):
    return Problem("truss-toy", np.full(dim,.01), np.ones(dim),
                   lambda x: np.array([x.sum(),100/(np.sum(x*x)+1e-6)]), 2)
