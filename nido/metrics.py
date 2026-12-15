"""Minimization metrics; callers transform maximization objectives first."""
import numpy as np

def hypervolume_2d(points, reference):
    """Exact dominated area relative to a finite reference point."""
    p = np.asarray(points, float)
    ref = np.asarray(reference, float)
    if p.ndim != 2 or p.shape[1] != 2 or ref.shape != (2,):
        raise ValueError("expected Nx2 points and two-dimensional reference")
    if not np.isfinite(p).all() or not np.isfinite(ref).all():
        raise ValueError("nonfinite metric input")
    p = p[np.all(p <= ref, axis=1)]
    height = ref[1]
    area = 0.
    for a, b in p[np.argsort(p[:, 0], kind="stable")]:
        if b < height:
            area += (ref[0] - a) * (height - b)
            height = b
    return float(area)

def igd(points, reference):
    """Mean distance from each reference point to the nearest candidate."""
    p, r = np.asarray(points, float), np.asarray(reference, float)
    if p.ndim != 2 or r.ndim != 2 or p.shape[1] != r.shape[1] or not len(r):
        raise ValueError("incompatible reference front")
    if not np.isfinite(p).all() or not np.isfinite(r).all():
        raise ValueError("nonfinite metric input")
    if not len(p):
        return float("inf")
    return float(np.mean([np.min(np.linalg.norm(p - q, axis=1)) for q in r]))
