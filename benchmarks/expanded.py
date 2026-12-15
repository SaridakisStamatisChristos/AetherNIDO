"""Fixed-budget constrained and three-objective Bayesian qualification.

Preserve infeasible outcomes as explicit finite constraint metrics, not
fabricated objective scores. IGD is null if no feasible point was evaluated.
"""
import json
import platform
import time
import numpy as np
from nido import Problem,Config,optimize,BayesianConfig,bayesian_optimize,igd,hypervolume_2d
from nido.problems import dtlz2

def constrained():
    return Problem("constrained-line",[0,0],[1,1],
        lambda x:[x[0]+x[1]**2,1-x[0]+x[1]**2],2,
        lambda x:[.3-x[0],x[0]-.7])

def main():
    rows=[]
    t=np.linspace(.3,.7,501)
    reference=np.column_stack((t,1-t))
    sphere=np.abs(np.random.default_rng(2026).normal(size=(1000,3)))
    sphere/=np.linalg.norm(sphere,axis=1)[:,None]
    for name,p,front,ref in [("constrained-line",constrained(),reference,[1.1,1.1]),
                               ("dtlz2-3",dtlz2(5,3),sphere,None)]:
        for seed in range(5):
            for alg in ("bayes","nsga2","nsga2-fast","nsga3","de","random"):
                start=time.perf_counter()
                if alg=="bayes":
                    a=bayesian_optimize(p,BayesianConfig(budget=60,initial=12,pool=256,seed=seed),reference=ref)
                else:
                    a=optimize(p,Config(population=12,generations=4,algorithm=alg,seed=seed,archive=True))
                if a.evaluations!=60:
                    raise RuntimeError("evaluation budget mismatch")
                f=a.f[a.feasible]
                rows.append(dict(problem=name,algorithm=alg,seed=seed,evaluations=60,
                    seconds=time.perf_counter()-start,feasible=bool(len(f)),
                    violation=float(a.violation.min()),hv=hypervolume_2d(f,ref) if ref else None,
                    igd=igd(f,front) if len(f) else None))
    print(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,
                          platform=platform.platform(),records=rows),indent=2,allow_nan=False))

if __name__=="__main__":
    main()
