"""Matched low-evaluation-budget test of sequential EHVI.

All methods return historical nondominated designs, not only the last
population. Model fitting time is included; analytic objectives are cheap,
so this experiment does not establish wall-clock superiority for expensive simulators.
"""
import json
import platform
import time
import numpy as np
from nido import BayesianConfig, bayesian_optimize, Config, optimize, hypervolume_2d, igd
from nido.problems import zdt1,zdt2

def main():
    rows=[]
    t=np.linspace(0,1,1001)
    budget=48
    for name,make,y in [("zdt1",zdt1,1-np.sqrt(t)),("zdt2",zdt2,1-t*t)]:
        reference=np.column_stack((t,y))
        for seed in range(5):
            p=make(4)
            for algorithm in ("bayes-ehvi","nsga2","de","random"):
                start=time.perf_counter()
                if algorithm=="bayes-ehvi":
                    result=bayesian_optimize(p,BayesianConfig(budget=budget,initial=12,pool=256,seed=seed),
                                             reference=[1.1,10.1])
                else:
                    result=optimize(p,Config(population=12,generations=3,seed=seed,
                                             algorithm=algorithm,archive=True))
                elapsed=time.perf_counter()-start
                if result.evaluations!=budget:
                    raise RuntimeError("evaluation budget mismatch")
                f=result.f[result.feasible]
                rows.append(dict(problem=name,algorithm=algorithm,seed=seed,
                                 evaluations=budget,seconds=elapsed,
                                 hv=hypervolume_2d(f,[1.1,1.1]),igd=igd(f,reference)))
    print(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,
                          platform=platform.platform(),records=rows),indent=2,allow_nan=False))

if __name__=="__main__":
    main()
