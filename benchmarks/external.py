"""Pinned pymoo NSGA-II versus native NSGA-II, final-population contract."""
import json
import platform
import time
import numpy as np
import pymoo
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.core.problem import Problem as PymooProblem
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.optimize import minimize
from nido import Config,optimize,hypervolume_2d,igd
from nido.problems import zdt1,zdt2

class Wrapper(PymooProblem):
    def __init__(self,p):
        super().__init__(n_var=len(p.lower),n_obj=p.n_objectives,xl=p.lower,xu=p.upper)
        self.problem=p
        self.calls=0
    def _evaluate(self,X,out,*args,**kwargs):
        self.calls+=len(X)
        out["F"]=np.stack([self.problem.objective(x) for x in X])

def main():
    rows=[]
    n,g,dim=60,40,8
    budget=n*(g+1)
    t=np.linspace(0,1,1001)
    for name,make,y in [("zdt1",zdt1,1-np.sqrt(t)),("zdt2",zdt2,1-t*t)]:
        ref=np.column_stack((t,y))
        for seed in range(5):
            p=make(dim)
            for algorithm in ("native-nsga2","native-nsga2-fast","pymoo-nsga2"):
                start=time.perf_counter()
                if algorithm.startswith("native-"):
                    result=optimize(p,Config(n,g,seed,algorithm.removeprefix("native-")))
                    f,count=result.f,result.evaluations
                else:
                    w=Wrapper(p)
                    result=minimize(w,NSGA2(pop_size=n,n_offsprings=n,
                        crossover=SBX(prob=.9,eta=15),mutation=PM(prob=1.,prob_var=1/dim,eta=20),
                        eliminate_duplicates=False),("n_gen",g+1),seed=seed,verbose=False)
                    f,count=result.F,w.calls
                    if count!=result.algorithm.evaluator.n_eval:
                        raise RuntimeError("pymoo evaluator mismatch")
                elapsed=time.perf_counter()-start
                if count!=budget:
                    raise RuntimeError(f"budget mismatch: {count} != {budget}")
                rows.append(dict(problem=name,algorithm=algorithm,seed=seed,evaluations=count,
                                 seconds=elapsed,hv=hypervolume_2d(f,[1.1,1.1]),igd=igd(f,ref)))
    print(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,pymoo=pymoo.__version__,
                          platform=platform.platform(),records=rows),indent=2,allow_nan=False))

if __name__=="__main__":
    main()
