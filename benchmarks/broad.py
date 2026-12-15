"""Broader qualification: selected WFG/UF/BBOB and external competitors."""
import json,platform,time
import numpy as np
from nido import Config,optimize,external_optimize,ScalarConfig,scalar_optimize,BayesianConfig,bayesian_optimize,hypervolume_2d,igd
from nido.problems import zdt1,zdt2,dtlz2
from nido.suites import wfg,uf1,uf2,bbob

def main():
    rows=[];t=np.linspace(0,1,1001);n=24;g=19;budget=n*(g+1)
    problems=[(zdt1(8),[1.1,1.1],np.c_[t,1-np.sqrt(t)]),(zdt2(8),[1.1,1.1],np.c_[t,1-t*t]),
              (uf1(8),[1.1,1.1],np.c_[t,1-np.sqrt(t)]),(uf2(8),[1.1,1.1],np.c_[t,1-np.sqrt(t)]),
              (wfg(1),[5.,7.],None),(wfg(4),[5.,7.],None)]
    for p,ref,front in problems:
        for seed in range(5):
            for alg in ("nsga2-fast","de","pymoo-nsga2","sms-emoa","rvea","mo-cma-es","pagmo-nsga2"):
                start=time.perf_counter()
                a=optimize(p,Config(n,g,seed,alg)) if alg in ("nsga2-fast","de") else external_optimize(p,alg,population=n,generations=g,seed=seed)
                if a.evaluations!=budget:raise RuntimeError("budget mismatch")
                rows.append(dict(problem=p.name,algorithm=alg,seed=seed,evaluations=budget,
                    seconds=time.perf_counter()-start,hv=hypervolume_2d(a.f,ref),
                    igd=None if front is None else igd(a.f,front)))
    for index in (1,3,8,15,21):
        for seed in range(5):
            for alg in ("cmaes","pso","jade","shade","lshade"):
                p,lo,hi=bbob(index,instance=1,dim=5)
                start=time.perf_counter()
                a=scalar_optimize(p,lo,hi,ScalarConfig(algorithm=alg,budget=512,population=24,seed=seed))
                rows.append(dict(problem=f"bbob-{index}",algorithm=alg,seed=seed,evaluations=a.evaluations,
                    seconds=time.perf_counter()-start,value=a.value))
    ref=np.abs(np.random.default_rng(2026).normal(size=(1000,3)));ref/=np.linalg.norm(ref,axis=1)[:,None]
    p=dtlz2(5,3)
    for seed in range(5):
        for alg in ("parego","mc-ehvi"):
            start=time.perf_counter()
            a=bayesian_optimize(p,BayesianConfig(budget=60,initial=12,pool=128,seed=seed,acquisition=alg),reference=[3,3,3])
            rows.append(dict(problem="dtlz2-3-bo",algorithm=alg,seed=seed,evaluations=a.evaluations,
                             seconds=time.perf_counter()-start,igd=igd(a.f,ref)))
    import pymoo,deap,pygmo,ioh
    print(json.dumps(dict(platform=platform.platform(),python=platform.python_version(),numpy=np.__version__,
                          versions={"pymoo":pymoo.__version__,"deap":deap.__version__,"pygmo":pygmo.__version__},
                          records=rows),indent=2,allow_nan=False))

if __name__=="__main__":main()
