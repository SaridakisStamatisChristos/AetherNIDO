"""Optional established third-party algorithm adapters, not native claims.

Currently unconstrained problems only. All adapters operate on normalized
coordinates, use exact population budgets, and return final population fronts.
"""
from threading import Lock
import random
import numpy as np
from .core import evaluate,Result
from .archive import nondominated_indices
from .advanced import reference_directions

_DEAP_LOCK=Lock()

def external_optimize(problem,algorithm,*,population=32,generations=20,seed=42):
    if (problem.constraints is not None or problem.joint is not None or problem.batch is not None
        or population<4 or generations<0):
        raise ValueError("external mode requires unconstrained problem and valid population")
    d=len(problem.lower);m=problem.n_objectives
    width=problem.upper-problem.lower
    budget=population*(generations+1)
    def assess(z):return evaluate(problem,problem.lower+np.asarray(z)*width)[0]
    if algorithm in ("sms-emoa","rvea","pymoo-nsga2"):
        from pymoo.core.problem import Problem as Base
        from pymoo.optimize import minimize
        from pymoo.algorithms.moo.sms import SMSEMOA
        from pymoo.algorithms.moo.rvea import RVEA
        from pymoo.algorithms.moo.nsga2 import NSGA2
        class Wrapper(Base):
            def __init__(self):
                super().__init__(n_var=d,n_obj=m,xl=np.zeros(d),xu=np.ones(d))
                self.calls=0
            def _evaluate(self,X,out,*args,**kwargs):
                self.calls+=len(X)
                out["F"]=assess(X)
        w=Wrapper()
        if algorithm=="sms-emoa":
            a=SMSEMOA(pop_size=population,n_offsprings=population,eliminate_duplicates=False)
        elif algorithm=="rvea":
            a=RVEA(reference_directions(m,population),pop_size=population,n_offsprings=population,eliminate_duplicates=False)
        else:
            a=NSGA2(pop_size=population,n_offsprings=population,eliminate_duplicates=False)
        res=minimize(w,a,("n_gen",generations+1),seed=seed,verbose=False)
        x,f=res.pop.get("X","F")
        count=w.calls
        if count!=res.algorithm.evaluator.n_eval:raise RuntimeError("pymoo counter mismatch")
    elif algorithm=="mo-cma-es":
        from deap import base,cma
        class Fitness(base.Fitness):weights=(-1.,)*m
        class Individual(list):
            def __init__(self,values):
                super().__init__(np.clip(values,0,1).tolist())
                self.fitness=Fitness()
        rng=np.random.default_rng(seed)
        pop=[Individual(x) for x in rng.random((population,d))]
        def evaluate_pop(rows):
            for ind,f in zip(rows,assess(rows)):ind.fitness.values=tuple(f)
        evaluate_pop(pop)
        count=population
        # DEAP 1.x uses process-global NumPy/Python RNG state. Serialize our
        # adapter and restore state; callers must not use that RNG concurrently.
        with _DEAP_LOCK:
            old=np.random.get_state();old_py=random.getstate()
            try:
                np.random.seed(seed);random.seed(seed)
                strategy=cma.StrategyMultiObjective(pop,.2,mu=population,lambda_=population)
                for _ in range(generations):
                    offspring=strategy.generate(Individual)
                    evaluate_pop(offspring);count+=len(offspring)
                    strategy.update(offspring)
                x=np.array(strategy.parents);f=np.array([i.fitness.values for i in strategy.parents])
            finally:
                np.random.set_state(old);random.setstate(old_py)
    elif algorithm=="pagmo-nsga2":
        import pygmo as pg
        if population<8 or population%4:raise ValueError("pagmo population must be multiple of four >=8")
        class UDP:
            def fitness(self,x):return assess(np.asarray(x)[None,:])[0].tolist()
            def get_bounds(self):return ([0.]*d,[1.]*d)
            def get_nobj(self):return m
        pop=pg.population(pg.problem(UDP()),size=population,seed=seed)
        if generations:
            pop=pg.algorithm(pg.nsga2(gen=generations,cr=.9,eta_c=15,m=1/d,eta_m=20,seed=seed)).evolve(pop)
        x,f,count=pop.get_x(),pop.get_f(),pop.problem.get_fevals()
    else:raise ValueError("unknown external algorithm")
    if count!=budget:raise RuntimeError(f"budget mismatch: {count} != {budget}")
    cv=np.zeros(len(x));idx=nondominated_indices(f,cv)
    return Result(problem.lower+np.asarray(x)[idx]*width,np.asarray(f)[idx]*problem.directions,
                  cv[idx],count,generations)
