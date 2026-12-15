"""Permutation-native multiobjective search (e.g. sequencing and routing)."""
from dataclasses import dataclass
from typing import Callable
import numpy as np
from .core import Config,Result,survival,ranks_and_fronts,crowding

@dataclass(frozen=True)
class PermutationProblem:
    name: str
    size: int
    objective: Callable
    n_objectives: int=2
    constraints: Callable|None=None
    directions: tuple[int,...]=()

    def __post_init__(self):
        if self.size<2 or self.n_objectives<2:raise ValueError("invalid permutation problem")
        d=self.directions or (1,)*self.n_objectives
        if len(d)!=self.n_objectives or any(v not in (-1,1) for v in d):raise ValueError("invalid objective directions")
        object.__setattr__(self,"directions",tuple(d))

def order_crossover(a,b,rng):
    n=len(a)
    start,end=sorted(rng.choice(n,2,replace=False))
    end+=1
    child=np.full(n,-1,dtype=int);child[start:end]=a[start:end]
    used=set(child[start:end])
    available=[v for v in np.r_[b[end:],b[:end]] if v not in used]
    slots=np.r_[np.arange(end,n),np.arange(start)]
    child[slots]=available
    return child

def optimize_permutation(problem,cfg=Config()):
    if cfg.algorithm not in ("nsga2","nsga2-fast","random"):
        raise ValueError("permutation strategy must be nsga2, nsga2-fast or random")
    rng=np.random.default_rng(cfg.seed);n=cfg.population
    x=np.stack([rng.permutation(problem.size) for _ in range(n)])
    def evaluate(z):
        f=[];v=[]
        for row in z:
            a=np.asarray(problem.objective(tuple(int(q) for q in row)),float)
            g=np.asarray(problem.constraints(tuple(int(q) for q in row)) if problem.constraints else [],float)
            if a.shape!=(problem.n_objectives,) or g.ndim!=1 or not np.isfinite(a).all() or not np.isfinite(g).all():
                raise ValueError("invalid permutation evaluation")
            cv=float(np.maximum(g,0).sum())
            if not np.isfinite(cv):raise ValueError("constraint overflow")
            f.append(a*problem.directions);v.append(cv)
        return np.stack(f),np.asarray(v)
    f,cv=evaluate(x)
    from .archive import ParetoArchive
    archive=ParetoArchive() if cfg.archive else None
    if archive:archive.add(x,f,cv)
    for _ in range(cfg.generations):
        rank,fronts=ranks_and_fronts(f,cv);dist=np.zeros(n)
        for idx in fronts:dist[idx]=crowding(f,idx)
        def parent():
            a,b=rng.integers(n,size=2)
            return x[a] if (rank[a],-dist[a])<(rank[b],-dist[b]) else x[b]
        children=[]
        for j in range(n):
            if cfg.algorithm=="random":
                child=rng.permutation(problem.size)
            else:
                a,b=parent(),parent()
                child=order_crossover(a,b,rng) if rng.random()<cfg.crossover else a.copy()
                if rng.random()<(cfg.mutation if cfg.mutation is not None else .3):
                    i,k=rng.choice(problem.size,2,replace=False)
                    child[i],child[k]=child[k],child[i]
            children.append(child)
        y=np.stack(children);fy,cy=evaluate(y)
        if archive:archive.add(y,fy,cy)
        x,f,cv=survival(np.vstack((x,y)),np.vstack((f,fy)),np.r_[cv,cy],n)
    if archive:
        x,f,cv=archive.data;idx=np.arange(len(x))
    else:_,fronts=ranks_and_fronts(f,cv);idx=fronts[0]
    return Result(x[idx].astype(int),f[idx]*problem.directions,cv[idx],n*(cfg.generations+1),cfg.generations)
