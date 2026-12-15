"""Typed mixed design spaces and scenario-based robust objectives."""
from dataclasses import dataclass
from typing import Callable, Any
import numpy as np
from .core import Problem,Config,optimize
from .archive import ParetoArchive

@dataclass(frozen=True)
class Variable:
    name: str
    kind: str = "real"
    lower: float = 0.
    upper: float = 1.
    choices: tuple = ()

    def __post_init__(self):
        if not self.name or self.kind not in ("real","integer","binary","categorical"):
            raise ValueError("invalid variable")
        if self.kind in ("real","integer"):
            if not np.isfinite([self.lower,self.upper]).all() or self.lower>=self.upper:
                raise ValueError("invalid bounds")
            if self.kind=="integer" and (int(self.lower)!=self.lower or int(self.upper)!=self.upper):
                raise ValueError("integer bounds required")
            if self.kind=="integer" and max(abs(self.lower),abs(self.upper))>2**52:
                raise ValueError("integer range exceeds exact float representation")
        elif self.kind=="categorical":
            if len(self.choices)<2 or len(set(self.choices))!=len(self.choices):
                raise ValueError("distinct categorical choices required")

    def decode(self,z):
        z=float(np.clip(z,0,1))
        if self.kind=="real":
            return float(self.lower+z*(self.upper-self.lower))
        if self.kind=="integer":
            n=int(self.upper-self.lower)+1
            return int(self.lower)+min(int(z*n),n-1)
        if self.kind=="binary":
            return int(z>=.5)
        return self.choices[min(int(z*len(self.choices)),len(self.choices)-1)]

@dataclass(frozen=True)
class MixedProblem:
    name: str
    variables: tuple[Variable,...]
    objective: Callable[[dict[str,Any]],Any]
    n_objectives: int
    constraints: Callable | None = None
    equalities: Callable | None = None
    equality_tolerance: float = 1e-6
    directions: tuple[int,...] = ()
    revision: str = "1"

    def __post_init__(self):
        if not self.variables or len({v.name for v in self.variables})!=len(self.variables):
            raise ValueError("unique variables required")
        if not np.isfinite(self.equality_tolerance) or self.equality_tolerance<0:
            raise ValueError("invalid equality tolerance")

    def decode(self,x):
        if len(x)!=len(self.variables):
            raise ValueError("design dimension mismatch")
        return {v.name:v.decode(z) for v,z in zip(self.variables,x)}

    def continuous(self):
        def joint(z):
            d=self.decode(z)
            g=list(self.constraints(d)) if self.constraints else []
            if self.equalities:
                g.extend(abs(v)-self.equality_tolerance for v in self.equalities(d))
            return self.objective(d),g
        # The revision captures the design-space semantics as well as caller version.
        return Problem(self.name,np.zeros(len(self.variables)),np.ones(len(self.variables)),
                       lambda z:joint(z)[0],self.n_objectives, directions=self.directions,
                       revision=self.revision+":"+repr((self.variables,self.equality_tolerance)),
                       joint=joint)

@dataclass
class MixedResult:
    designs: list[dict]
    f: np.ndarray
    violation: np.ndarray
    evaluations: int

def optimize_mixed(problem,cfg=Config(),**kwargs):
    r=optimize(problem.continuous(),cfg,**kwargs)
    # Deduplicate decoded designs, not only their latent vectors.
    unique={}
    for i,x in enumerate(r.x):
        d=problem.decode(x)
        unique.setdefault(tuple(d.items()),(d,i))
    rows=list(unique.values())
    idx=[i for _,i in rows]
    return MixedResult([d for d,_ in rows],r.f[idx],r.violation[idx],r.evaluations)

def robust_problem(name,lower,upper,simulator,scenarios,n_objectives,*,mode="worst",
                   directions=(),risk=1.,revision):
    """Fixed scenario ensemble; robust residual is worst across all scenarios.

    Each simulator(x, scenario) returns objective vector and residual vector.
    Modes: worst in minimization space, mean, or mean + risk*std.
    Budget counts designs; physical calls = designs * scenario count.
    """
    scenarios=tuple(scenarios)
    d=np.asarray(directions or (1,)*n_objectives)
    if not scenarios or mode not in ("worst","mean","mean_std") or not np.isfinite(risk) or risk<0:
        raise ValueError("invalid robust configuration")
    def joint(x):
        records=[simulator(x.copy(),s) for s in scenarios]
        f=np.stack([a for a,_ in records])*d
        g=np.stack([b for _,b in records])
        if not np.isfinite(f).all() or not np.isfinite(g).all():
            raise ValueError("nonfinite scenario")
        if mode=="worst":
            y=f.max(axis=0)
        elif mode=="mean":
            y=f.mean(axis=0)
        else:
            y=f.mean(axis=0)+risk*f.std(axis=0)
        return y*d,g.max(axis=0)
    return Problem(name,lower,upper,lambda x:joint(x)[0],n_objectives,directions=tuple(d),
                   revision=revision+":"+repr((scenarios,mode,risk)),joint=joint)
