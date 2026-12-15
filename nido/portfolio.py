"""Budget-conserving adaptive evolutionary/Bayesian search portfolio."""
from dataclasses import dataclass
import numpy as np
from .core import Config,Result,evaluate,offspring,survival
from .archive import ParetoArchive
from .metrics import hypervolume_2d
from .advanced import surrogate_candidates

@dataclass(frozen=True)
class PortfolioConfig:
    budget: int=1000
    population: int=32
    seed: int=42
    exploration: float=.5
    restart_after: int=5
    arms: tuple[str,...]=("nsga2-fast","de","surrogate","random")

    def __post_init__(self):
        allowed={"nsga2-fast","nsga2","de","surrogate","random","bayes"}
        if not 4<=self.population<=self.budget or not self.arms or len(set(self.arms))!=len(self.arms) or not set(self.arms)<=allowed:
            raise ValueError("invalid portfolio")
        if self.restart_after<1 or not np.isfinite(self.exploration) or self.exploration<0:
            raise ValueError("invalid exploration or restart")

@dataclass
class PortfolioResult:
    result: Result
    history: list[dict]
    allocations: dict[str,int]

def optimize_portfolio(problem,cfg=PortfolioConfig(),*,observer=None):
    """UCB operator allocation, shared population and historical archive.

    Reward is improvement in fixed-reference dominated coverage. Reference
    and objective scale are frozen from initial population. For >2 objectives
    coverage is a deterministic Monte Carlo estimate, not exact hypervolume.
    """
    rng=np.random.default_rng(cfg.seed)
    d=len(problem.lower);n=cfg.population
    width=problem.upper-problem.lower
    x=rng.random((n,d))
    def assess(z): return evaluate(problem,problem.lower+z*width)
    f,cv=assess(x)
    archive=ParetoArchive();archive.add(x,f,cv)
    scale=np.maximum(np.max(np.abs(f),axis=0),1e-300)
    sf=f/scale
    lo=sf.min(axis=0)-.2
    ref=sf.max(axis=0)+.2
    samples=lo+(ref-lo)*rng.random((512,problem.n_objectives))
    def score():
        _,af,av=archive.data
        if not np.any(av==0): return -float(np.min(av)/(1+np.min(av)))
        ff=af/scale
        if problem.n_objectives==2:
            return hypervolume_2d(ff,ref)
        covered=np.zeros(len(samples),bool)
        for q in ff: covered|=np.all(q<=samples,axis=1)
        return float(covered.mean())
    previous=score();stagnant=0;count=n
    observed_x,observed_f,observed_cv=x.copy(),f.copy(),cv.copy()
    calls={a:0 for a in cfg.arms};reward={a:0. for a in cfg.arms}
    allocations={a:0 for a in cfg.arms};history=[]
    while count<cfg.budget:
        unseen=[a for a in cfg.arms if not calls[a]]
        if unseen: arm=unseen[0]
        elif stagnant>=cfg.restart_after and "random" in calls:
            arm="random";stagnant=0
        else:
            arm=max(cfg.arms,key=lambda a:reward[a]/calls[a]+cfg.exploration*np.sqrt(np.log(1+sum(calls.values()))/calls[a]))
        k=min(n,cfg.budget-count)
        if arm=="bayes":
            from .hybrid import propose_bayesian
            y=propose_bayesian(observed_x,observed_f,observed_cv,k,rng)
        else:
            y=offspring(x,f,cv,Config(population=n,algorithm=arm),rng)[:k]
        fy,cy=assess(y);count+=len(y)
        if "bayes" in calls:
            observed_x=np.vstack((observed_x,y));observed_f=np.vstack((observed_f,fy));observed_cv=np.r_[observed_cv,cy]
        archive.add(y,fy,cy)
        x,f,cv=survival(np.vstack((x,y)),np.vstack((f,fy)),np.r_[cv,cy],n)
        current=score()
        gain=max(0.,current-previous)
        reward[arm]+=gain;calls[arm]+=1;allocations[arm]+=len(y)
        stagnant=stagnant+1 if gain<=1e-12 else 0
        history.append(dict(evaluations=count,arm=arm,reward=gain,score=current,
                            diversity=float(np.mean(np.std(x,axis=0))),archive_size=len(archive.data[0])))
        if observer is not None:observer(dict(history[-1]))
        previous=current
    ax,af,av=archive.data
    return PortfolioResult(Result(problem.lower+ax*width,af*problem.directions,av,count,len(history)),history,allocations)
