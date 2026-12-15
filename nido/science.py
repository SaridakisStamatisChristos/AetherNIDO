"""Experimental design, sensitivity, calibration and multi-fidelity screening."""
from dataclasses import dataclass
import numpy as np
from .core import Problem,Config,optimize,evaluate,Result
from .scalar import ScalarConfig,scalar_optimize
from .archive import ParetoArchive
from .bayesian import GaussianProcess

def latin_hypercube(n,dim,seed=42):
    if n<1 or dim<1: raise ValueError("positive sample and dimension required")
    rng=np.random.default_rng(seed)
    return np.column_stack([(rng.permutation(n)+rng.random(n))/n for _ in range(dim)])

def sensitivity(simulator,lower,upper,*,samples=512,seed=42):
    """Jansen total-effect and first-order Sobol estimates for independent uniforms.

    Counts (dim+2)*samples scalar simulator calls. Estimates may lie outside
    [0,1] at finite sample size; report them rather than clipping.
    """
    lo,hi=np.asarray(lower,float),np.asarray(upper,float)
    if lo.ndim!=1 or hi.shape!=lo.shape or not len(lo) or not np.isfinite([lo,hi]).all() or not np.all(lo<hi) or samples<2:
        raise ValueError("invalid sensitivity domain")
    rng=np.random.default_rng(seed)
    a=lo+rng.random((samples,len(lo)))*(hi-lo)
    b=lo+rng.random(a.shape)*(hi-lo)
    def assess(z):
        f=np.asarray([simulator(row) for row in z],float)
        if f.shape!=(samples,) or not np.isfinite(f).all(): raise ValueError("finite scalar required")
        return f
    fa,fb=assess(a),assess(b)
    variance=np.var(np.r_[fa,fb],ddof=1)
    if variance<=0: raise ValueError("zero output variance")
    first=[];total=[]
    for j in range(len(lo)):
        c=a.copy();c[:,j]=b[:,j];fc=assess(c)
        total.append(float(np.mean((fa-fc)**2)/(2*variance)))
        first.append(float(1-np.mean((fb-fc)**2)/(2*variance)))
    return dict(first=first,total=total,variance=float(variance),evaluations=(len(lo)+2)*samples)

def identify(simulator,observed,lower,upper,*,weights=None,cfg=ScalarConfig()):
    """Bounded weighted least-squares parameter identification."""
    obs=np.asarray(observed,float)
    w=np.ones_like(obs) if weights is None else np.asarray(weights,float)
    if obs.shape!=w.shape or not obs.size or not np.isfinite(obs).all() or not np.isfinite(w).all() or np.any(w<0) or not np.any(w>0):
        raise ValueError("invalid observations or weights")
    def objective(x):
        p=np.asarray(simulator(x),float)
        if p.shape!=obs.shape: raise ValueError("prediction shape mismatch")
        return np.sum(w*(p-obs)**2)
    return scalar_optimize(objective,lower,upper,cfg)

def cross_validate_gp(x,y,*,folds=5,seed=42):
    """Out-of-fold RMSE model selection: constant, linear, or RBF GP."""
    x,y=np.asarray(x,float),np.asarray(y,float)
    if x.ndim!=2 or y.shape!=(len(x),) or not 2<=folds<=len(x) or not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("invalid CV dataset")
    rng=np.random.default_rng(seed)
    errors={k:[] for k in ("constant","linear","gp")}
    for test in np.array_split(rng.permutation(len(x)),folds):
        train=np.setdiff1d(np.arange(len(x)),test)
        linear=np.linalg.lstsq(np.c_[np.ones(len(train)),x[train]],y[train],rcond=None)[0]
        predictions={"constant":np.full(len(test),y[train].mean()),
                     "linear":np.c_[np.ones(len(test)),x[test]]@linear,
                     "gp":GaussianProcess().fit(x[train],y[train]).predict(x[test])[0]}
        for k,p in predictions.items(): errors[k].extend((p-y[test])**2)
    scores={k:float(np.sqrt(np.mean(v))) for k,v in errors.items()}
    return dict(best=min(scores,key=scores.get),rmse=scores)

@dataclass
class FidelityResult:
    result: Result
    low_evaluations: int
    high_evaluations: int

def multifidelity(low,high,*,low_budget=256,high_budget=32,seed=42):
    """Low-fidelity screening, then high-fidelity confirmation only.

    No low-fidelity predictions enter returned objectives. Uses diversity
    selection in normalized objective space plus a random exploration reserve.
    No guarantee that the low-fidelity Pareto front transfers.
    """
    if low.n_objectives!=high.n_objectives or low.directions!=high.directions or not np.array_equal(low.lower,high.lower) or not np.array_equal(low.upper,high.upper):
        raise ValueError("fidelity contracts differ")
    if not 4<=high_budget<=low_budget: raise ValueError("invalid fidelity budgets")
    rng=np.random.default_rng(seed)
    width=low.upper-low.lower
    x=low.lower+latin_hypercube(low_budget,len(width),seed)*width
    f,cv=evaluate(low,x)
    from .core import ranks_and_fronts,crowding
    _,fronts=ranks_and_fronts(f,cv)
    keep=[]
    target=max(1,int(.75*high_budget))
    for front in fronts:
        order=np.argsort(-crowding(f,front),kind="stable")
        keep.extend(front[order[:target-len(keep)]].tolist())
        if len(keep)==target: break
    rest=np.setdiff1d(np.arange(len(x)),keep)
    keep.extend(rng.choice(rest,high_budget-len(keep),replace=False).tolist())
    y=x[keep];fy,cy=evaluate(high,y)
    archive=ParetoArchive();archive.add(y,fy,cy)
    ax,af,av=archive.data
    return FidelityResult(Result(ax,af*high.directions,av,high_budget,0),low_budget,high_budget)
