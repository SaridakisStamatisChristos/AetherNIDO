"""Adaptive cross-family search with shared actual evaluation history."""
import numpy as np
from .bayesian import GaussianProcess,ehvi_2d,integrated_cdf,probability_feasible,scalarize
from .archive import nondominated_indices

def propose_bayesian(x,f,cv,count,rng):
    """Batch diverse GP expected-improvement proposals from all observations.

    Uses an independent Gaussian model of summed positive violation, which is
    a heuristic feasibility proxy, not a calibrated signed constraint model.
    """
    _,idx=np.unique(x,axis=0,return_index=True)
    if len(idx)>96:idx=rng.choice(idx,96,replace=False)
    train=x[idx]
    scale=np.maximum(np.max(np.abs(f),axis=0),1e-300);values=f/scale
    front=nondominated_indices(values,cv)
    d=x.shape[1];m=f.shape[1]
    pool=np.vstack((np.clip(x[rng.choice(front,256)]+rng.normal(0,.15,(256,d)),0,1),rng.random((256,d))))
    seen={tuple(a) for a in x}
    pool=np.unique(np.array([a for a in pool if tuple(a) not in seen]),axis=0)
    if len(pool)<count:
        # Continuous random points are almost surely distinct; caller has
        # exact evaluation budget, including any floating-point duplicates.
        pool=np.vstack((pool,rng.random((count-len(pool),d))))
    pf=np.ones(len(pool))
    if cv.max()>0:
        g=cv/cv.max()
        mg,sg=GaussianProcess().fit(train,g[idx]).predict(pool)
        pf=np.exp(-5*np.maximum(mg,0))
    feasible=cv==0
    if not feasible.any():
        score=integrated_cdf(g.min(),mg,sg)
    elif m==2:
        predictions=[GaussianProcess().fit(train,values[idx,j]).predict(pool) for j in range(m)]
        mu,sd=(np.column_stack([p[i] for p in predictions]) for i in range(2))
        ref=values[feasible].max(axis=0)+.1
        score=ehvi_2d(mu,sd,values[front],ref)*pf
    else:
        weights=rng.dirichlet(np.ones(m));ideal=values[feasible].min(axis=0)
        s=scalarize(values,weights,ideal)
        mu,sd=GaussianProcess().fit(train,s[idx]).predict(pool)
        score=integrated_cdf(s[feasible].min(),mu,sd)*pf
    score=score/max(float(score.max()),1e-300)
    # Greedy repulsion avoids spending a batch on one small neighborhood.
    distance=np.min(np.sum((pool[:,None,:]-train[None,:,:])**2,axis=2),axis=1)
    result=[];used=np.zeros(len(pool),bool)
    for _ in range(count):
        v=score+.2*np.sqrt(distance);v[used]=-np.inf
        i=int(np.argmax(v));used[i]=True;result.append(pool[i])
        distance=np.minimum(distance,np.sum((pool-pool[i])**2,axis=1))
    return np.stack(result)

def auto_optimize(problem,*,budget=256,seed=42,reference=None,observer=None):
    """Deterministic budget/dimension-aware router; no learned claims.

    Low-budget small-dimensional problems use sequential Bayesian search.
    Larger problems use adaptive evolutionary/GP portfolios. This policy
    is heuristic and benchmarked against fixed algorithms, not universal.
    """
    from .bayesian import BayesianConfig,bayesian_optimize
    from .portfolio import PortfolioConfig,optimize_portfolio
    if budget<4:raise ValueError("budget must be >=4")
    if len(problem.lower)<=12 and budget<=128:
        mode="auto" if reference is not None or problem.n_objectives>2 else "parego"
        a=bayesian_optimize(problem,BayesianConfig(budget=budget,initial=min(12,budget),
                    seed=seed,acquisition=mode),reference=reference,observer=observer)
        return a,{"strategy":"sequential-bayesian","allocations":{"bayesian":budget}}
    n=min(48,max(4,budget//8))
    arms=("nsga2-fast","de","random","bayes") if len(problem.lower)<=16 else ("nsga2-fast","de","random")
    a=optimize_portfolio(problem,PortfolioConfig(budget=budget,population=n,seed=seed,arms=arms),observer=observer)
    return a.result,{"strategy":"adaptive-hybrid","allocations":a.allocations,"history":a.history}
