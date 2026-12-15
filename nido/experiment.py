"""Active learning and model-based uncertainty diagnostics."""
import numpy as np
from .science import latin_hypercube,cross_validate_gp
from .bayesian import GaussianProcess

def predictive_uncertainty(x,y,query,*,z=1.96):
    """Gaussian process posterior mean/std and nominal normal intervals.

    These are model-based intervals, not guaranteed frequentist coverage.
    Inputs should be normalized by the caller; model adequacy is separate.
    """
    x,y,q=np.asarray(x,float),np.asarray(y,float),np.asarray(query,float)
    if (x.ndim!=2 or len(x)<2 or y.shape!=(len(x),) or q.ndim!=2 or q.shape[1]!=x.shape[1]
        or not all(np.isfinite(a).all() for a in (x,y,q)) or not np.isfinite(z) or z<0):
        raise ValueError("invalid uncertainty inputs")
    mu,sd=GaussianProcess().fit(x,y).predict(q)
    return dict(mean=mu,std=sd,lower=mu-z*sd,upper=mu+z*sd)

def active_learning(simulator,lower,upper,*,budget=32,initial=8,pool=256,seed=42):
    """Sequential uncertainty sampling for a scalar surrogate.

    Exact budget with maximum posterior variance over a random candidate
    pool. Outputs observed data and out-of-fold model selection scores.
    """
    lo,hi=np.asarray(lower,float),np.asarray(upper,float)
    if lo.ndim!=1 or lo.shape!=hi.shape or not len(lo) or not np.isfinite([lo,hi]).all() or not np.all(lo<hi) or not 4<=initial<=budget or pool<16:
        raise ValueError("invalid active learning configuration")
    rng=np.random.default_rng(seed);d=len(lo);width=hi-lo
    x=latin_hypercube(initial,d,seed)
    def assess(a):
        y=np.asarray([simulator(lo+z*width) for z in a],float)
        if y.shape!=(len(a),) or not np.isfinite(y).all():raise ValueError("invalid scalar response")
        return y
    y=assess(x);trace=[]
    for _ in range(initial,budget):
        q=rng.random((pool,d))
        gp=GaussianProcess().fit(x,y)
        _,sd=gp.predict(q)
        idx=int(np.argmax(sd));chosen=q[idx:idx+1]
        trace.append(float(sd[idx]))
        x=np.vstack((x,chosen));y=np.r_[y,assess(chosen)]
    return dict(x=lo+x*width,y=y,evaluations=len(x),uncertainty_trace=trace,
                cross_validation=cross_validate_gp(x,y,folds=min(5,len(x)),seed=seed))
