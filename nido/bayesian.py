"""Sequential two-objective Bayesian optimization with analytic EHVI."""
from dataclasses import dataclass
from math import erfc,sqrt
import numpy as np
from .core import evaluate,Result
from .archive import nondominated_indices
from .advanced import _rbf

@dataclass(frozen=True)
class BayesianConfig:
    budget: int=64
    initial: int=12
    pool: int=512
    max_training: int=128
    seed: int=42

    def __post_init__(self):
        if not 4<=self.initial<=self.budget or self.pool<16 or self.max_training<4:
            raise ValueError("invalid Bayesian budget, initial, pool or training size")

def integrated_cdf(bound,mean,std):
    """Integral of Gaussian CDF from minus infinity to bound."""
    mean,std=np.broadcast_arrays(np.asarray(mean,float),np.asarray(std,float))
    if np.any(std<0):
        raise ValueError("negative standard deviation")
    if bound == -np.inf:
        return np.zeros_like(mean)
    delta=bound-mean
    positive=std>0
    z=np.divide(delta,std,out=np.zeros_like(delta),where=positive)
    cdf=np.fromiter((.5*erfc(-float(v)/sqrt(2)) for v in z.flat),float,count=z.size).reshape(z.shape)
    with np.errstate(over="ignore",under="ignore"):
        pdf=np.exp(-.5*z*z)/sqrt(2*np.pi)
    return np.where(positive,np.maximum(delta*cdf+std*pdf,0),np.maximum(delta,0))

def ehvi_2d(mean,std,front,reference):
    """Exact independent-normal expected improvement via nondominated strips."""
    mean,std=np.asarray(mean,float),np.asarray(std,float)
    front=np.asarray(front,float)
    ref=np.asarray(reference,float)
    if (mean.ndim!=2 or mean.shape[1]!=2 or std.shape!=mean.shape
        or front.ndim!=2 or front.shape[1]!=2 or ref.shape!=(2,)
        or not all(np.isfinite(a).all() for a in (mean,std,front,ref)) or np.any(std<0)):
        raise ValueError("invalid EHVI arrays")
    p=front[np.all(front<ref,axis=1)]
    if len(p):
        p=p[nondominated_indices(p,np.zeros(len(p)))]
        p=np.unique(p,axis=0)
        p=p[np.argsort(p[:,0])]
    left=-np.inf
    top=ref[1]
    result=np.zeros(len(mean))
    for right,new_top in np.vstack((p,[ref[0],ref[1]])):
        width=integrated_cdf(right,mean[:,0],std[:,0])-integrated_cdf(left,mean[:,0],std[:,0])
        result+=np.maximum(width,0)*integrated_cdf(top,mean[:,1],std[:,1])
        left=right
        top=new_top
    return result

class GaussianProcess:
    """Independent standardized GP with grid maximum marginal likelihood."""
    def fit(self,x,y):
        self.x=np.asarray(x,float)
        self.center=float(np.mean(y))
        self.scale=max(float(np.std(y)),1e-10)
        z=(y-self.center)/self.scale
        best=np.inf
        for length in (.08,.2,.5,1.0,2.0):
            k=_rbf(x,x,length)
            for noise in (1e-7,1e-4,1e-2):
                L=np.linalg.cholesky(k+noise*np.eye(len(x)))
                alpha=np.linalg.solve(L.T,np.linalg.solve(L,z))
                score=.5*(z@alpha)+np.log(np.diag(L)).sum()
                if score<best:
                    best=score
                    self.length,self.L,self.alpha=length,L,alpha
        return self

    def predict(self,x):
        k=_rbf(x,self.x,self.length)
        mu=self.center+self.scale*(k@self.alpha)
        v=np.linalg.solve(self.L,k.T)
        std=self.scale*np.sqrt(np.maximum(1-np.sum(v*v,axis=0),0))
        return mu,std

def bayesian_optimize(problem,cfg=BayesianConfig(),*,reference):
    """Exactly budget evaluations; no constraints or checkpoint resume."""
    if problem.n_objectives!=2 or problem.constraints is not None or problem.joint is not None:
        raise ValueError("Bayesian mode requires unconstrained two-objective problem")
    ref=np.asarray(reference,float)*problem.directions
    if ref.shape!=(2,) or not np.isfinite(ref).all():
        raise ValueError("finite two-objective reference required")
    rng=np.random.default_rng(cfg.seed)
    dim=len(problem.lower)
    width=problem.upper-problem.lower
    x=np.column_stack([(rng.permutation(cfg.initial)+rng.random(cfg.initial))/cfg.initial for _ in range(dim)])
    f,_=evaluate(problem,problem.lower+x*width)
    for _ in range(cfg.initial,cfg.budget):
        # Normalize objective magnitudes before fitting to limit conditioning issues.
        scale=np.maximum(np.maximum(np.max(np.abs(f),axis=0),np.abs(ref)),1e-300)
        values=f/scale
        idx=nondominated_indices(values,np.zeros(len(values)))
        train=np.arange(len(x))
        if len(train)>cfg.max_training:
            train=rng.choice(train,cfg.max_training,replace=False)
        models=[GaussianProcess().fit(x[train],values[train,j]) for j in range(2)]
        half=cfg.pool//2
        local=np.clip(x[rng.choice(idx,half)]+rng.normal(0,.12,(half,dim)),0,1)
        pool=np.vstack((local,rng.random((cfg.pool-half,dim))))
        seen={tuple(a) for a in x}
        pool=np.array([a for a in pool if tuple(a) not in seen])
        if not len(pool):
            raise RuntimeError("no unevaluated candidate in pool")
        preds=[m.predict(pool) for m in models]
        mu,std=(np.column_stack([p[i] for p in preds]) for i in range(2))
        score=ehvi_2d(mu,std,values[idx],ref/scale)
        y=pool[int(np.argmax(score))]
        fy,_=evaluate(problem,(problem.lower+y*width)[None,:])
        x=np.vstack((x,y))
        f=np.vstack((f,fy))
    idx=nondominated_indices(f,np.zeros(len(f)))
    return Result(problem.lower+x[idx]*width,f[idx]*problem.directions,
                  np.zeros(len(idx)),len(x),cfg.budget-cfg.initial)
