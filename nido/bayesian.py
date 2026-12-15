"""Sequential two-objective Bayesian optimization with analytic EHVI."""
from dataclasses import dataclass, asdict
import json
from pathlib import Path
from math import erfc,sqrt
import numpy as np
from .core import evaluate,Result,_save
from .archive import nondominated_indices
from .advanced import _rbf

@dataclass(frozen=True)
class BayesianConfig:
    budget: int=64
    initial: int=12
    pool: int=512
    max_training: int=128
    seed: int=42
    acquisition: str='auto'

    def __post_init__(self):
        if not 4<=self.initial<=self.budget or self.pool<16 or self.max_training<4:
            raise ValueError("invalid Bayesian budget, initial, pool or training size")
        if self.acquisition not in ('auto','ehvi','parego','mc-ehvi'):
            raise ValueError('unknown Bayesian acquisition')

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

def probability_feasible(mean,std):
    """Gaussian approximation to P(maximum constraint residual <= 0)."""
    mean,std=np.broadcast_arrays(np.asarray(mean,float),np.asarray(std,float))
    if np.any(std<0):
        raise ValueError("negative standard deviation")
    z=np.divide(mean,std,out=np.zeros_like(mean),where=std>0)
    p=np.fromiter((.5*erfc(float(v)/sqrt(2)) for v in z.flat),float,count=z.size).reshape(z.shape)
    return np.where(std>0,p,(mean<=0).astype(float))

def mc_ehvi(mean,std,front,reference,rng,samples=256):
    """Truncated-domain expected hypervolume improvement by integration.

    Integrate independent Gaussian attainment probabilities over an
    undominated bounded region sampled uniformly. Lower bound includes
    four posterior standard deviations; the lower tail is not integrated.
    Common random samples compare candidates fairly within one acquisition.
    Returns relative scores (common box volume omitted).
    """
    from .science import latin_hypercube
    ref=np.asarray(reference,float)
    if mean.ndim!=2 or mean.shape!=std.shape or ref.shape!=(mean.shape[1],):
        raise ValueError("invalid MC acquisition shape")
    lower=np.minimum(np.min(mean-4*std,axis=0),
                     np.min(front,axis=0) if len(front) else ref)
    lower=np.minimum(lower,ref-1e-12)
    z=lower+(ref-lower)*latin_hypercube(samples,len(ref),int(rng.integers(2**32)))
    covered=np.zeros(samples,bool)
    for row in front: covered|=np.all(row<=z,axis=1)
    z=z[~covered]
    if not len(z): return np.zeros(len(mean))
    score=np.empty(len(mean))
    # Stable normal CDF approximation; absolute error < 8e-8.
    def cdf(t):
        a=np.abs(t)
        k=1/(1+.2316419*a)
        p=np.exp(-.5*a*a)/np.sqrt(2*np.pi)*k*(.319381530+k*(-.356563782+k*(1.781477937+k*(-1.821255978+k*1.330274429))))
        return np.where(t>=0,1-p,p)
    for i in range(0,len(mean),32):
        mu=mean[i:i+32,None,:];sd=std[i:i+32,None,:]
        delta=z[None,:,:]-mu
        with np.errstate(over="ignore"):
            t=np.divide(delta,sd,out=np.zeros_like(delta),where=sd>0)
            p=np.where(sd>0,cdf(t),delta>=0)
        score[i:i+32]=np.mean(np.prod(np.clip(p,0,1),axis=2),axis=1)
    return score

def scalarize(values,weights,ideal):
    delta=(values-ideal)*weights
    return np.max(delta,axis=1)+.05*np.sum(delta,axis=1)

def bayesian_optimize(problem,cfg=BayesianConfig(),*,reference=None,checkpoint=None,resume=False,observer=None):
    """Sequential exact-budget EHVI (two objectives) or ParEGO-style scalar EI.

    Constraints use a GP on the maximum signed residual. Feasibility probability
    weights improvement; before feasibility, signed-residual EI guides search.
    Models are independent approximations; no feasibility or global-optimality
    guarantee. Checkpoints retain all actual observations and the RNG.
    """
    mode=cfg.acquisition
    if mode=="auto":
        mode="ehvi" if problem.n_objectives==2 else "parego"
    if mode=="ehvi" and problem.n_objectives!=2:
        raise ValueError("analytic EHVI requires two objectives")
    ref=None
    if reference is not None:
        raw=np.asarray(reference,float)
        if raw.shape!=(problem.n_objectives,) or not np.isfinite(raw).all():
            raise ValueError("invalid reference")
        ref=raw*problem.directions
    if mode=="ehvi" and ref is None:
        raise ValueError("EHVI requires a fixed reference")
    constrained=problem.constraints is not None or problem.joint is not None or problem.batch is not None
    rng=np.random.default_rng(cfg.seed)
    dim=len(problem.lower)
    width=problem.upper-problem.lower
    settings=asdict(cfg)
    settings.pop("budget")
    identity=dict(kind="bayesian-v2",name=problem.name,revision=problem.revision,
                  lower=problem.lower.tolist(),upper=problem.upper.tolist(),
                  directions=list(problem.directions),constrained=constrained,
                  acquisition=mode,reference=None if ref is None else ref.tolist(),config=settings)
    def assess(z):
        return evaluate(problem,problem.lower+z*width,return_margin=True)
    def save():
        if checkpoint is not None:
            _save(checkpoint,identity,len(x)-cfg.initial,x,f,cv,rng,(margin,))
    if resume:
        if checkpoint is None:
            raise ValueError("resume requires checkpoint")
        data=json.loads(Path(checkpoint).read_text(encoding="utf-8"))
        if data.get("schema")!=1 or data.get("identity")!=identity:
            raise ValueError("checkpoint identity mismatch")
        x,f,cv=(np.asarray(data[k],float) for k in ("x","f","cv"))
        margin=np.asarray(data["archive"][0],float)
        n=len(x)
        if (not cfg.initial<=n<=cfg.budget or data["generation"]!=n-cfg.initial
            or x.shape!=(n,dim) or f.shape!=(n,problem.n_objectives)
            or cv.shape!=(n,) or margin.shape!=(n,)
            or not all(np.isfinite(a).all() for a in (x,f,cv,margin))
            or np.any((x<0)|(x>1)) or np.any(cv<0)
            or np.any((cv==0)!=(margin<=0))):
            raise ValueError("invalid Bayesian checkpoint")
        rng.bit_generator.state=data["rng"]
    else:
        x=np.column_stack([(rng.permutation(cfg.initial)+rng.random(cfg.initial))/cfg.initial for _ in range(dim)])
        f,cv,margin=assess(x)
        save()
    def observe():
        if observer is not None:
            observer(dict(evaluations=len(x),feasible=int(np.sum(cv==0)),best_violation=float(np.min(cv)),
                          best_objectives=(np.min(f[cv==0],axis=0)*problem.directions).tolist() if np.any(cv==0) else None))
    observe()
    for _ in range(len(x),cfg.budget):
        scale=np.maximum(np.max(np.abs(f),axis=0),1e-300)
        if ref is not None:
            scale=np.maximum(scale,np.abs(ref))
        values=f/scale
        idx=nondominated_indices(values,cv)
        train=np.arange(len(x))
        if len(train)>cfg.max_training:
            train=rng.choice(train,cfg.max_training,replace=False)
        half=cfg.pool//2
        local=np.clip(x[rng.choice(idx,half)]+rng.normal(0,.12,(half,dim)),0,1)
        pool=np.vstack((local,rng.random((cfg.pool-half,dim))))
        seen={tuple(a) for a in x}
        pool=np.array([a for a in pool if tuple(a) not in seen])
        if not len(pool):
            raise RuntimeError("no unevaluated candidate in pool")
        feasible=cv==0
        if constrained:
            cm=margin/max(float(np.max(np.abs(margin))),1e-300)
            mu_g,std_g=GaussianProcess().fit(x[train],cm[train]).predict(pool)
            pf=probability_feasible(mu_g,std_g)
        else:
            pf=np.ones(len(pool))
        if constrained and not feasible.any():
            score=integrated_cdf(cm.min(),mu_g,std_g)+.05*pf
        elif mode=="mc-ehvi":
            models=[GaussianProcess().fit(x[train],values[train,j]) for j in range(problem.n_objectives)]
            preds=[m.predict(pool) for m in models]
            mu,std=(np.column_stack([p[i] for p in preds]) for i in range(2))
            rr=ref/scale if ref is not None else values[feasible].max(axis=0)+.1
            score=mc_ehvi(mu,std,values[idx],rr,rng)*pf
        elif mode=="ehvi":
            models=[GaussianProcess().fit(x[train],values[train,j]) for j in range(2)]
            preds=[m.predict(pool) for m in models]
            mu,std=(np.column_stack([p[i] for p in preds]) for i in range(2))
            score=ehvi_2d(mu,std,values[idx],ref/scale)*pf
        else:
            weights=rng.dirichlet(np.ones(problem.n_objectives))
            ideal=values[feasible].min(axis=0)
            scalar=scalarize(values,weights,ideal)
            mu,std=GaussianProcess().fit(x[train],scalar[train]).predict(pool)
            score=integrated_cdf(scalar[feasible].min(),mu,std)*pf
        if not np.isfinite(score).all():
            raise ValueError("nonfinite acquisition")
        if constrained and np.max(score)<=0:
            score=pf
        y=pool[int(np.argmax(score))]
        fy,cy,gy=assess(y[None,:])
        x=np.vstack((x,y))
        f=np.vstack((f,fy))
        cv=np.concatenate((cv,cy))
        margin=np.concatenate((margin,gy))
        save()
        observe()
    idx=nondominated_indices(f,cv)
    return Result(problem.lower+x[idx]*width,f[idx]*problem.directions,
                  cv[idx],len(x),len(x)-cfg.initial)
