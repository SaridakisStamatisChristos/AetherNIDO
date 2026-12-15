"""Native bounded scalar optimization: CMA-ES, PSO, JADE/SHADE/L-SHADE.

Minimize a finite scalar callback. Bounds are normalized. Each evaluation is
counted, including clipped duplicates. Full covariance CMA-ES, not separable CMA.
JADE/SHADE/L-SHADE use current-to-pbest/1 with an external donor archive.
"""
from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class ScalarConfig:
    algorithm: str = "shade"
    budget: int = 1000
    population: int = 32
    seed: int = 42

    def __post_init__(self):
        if self.algorithm not in ("cmaes","pso","jade","shade","lshade"):
            raise ValueError("unknown scalar algorithm")
        if not 4<=self.population<=self.budget:
            raise ValueError("population must be >=4 and <= budget")

@dataclass
class ScalarResult:
    x: np.ndarray
    value: float
    evaluations: int
    trace: list[float]

def scalar_optimize(objective,lower,upper,cfg=ScalarConfig()):
    low,high=np.asarray(lower,float),np.asarray(upper,float)
    if low.ndim!=1 or not len(low) or low.shape!=high.shape or not np.isfinite([low,high]).all() or not np.all(low<high):
        raise ValueError("invalid scalar bounds")
    width=high-low
    if not np.isfinite(width).all(): raise ValueError("bounds overflow")
    rng=np.random.default_rng(cfg.seed)
    n,d=cfg.population,len(low)
    count=0
    best=float("inf")
    best_x=None
    trace=[]
    def assess(z):
        nonlocal count,best,best_x
        values=[]
        for row in z:
            if count>=cfg.budget: raise RuntimeError("evaluation budget exceeded")
            value=float(objective(low+width*row))
            if not np.isfinite(value): raise ValueError("nonfinite scalar objective")
            count+=1
            if value<best:
                best,best_x=value,row.copy()
            trace.append(best)
            values.append(value)
        return np.asarray(values)
    if cfg.algorithm=="cmaes":
        mean=np.full(d,.5)
        sigma=.25
        C=np.eye(d)
        ps=np.zeros(d);pc=np.zeros(d)
        mu=n//2
        w=np.log(mu+.5)-np.log(np.arange(1,mu+1))
        w/=w.sum()
        eff=1/(w@w)
        cc=(4+eff/d)/(d+4+2*eff/d)
        cs=(eff+2)/(d+eff+5)
        c1=2/((d+1.3)**2+eff)
        cmu=min(1-c1,2*(eff-2+1/eff)/((d+2)**2+eff))
        damp=1+2*max(0,np.sqrt((eff-1)/(d+1))-1)+cs
        chi=np.sqrt(d)*(1-1/(4*d)+1/(21*d*d))
        epoch=0
        while count<cfg.budget:
            k=min(n,cfg.budget-count)
            eig,B=np.linalg.eigh(C)
            eig=np.clip(eig,1e-14,1e14)
            root=(B*np.sqrt(eig))@B.T
            inv=(B/np.sqrt(eig))@B.T
            y=rng.normal(size=(k,d))@root.T
            z=np.clip(mean+sigma*y,0,1)
            f=assess(z)
            if k<n: break
            epoch+=1
            order=np.argsort(f)[:mu]
            steps=(z[order]-mean)/sigma
            step=w@steps
            mean=np.clip(mean+sigma*step,0,1)
            ps=(1-cs)*ps+np.sqrt(cs*(2-cs)*eff)*(inv@step)
            norm=np.linalg.norm(ps)
            h=float(norm/np.sqrt(1-(1-cs)**(2*epoch))<(1.4+2/(d+1))*chi)
            pc=(1-cc)*pc+h*np.sqrt(cc*(2-cc)*eff)*step
            C=(1-c1-cmu+c1*(1-h)*cc*(2-cc))*C+c1*np.outer(pc,pc)+cmu*((steps.T*w)@steps)
            C=(C+C.T)/2
            sigma=float(np.clip(sigma*np.exp(np.clip(cs/damp*(norm/chi-1),-10,10)),1e-12,2.))
    else:
        x=rng.random((n,d))
        f=assess(x)
        if cfg.algorithm=="pso":
            v=rng.uniform(-.1,.1,(n,d));pb=x.copy();pf=f.copy()
            while count<cfg.budget:
                k=min(n,cfg.budget-count)
                ids=rng.permutation(n)[:k]
                g=pb[np.argmin(pf)].copy()
                v[ids]=.729*v[ids]+1.49445*rng.random((k,d))*(pb[ids]-x[ids])+1.49445*rng.random((k,d))*(g-x[ids])
                x[ids]=np.clip(x[ids]+v[ids],0,1)
                vals=assess(x[ids])
                win=ids[vals<pf[ids]]
                pb[win]=x[win];pf[win]=vals[vals<pf[ids]]
        else:
            H=1 if cfg.algorithm=="jade" else 6
            MF=np.full(H,.5);MC=np.full(H,.5);mem=0
            archive=np.empty((0,d))
            while count<cfg.budget:
                n=len(x);k=min(n,cfg.budget-count)
                ids=rng.permutation(n)[:k]
                rank=np.argsort(f)
                allx=np.vstack((x,archive))
                ys=[];Fs=[];CRs=[]
                for i in ids:
                    h=rng.integers(H)
                    F=-1.
                    while F<=0: F=MF[h]+.1*rng.standard_cauchy()
                    F=min(F,1.)
                    cr=float(np.clip(rng.normal(MC[h],.1),0,1))
                    pbest=rng.choice(rank[:max(2,int(np.ceil(.2*n)))])
                    r1=rng.choice(np.delete(np.arange(n),i))
                    r2=rng.choice(np.delete(np.arange(len(allx)),sorted((i,r1))))
                    donor=x[i]+F*(x[pbest]-x[i])+F*(x[r1]-allx[r2])
                    donor=np.where(donor<0,x[i]/2,np.where(donor>1,(x[i]+1)/2,donor))
                    mask=rng.random(d)<cr;mask[rng.integers(d)]=True
                    ys.append(np.where(mask,donor,x[i]));Fs.append(F);CRs.append(cr)
                y=np.stack(ys);fy=assess(y)
                good=fy<f[ids]
                if good.any():
                    target=ids[good]
                    archive=np.vstack((archive,x[target]))
                    gain=f[target]-fy[good]
                    weights=gain/gain.sum()
                    ff=np.asarray(Fs)[good];cr=np.asarray(CRs)[good]
                    mf=float(np.sum(weights*ff**2)/np.sum(weights*ff))
                    mc=float(np.sum(weights*cr))
                    if H==1:
                        MF[0]=.9*MF[0]+.1*mf;MC[0]=.9*MC[0]+.1*mc
                    else:
                        MF[mem]=mf;MC[mem]=mc;mem=(mem+1)%H
                    x[target]=y[good];f[target]=fy[good]
                if cfg.algorithm=="lshade":
                    target=max(4,round(cfg.population+(4-cfg.population)*count/cfg.budget))
                    if target<len(x):
                        keep=np.argsort(f)[:target];x=x[keep];f=f[keep]
                if len(archive)>len(x): archive=archive[rng.choice(len(archive),len(x),replace=False)]
    return ScalarResult(low+width*best_x,best,count,trace)
