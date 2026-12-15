"""Reference-direction and local surrogate search algorithms."""
from __future__ import annotations
from math import comb
import numpy as np
from .core import ranks_and_fronts, crowding, sbx, mutate

def reference_directions(m, n):
    if n < m:
        raise ValueError("population must be >= objective count for reference methods")
    h = 1
    while comb(h+m-1,m-1) < n:
        h += 1
    total = comb(h+m-1,m-1)
    if total > max(10000, 10*n) or m > 32:
        rng = np.random.default_rng(2026)
        return np.vstack((np.eye(m), rng.dirichlet(np.ones(m), n-m)))
    def compositions(k, left):
        if k == 1:
            yield (left,)
        else:
            for i in range(left+1):
                for rest in compositions(k-1, left-i):
                    yield (i,*rest)
    pool = np.array(list(compositions(m,h)),float)/h
    # Keep all coordinate extremes, then spread remaining directions.
    chosen = [int(np.argmax(pool[:,j])) for j in range(m)]
    dist = np.min(np.sum((pool[:,None,:]-pool[chosen][None,:,:])**2,axis=2),axis=1)
    dist[chosen] = -1
    while len(chosen)<n:
        j = int(np.argmax(dist))
        chosen.append(j)
        dist = np.minimum(dist,np.sum((pool-pool[j])**2,axis=1))
        dist[chosen] = -1
    return pool[chosen]

def normalize_objectives(f):
    # Initial scale avoids arithmetic overflow for finite objectives.
    scale = np.maximum(np.max(np.abs(f),axis=0),1e-300)
    z = f/scale
    z = z-z.min(axis=0)
    m = z.shape[1]
    weights = np.full((m,m),1e-6)
    np.fill_diagonal(weights,1)
    extreme = z[np.argmin(np.max(z[:,None,:]/weights[None,:,:],axis=2),axis=0)]
    fallback = np.maximum(z.max(axis=0),1e-12)
    try:
        coeff = np.linalg.solve(extreme,np.ones(m))
        if np.any(coeff<=1e-12):
            raise np.linalg.LinAlgError("nonpositive intercept")
        intercept = 1/coeff
        if not np.isfinite(intercept).all() or np.any(intercept<z.max(axis=0)*1e-6):
            raise np.linalg.LinAlgError("invalid intercept")
    except np.linalg.LinAlgError:
        intercept = fallback
    return z/np.maximum(intercept,1e-12)

def associate(f, directions):
    normed = directions/np.linalg.norm(directions,axis=1)[:,None]
    proj = f @ normed.T
    residual = np.maximum(np.sum(f*f,axis=1)[:,None]-proj*proj,0)
    idx = np.argmin(residual,axis=1)
    return idx,np.sqrt(residual[np.arange(len(f)),idx])

def nsga3_survival(x,f,cv,size,directions,rng):
    _,fronts = ranks_and_fronts(f,cv)
    selected = []
    for front in fronts:
        left = size-len(selected)
        if len(front)<=left:
            selected.extend(front.tolist())
        elif cv[front[0]]>0:
            # For equal infeasible residuals use deterministic distance ordering.
            selected.extend(front[np.argsort(-crowding(f,front),kind="stable")[:left]].tolist())
        else:
            active = np.array(selected+front.tolist(),dtype=int)
            refs,dist = associate(normalize_objectives(f[active]),directions)
            counts = np.bincount(refs[:len(selected)],minlength=len(directions))
            candidates = list(range(len(selected),len(active)))
            while len(selected)<size:
                available = np.unique(refs[candidates])
                least = available[counts[available]==counts[available].min()]
                k = rng.choice(least)
                eligible = [i for i in candidates if refs[i]==k]
                i = min(eligible,key=lambda j:dist[j]) if counts[k]==0 else int(rng.choice(eligible))
                selected.append(int(active[i]))
                counts[k]+=1
                candidates.remove(i)
        if len(selected)==size:
            break
    return x[selected],f[selected],cv[selected]

def moead_step(x,f,cv,directions,cfg,rng,assess):
    n=len(x)
    distances=np.sum((directions[:,None,:]-directions[None,:,:])**2,axis=2)
    neighborhoods=np.argsort(distances,axis=1,kind="stable")[:,:min(n,max(3,int(np.sqrt(n))))]
    children=[]
    for i in range(n):
        choices=neighborhoods[i] if rng.random()<.9 else np.arange(n)
        a,b=rng.choice(choices,2,replace=False)
        child,_=sbx(x[a],x[b],cfg,rng)
        children.append(mutate(child,cfg,rng))
    y=np.stack(children)
    fy,cy=assess(y)
    x,f,cv=x.copy(),f.copy(),cv.copy()
    allf=np.concatenate((f,fy))
    allcv=np.concatenate((cv,cy))
    eligible=allf[allcv==0] if np.any(allcv==0) else allf[allcv==allcv.min()]
    scale=np.maximum(np.max(np.abs(allf),axis=0),1e-300)
    ideal=(eligible/scale).min(axis=0)
    w=np.maximum(directions,1e-6)
    for i in rng.permutation(n):
        replaced=0
        for j in rng.permutation(neighborhoods[i]):
            better=cy[i]<cv[j]
            if cy[i]==cv[j]==0:
                before=np.max(w[j]*np.abs(f[j]/scale-ideal))
                after=np.max(w[j]*np.abs(fy[i]/scale-ideal))
                better=after<before
            if better:
                x[j],f[j],cv[j]=y[i],fy[i],cy[i]
                replaced+=1
                if replaced>=2:
                    break
    return x,f,cv

def _rbf(a,b,length):
    d=np.maximum(np.sum(a*a,axis=1)[:,None]+np.sum(b*b,axis=1)[None,:]-2*a@b.T,0)
    return np.exp(-d/(2*length*length))

def surrogate_candidates(x,f,cv,rng):
    """Fixed-kernel local GP with LCB on randomized scalar objectives.

    Fit on distinct current individuals, with a cap on training size. Use a
    bounded random/local pool and sequential diversity penalization. It does
    not call the objective; all actual evaluations use the common budget.
    """
    n,dim=x.shape
    _,indices=np.unique(x,axis=0,return_index=True)
    if len(indices)>128:
        indices=rng.choice(indices,128,replace=False)
    train=x[indices]
    target=f[indices]
    violation=cv[indices]
    scale=np.maximum(np.max(np.abs(target),axis=0),1e-300)
    target=target/scale
    target=(target-target.min(axis=0))/np.maximum(np.ptp(target,axis=0),1e-12)
    vmax=max(float(violation.max()),1e-300)
    target=np.column_stack((target,violation/vmax))
    mean=target.mean(axis=0)
    length=max(.15,np.sqrt(dim)*.2)
    k=_rbf(train,train,length)
    L=np.linalg.cholesky(k+1e-6*np.eye(len(train)))
    alpha=np.linalg.solve(L.T,np.linalg.solve(L,target-mean))
    size=max(128,4*n)
    local=np.clip(x[rng.integers(n,size=size//2)]+rng.normal(0,.15,(size//2,dim)),0,1)
    pool=np.vstack((local,rng.random((size-size//2,dim))))
    cross=_rbf(pool,train,length)
    pred=cross@alpha+mean
    v=np.linalg.solve(L,cross.T)
    sigma=np.sqrt(np.maximum(1-np.sum(v*v,axis=0),0))
    distance=np.min(np.sum((pool[:,None,:]-train[None,:,:])**2,axis=2),axis=1)
    used=np.zeros(len(pool),bool)
    result=[]
    for _ in range(n):
        w=rng.dirichlet(np.ones(f.shape[1]))
        scalar=pred[:,:-1]@w
        acquisition=scalar+3*np.maximum(pred[:,-1],0)-1.5*sigma-.15*np.sqrt(distance)
        acquisition[used]=np.inf
        idx=int(np.argmin(acquisition))
        result.append(pool[idx])
        used[idx]=True
        distance=np.minimum(distance,np.sum((pool-pool[idx])**2,axis=1))
    return np.stack(result)
