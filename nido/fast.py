"""Exact 2D Pareto rank sweep and vectorized evolutionary operators."""
import numpy as np

def ranks_2d(f,cv):
    n=len(f)
    rank=np.empty(n,dtype=int)
    feasible=np.flatnonzero(cv==0)
    offset=0
    if len(feasible):
        values=f[feasible]
        _,ys=np.unique(values[:,1],return_inverse=True)
        order=np.lexsort((values[:,1],values[:,0]))
        tree=[0]*(int(ys.max())+2)
        i=0
        while i<len(order):
            j=i+1
            q=int(order[i])
            while j<len(order) and np.array_equal(values[order[j]],values[q]):
                j+=1
            k=int(ys[q])+1
            best=0
            t=k
            while t:
                best=max(best,tree[t])
                t-=t&-t
            rank[feasible[order[i:j]]]=best
            offset=max(offset,best+1)
            t=k
            while t<len(tree):
                tree[t]=max(tree[t],best+1)
                t+=t&-t
            i=j
    infeasible=np.flatnonzero(cv>0)
    if len(infeasible):
        _,groups=np.unique(cv[infeasible],return_inverse=True)
        rank[infeasible]=offset+groups
    # Stable grouping restores the quadratic oracle's within-front order.
    order=np.argsort(rank,kind="stable")
    cuts=np.flatnonzero(np.diff(rank[order]))+1
    return rank,list(np.split(order,cuts))

def batched_offspring(x,f,cv,cfg,rng):
    from .core import ranks_and_fronts,crowding
    n,d=x.shape
    _,fronts=ranks_and_fronts(f,cv)
    dist=np.zeros(n)
    for idx in fronts:
        dist[idx]=crowding(f,idx)
    pairs=(n+1)//2
    count=2*pairs
    # Random permutations avoid repeated competitors within a full sweep.
    needed=2*count
    perm=np.concatenate([rng.permutation(n) for _ in range((needed+n-1)//n)])[:needed]
    a,b=perm.reshape(-1,2).T
    fa,fb=f[a],f[b]
    da=np.all(fa<=fb,axis=1)&np.any(fa<fb,axis=1)
    db=np.all(fb<=fa,axis=1)&np.any(fb<fa,axis=1)
    equal=cv[a]==cv[b]
    wa=(cv[a]<cv[b])|(equal&(cv[a]==0)&da)
    wb=(cv[b]<cv[a])|(equal&(cv[b]==0)&db)
    tie=~(wa|wb)
    wa|=tie&((dist[a]>dist[b])|((dist[a]==dist[b])&(rng.random(count)<.5)))
    parents=x[np.where(wa,a,b)].reshape(pairs,2,d)
    p,q=parents[:,0],parents[:,1]
    lo,hi=np.minimum(p,q),np.maximum(p,q)
    delta=hi-lo
    safe=np.where(delta>1e-14,delta,1.)
    mask=(rng.random((pairs,1))<cfg.crossover)&(rng.random((pairs,d))<.5)&(delta>1e-14)
    u=rng.random((pairs,d))
    def beta(bound):
        alpha=2-bound**-(cfg.eta_c+1)
        return np.where(u<=1/alpha,u*alpha,1/np.maximum(2-u*alpha,1e-300))**(1/(cfg.eta_c+1))
    v1=.5*(lo+hi-beta(1+2*lo/safe)*delta)
    v2=.5*(lo+hi+beta(1+2*(1-hi)/safe)*delta)
    swap=rng.random((pairs,d))<.5
    c=np.where(mask,np.where(swap,v1,v2),p)
    e=np.where(mask,np.where(swap,v2,v1),q)
    y=np.clip(np.stack((c,e),axis=1).reshape(-1,d)[:n],0,1)
    rate=cfg.mutation if cfg.mutation is not None else 1/d
    mask=rng.random(y.shape)<rate
    u=rng.random(y.shape)
    power=1/(cfg.eta_m+1)
    left=(2*u+(1-2*u)*(1-y)**(cfg.eta_m+1))
    right=(2*(1-u)+2*(u-.5)*y**(cfg.eta_m+1))
    # Nonselected branches may be negative; clipping prevents spurious NaNs.
    step=np.where(u<.5,np.maximum(left,0)**power-1,1-np.maximum(right,0)**power)
    return np.clip(y+np.where(mask,step,0),0,1)
