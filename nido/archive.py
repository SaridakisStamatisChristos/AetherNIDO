"""Exact historical nondominated archive with bounded-memory filtering."""
import numpy as np

def nondominated_indices(f, cv):
    f,cv=np.asarray(f,float),np.asarray(cv,float)
    if f.ndim!=2 or cv.shape!=(len(f),) or not len(f):
        raise ValueError("nonempty aligned objectives and violations required")
    if not np.isfinite(f).all() or not np.isfinite(cv).all() or np.any(cv<0):
        raise ValueError("invalid objective or violation")
    idx=np.flatnonzero(cv==cv.min())
    if cv[idx[0]]>0:
        return idx
    values=f[idx]
    if f.shape[1]==2:
        order=np.lexsort((values[:,1],values[:,0]))
        best=np.inf
        keep=[]
        pos=0
        while pos<len(order):
            end=pos+1
            a,b=values[order[pos]]
            while end<len(order) and np.array_equal(values[order[end]],(a,b)):
                end+=1
            if b<best:
                keep.extend(order[pos:end])
                best=b
            pos=end
        return np.sort(idx[keep])
    keep=[]
    for j in range(len(idx)):
        dom=np.all(values<=values[j],axis=1)&np.any(values<values[j],axis=1)
        if not dom.any():
            keep.append(idx[j])
    return np.asarray(keep,dtype=int)

class ParetoArchive:
    """All nondominated distinct (design, objectives, violation) records."""
    def __init__(self):
        self.data=None

    def add(self,x,f,cv):
        x,f,cv=(np.asarray(a,float) for a in (x,f,cv))
        if (x.ndim!=2 or f.ndim!=2 or len(x)!=len(f)
            or cv.shape!=(len(x),) or not len(x) or not np.isfinite(x).all()):
            raise ValueError("invalid archive input")
        if self.data is not None:
            x,f,cv=(np.concatenate((a,b)) for a,b in zip(self.data,(x,f,cv)))
        idx=nondominated_indices(f,cv)
        x,f,cv=x[idx],f[idx],cv[idx]
        _,unique=np.unique(np.column_stack((x,f,cv)),axis=0,return_index=True)
        unique=np.sort(unique)
        self.data=(x[unique].copy(),f[unique].copy(),cv[unique].copy())
