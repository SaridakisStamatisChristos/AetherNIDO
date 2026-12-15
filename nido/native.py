"""Optional trusted local compiled Pareto-rank backend."""
from functools import lru_cache
from pathlib import Path
import ctypes
import os
import platform
import numpy as np

@lru_cache(maxsize=1)
def _load():
    if os.environ.get("NIDO_DISABLE_NATIVE")=="1": return None
    suffix=".dll" if os.name=="nt" else ".dylib" if platform.system()=="Darwin" else ".so"
    path=Path(__file__).with_name("_rank"+suffix)
    if not path.is_file(): return None
    lib=ctypes.CDLL(str(path))
    fn=lib.nido_rank_v2
    ptr=np.ctypeslib.ndpointer(dtype=np.float64,flags="C_CONTIGUOUS")
    fn.argtypes=[ptr,ptr,ctypes.c_size_t,ctypes.c_size_t,np.ctypeslib.ndpointer(dtype=np.int32,flags="C_CONTIGUOUS"),ctypes.c_size_t]
    fn.restype=ctypes.c_int
    return fn

def native_ranks(f,cv,workers=None):
    fn=_load()
    if fn is None: return None
    f=np.ascontiguousarray(f,dtype=np.float64);cv=np.ascontiguousarray(cv,dtype=np.float64)
    if f.ndim!=2 or cv.shape!=(len(f),) or not len(f) or not f.shape[1] or not np.isfinite(f).all() or not np.isfinite(cv).all() or np.any(cv<0):
        raise ValueError("invalid native rank input")
    rank=np.empty(len(f),dtype=np.int32)
    workers=int(os.environ.get("NIDO_NATIVE_THREADS","1")) if workers is None else workers
    if type(workers) is not int or not 1<=workers<=32:raise ValueError("native workers must be 1..32")
    if fn(f,cv,*f.shape,rank,workers): raise RuntimeError("native rank failed")
    order=np.argsort(rank,kind="stable")
    return rank,list(np.split(order,np.flatnonzero(np.diff(rank[order]))+1))

def cupy_batch(simulator):
    """Adapt explicit GPU-array simulator to CPU optimizer. CuPy is optional.

    No automatic host/device execution claims; caller installs compatible CuPy.
    """
    import cupy as cp
    def batch(x):
        f,g=simulator(cp.asarray(x))
        return cp.asnumpy(f),cp.asnumpy(g)
    return batch
