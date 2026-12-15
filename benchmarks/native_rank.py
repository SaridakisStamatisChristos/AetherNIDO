"""Reproducible CPU rank comparison; no hard absolute timing gate."""
import json,platform,time
import numpy as np
from nido.native import native_ranks
from nido.core import _quadratic_ranks

def main():
    rows=[]
    for n,m in [(256,3),(1024,5),(1024,12),(2048,5)]:
        rng=np.random.default_rng(42)
        f=rng.random((n,m));cv=np.zeros(n)
        reference=_quadratic_ranks(f,cv)[0]
        for backend in ("numpy-oracle","native-1","native-4"):
            times=[]
            for _ in range(3):
                start=time.perf_counter()
                r=_quadratic_ranks(f,cv) if backend=="numpy-oracle" else native_ranks(f,cv,int(backend[-1]))
                if r is None:raise RuntimeError("native library missing")
                times.append(time.perf_counter()-start)
                np.testing.assert_array_equal(r[0],reference)
            rows.append(dict(n=n,m=m,backend=backend,median_seconds=float(np.median(times)),seconds=times))
    print(json.dumps(dict(platform=platform.platform(),machine=platform.machine(),numpy=np.__version__,records=rows),indent=2))
if __name__=="__main__":main()
