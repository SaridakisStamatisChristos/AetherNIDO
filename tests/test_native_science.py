import os
import numpy as np
import pytest
from nido import *
from nido.core import _quadratic_ranks
from nido.native import native_ranks

def test_native_rank_oracle():
    rng=np.random.default_rng(42)
    for m in (2,3,5,12):
        for n in (1,7,50):
            for _ in range(10):
                f=rng.integers(-5,5,(n,m));cv=rng.choice([0,0,0,.1,.2],n)
                a=native_ranks(f,cv)
                if a is None:
                    if os.environ.get("NIDO_REQUIRE_NATIVE")=="1": pytest.fail("native library missing")
                    pytest.skip("optional compiled library not built")
                b=_quadratic_ranks(f,cv)
                np.testing.assert_array_equal(a[0],b[0])
                for x,y in zip(a[1],b[1]): np.testing.assert_array_equal(x,y)

def test_lhs():
    x=latin_hypercube(20,3)
    for c in x.T: np.testing.assert_array_equal(np.sort((20*c).astype(int)),np.arange(20))

def test_sensitivity():
    s=sensitivity(lambda x:x[0],[0,0],[1,1],samples=3000)
    assert abs(s["total"][0]-1)<.1 and s["total"][1]==0
    assert abs(s["first"][1])<.1 and s["evaluations"]==12000

def test_identification():
    t=np.arange(5.)
    r=identify(lambda x:x[0]*t,[0,2,4,6,8],[0],[4],
               cfg=ScalarConfig(budget=200,population=16))
    assert abs(r.x[0]-2)<.05

def test_cv():
    x=np.arange(12.)[:,None]/12
    a=cross_validate_gp(x,2*x[:,0]+1,folds=3)
    assert a["best"]=="linear" and a["rmse"]["linear"]<1e-10

def test_multifidelity():
    from nido.problems import zdt1
    from dataclasses import replace
    lo=zdt1(4);calls=[]
    def objective(x): calls.append(x.copy());return lo.objective(x)+1
    hi=replace(lo,objective=objective)
    a=multifidelity(lo,hi,low_budget=40,high_budget=12)
    assert a.low_evaluations==40 and a.high_evaluations==len(calls)==12
    np.testing.assert_allclose(a.result.f,np.stack([lo.objective(x)+1 for x in a.result.x]))

def test_native_parallel_and_sse2_oracle():
    rng=np.random.default_rng(99)
    for m in (3,4,9):
        f=rng.integers(-4,5,(300,m))
        cv=np.zeros(300);cv[::13]=.1
        a=native_ranks(f,cv,workers=4)
        if a is None:
            if os.environ.get("NIDO_REQUIRE_NATIVE")=="1":pytest.fail("native backend missing")
            pytest.skip("optional compiled library not built")
        b=_quadratic_ranks(f,cv)
        c=native_ranks(f,cv,workers=1)
        np.testing.assert_array_equal(a[0],b[0])
        np.testing.assert_array_equal(a[0],c[0])
        assert len(a[1])==len(b[1])
        for x,y in zip(a[1],b[1]):np.testing.assert_array_equal(x,y)

def test_gpu_bridge_when_hardware_available():
    from nido.native import cupy_batch
    cp=pytest.importorskip("cupy")
    try:
        if cp.cuda.runtime.getDeviceCount()<1:pytest.skip("no CUDA device")
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("CUDA runtime unavailable")
    from nido.core import evaluate
    p=Problem("gpu",[0],[1],lambda x:None,2,batch=cupy_batch(lambda x:(cp.column_stack((x[:,0],1-x[:,0])),cp.empty((len(x),0)))))
    f,cv=evaluate(p,np.array([[.2],[.4]]))
    np.testing.assert_allclose(f,[[.2,.8],[.4,.6]])
    np.testing.assert_allclose(cv,0)
