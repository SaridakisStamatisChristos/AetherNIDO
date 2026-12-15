import numpy as np
import pytest
from nido import Config,optimize,simulator_problem
from nido.engineering import rc_lowpass,cantilever

def test_one_call_per_candidate():
    calls=[]
    def sim(x):
        calls.append(x.copy())
        return {"a":x[0],"b":1-x[0],"g":.2-x[0]}
    p=simulator_problem("count",[0],[1],sim,["a","b"],["g"],revision="v1")
    r=optimize(p,Config(population=12,generations=5))
    assert len(calls)==r.evaluations==72 and r.feasible.all()

def test_revision_required():
    with pytest.raises(ValueError):
        simulator_problem("bad",[0],[1],lambda x:{},["a","b"],revision="")

def test_missing_metric():
    p=simulator_problem("bad",[0],[1],lambda x:{"a":1},["a","b"],revision="v1")
    with pytest.raises(ValueError,match="missing simulator metric"):
        optimize(p,Config(population=4,generations=0))

def test_rc_exact_cutoff():
    p=rc_lowpass()
    x=np.array([1000,1/(2*np.pi*1000*1000)])
    f,g=p.joint(x)
    assert np.isclose(f[0],0) and g[0]<=0

def test_beam_scaling():
    p=cantilever()
    a,_=p.joint(np.array([.01,.01]))
    b,_=p.joint(np.array([.01,.02]))
    np.testing.assert_allclose(b/a,[2,1/8])

@pytest.mark.parametrize("make",[rc_lowpass,cantilever])
def test_engineering_optimization(make):
    p=make()
    r=optimize(p,Config(population=24,generations=10))
    assert r.feasible.all()
    np.testing.assert_allclose(r.f,np.stack([p.joint(x)[0] for x in r.x]))
