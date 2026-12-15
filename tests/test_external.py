import importlib.util
import os
import numpy as np
import pytest
from nido import external_optimize,BayesianConfig,bayesian_optimize
from nido.problems import zdt1,dtlz2
from nido.suites import uf1,uf2,wfg,bbob

def need(name):
    if importlib.util.find_spec(name) is None:
        if os.environ.get("NIDO_REQUIRE_EXTERNAL")=="1":pytest.fail("required library missing: "+name)
        pytest.skip("optional backend")

@pytest.mark.parametrize("algorithm,module",[("sms-emoa","pymoo"),("rvea","pymoo"),("mo-cma-es","deap"),("pagmo-nsga2","pygmo")])
def test_external(algorithm,module):
    need(module)
    p=zdt1(4)
    a=external_optimize(p,algorithm,population=8,generations=3,seed=2)
    assert a.evaluations==32 and a.feasible.all()
    assert np.all((a.x>=0)&(a.x<=1))
    np.testing.assert_allclose(a.f,np.stack([p.objective(x) for x in a.x]))

def test_uf_front():
    x=.4;j=np.arange(2,9);phase=6*np.pi*x+j*np.pi/8
    for p,y in [(uf1(8),np.sin(phase)),(uf2(8),(.3*x*x*np.cos(24*np.pi*x+4*j*np.pi/8)+.6*x)*np.where(j%2,np.cos(phase),np.sin(phase)))]:
        np.testing.assert_allclose(p.objective(np.r_[x,y]),[x,1-np.sqrt(x)])

def test_wfg_bbob():
    need("pymoo");need("ioh")
    p=wfg(1);assert p.objective((p.lower+p.upper)/2).shape==(2,)
    f,lo,hi=bbob(1);assert np.isfinite(f((lo+hi)/2))

def test_mc_many_objective():
    p=dtlz2(5,3);c=BayesianConfig(budget=14,initial=6,pool=32,acquisition="mc-ehvi")
    a=bayesian_optimize(p,c,reference=[3.,3.,3.])
    b=bayesian_optimize(p,c,reference=[3.,3.,3.])
    assert a.evaluations==14
    np.testing.assert_array_equal(a.x,b.x)
    np.testing.assert_allclose(a.f,np.stack([p.objective(x) for x in a.x]))
