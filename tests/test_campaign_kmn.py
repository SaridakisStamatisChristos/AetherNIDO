import numpy as np
import pytest
from nido import *
from nido.core import evaluate
from nido.problems import zdt1

@pytest.mark.parametrize("algorithm",["cmaes","pso","jade","shade","lshade"])
def test_scalar_budget(algorithm):
    calls=[]
    def f(x): calls.append(x.copy());return np.sum((x-.3)**2)
    c=ScalarConfig(algorithm=algorithm,budget=259,population=16,seed=8)
    a=scalar_optimize(f,[0]*3,[1]*3,c)
    assert len(calls)==a.evaluations==259
    assert a.value<=min(np.sum((x-.3)**2) for x in calls[:16])
    assert np.all(np.diff(a.trace)<=0)
    assert np.isclose(a.value,np.sum((a.x-.3)**2))
    b=scalar_optimize(lambda x:np.sum((x-.3)**2),[0]*3,[1]*3,c)
    np.testing.assert_array_equal(a.x,b.x)

def test_mixed():
    p=MixedProblem("m",(Variable("n","integer",1,5),Variable("b","binary"),Variable("c","categorical",choices=("a","b"))),
                   lambda x:[x["n"],5-x["n"]],2,
                   equalities=lambda x:[x["b"]-1],equality_tolerance=0)
    r=optimize_mixed(p,Config(population=20,generations=5,archive=True))
    assert r.evaluations==120 and not r.violation.any()
    assert all(type(x["n"]) is int and x["b"]==1 for x in r.designs)
    assert len({tuple(x.items()) for x in r.designs})==len(r.designs)

def test_robust_mixed_direction():
    p=robust_problem("r",[0],[1],lambda x,s:([x[0]+s,x[0]+s],[s-x[0]]),
                     [0,.5],2,directions=(1,-1),revision="v1")
    f,g=p.joint(np.array([.3]))
    np.testing.assert_allclose(f,[.8,.3]);np.testing.assert_allclose(g,[.2])

def test_batch():
    p=Problem("batch",[0],[1],lambda x:None,2,batch=lambda x:(np.c_[x[:,0],1-x[:,0]],(.2-x)))
    f,cv=evaluate(p,np.array([[.1],[.5]]))
    np.testing.assert_allclose(f,[[.1,.9],[.5,.5]])
    np.testing.assert_allclose(cv,[.1,0])
    with pytest.raises(ValueError):evaluate(p,np.array([[.2]]),2)

def test_portfolio_budget():
    p=zdt1(4);c=PortfolioConfig(budget=127,population=16)
    a=optimize_portfolio(p,c);b=optimize_portfolio(p,c)
    assert a.result.evaluations==127 and sum(a.allocations.values())==111
    assert set(a.allocations)==set(c.arms)
    assert all(v>0 for v in a.allocations.values())
    np.testing.assert_array_equal(a.result.x,b.result.x)
    np.testing.assert_allclose(a.result.f,np.stack([p.objective(x) for x in a.result.x]))
