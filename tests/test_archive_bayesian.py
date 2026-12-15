from dataclasses import replace
import numpy as np
import pytest
from nido import Config, optimize, ParetoArchive, BayesianConfig, bayesian_optimize
from nido.archive import nondominated_indices
from nido.bayesian import ehvi_2d, GaussianProcess
from nido.core import ranks_and_fronts
from nido.metrics import hypervolume_2d
from nido.problems import zdt1

@pytest.mark.parametrize("m",[2,3,5])
def test_archive_differential(m):
    rng=np.random.default_rng(42)
    for _ in range(30):
        f=rng.integers(-5,5,(50,m))
        cv=rng.integers(0,3,50)
        ranks,_=ranks_and_fronts(f,cv)
        np.testing.assert_array_equal(nondominated_indices(f,cv),np.flatnonzero(ranks==0))
        a=ParetoArchive()
        for i in range(0,50,5):
            a.add(np.arange(i,i+5)[:,None],f[i:i+5],cv[i:i+5])
        np.testing.assert_array_equal(a.data[0][:,0],np.flatnonzero(ranks==0))

@pytest.mark.parametrize("alg",["nsga2","moead","surrogate"])
def test_historical_resume_and_oracle(alg,tmp_path):
    p=zdt1(4)
    seen=[]
    def objective(x):
        f=p.objective(x)
        seen.append((x.copy(),f.copy()))
        return f
    c=Config(population=12,generations=6,algorithm=alg,archive=True)
    observed=replace(p,objective=objective)
    path=tmp_path/"a.json"
    optimize(observed,replace(c,generations=3),checkpoint=path)
    a=optimize(observed,c,checkpoint=path,resume=True)
    assert len(seen)==a.evaluations
    x,f=(np.stack([v[j] for v in seen]) for j in range(2))
    expected=ParetoArchive()
    expected.add(x,f,np.zeros(len(f)))
    np.testing.assert_array_equal(a.x,expected.data[0])
    np.testing.assert_array_equal(a.f,expected.data[1])
    b=optimize(p,c)
    np.testing.assert_array_equal(a.x,b.x)

def test_ehvi_zero_variance_matches_exact_hv():
    rng=np.random.default_rng(7)
    for _ in range(25):
        front=rng.random((12,2))
        query=rng.random((10,2))
        ref=[1.1,1.1]
        baseline=hypervolume_2d(front,ref)
        exact=[hypervolume_2d(np.vstack((front,a)),ref)-baseline for a in query]
        np.testing.assert_allclose(ehvi_2d(query,np.zeros_like(query),front,ref),exact,atol=1e-12)

def test_ehvi_monte_carlo():
    rng=np.random.default_rng(5)
    mu=np.array([[.4,.4]])
    sigma=np.array([[.2,.15]])
    front=np.array([[.2,.8],[.8,.2]])
    ref=np.ones(2)
    draws=rng.normal(mu[0],sigma[0],size=(100000,2))
    # Rectangle union against two fixed points by inclusion-exclusion.
    a,b=draws.T
    pos=lambda v:np.maximum(v,0)
    hv=pos(1-a)*pos(1-b)
    hv-=pos(1-np.maximum(a,.2))*pos(1-np.maximum(b,.8))
    hv-=pos(1-np.maximum(a,.8))*pos(1-np.maximum(b,.2))
    hv+=pos(1-np.maximum(a,.8))*pos(1-np.maximum(b,.8))
    assert abs(ehvi_2d(mu,sigma,front,ref)[0]-hv.mean())<.003

def test_gp_and_bayes_budget():
    x=np.linspace(0,1,8)[:,None]
    y=np.sin(x[:,0])
    mu,std=GaussianProcess().fit(x,y).predict(x)
    np.testing.assert_allclose(mu,y,atol=.01)
    assert np.all(std>=0)
    p=zdt1(3)
    c=BayesianConfig(budget=16,initial=6,pool=64,max_training=10)
    a=bayesian_optimize(p,c,reference=[1.1,10.1])
    b=bayesian_optimize(p,c,reference=[1.1,10.1])
    assert a.evaluations==16 and a.feasible.all()
    np.testing.assert_array_equal(a.x,b.x)
    np.testing.assert_allclose(a.f,np.stack([p.objective(x) for x in a.x]))
