import numpy as np
import pytest
from nido import Config,optimize
from nido.advanced import reference_directions,associate,normalize_objectives,nsga3_survival
from nido.problems import dtlz2

@pytest.mark.parametrize("m,n",[(2,17),(3,20),(5,30),(10,100)])
def test_reference_directions(m,n):
    w=reference_directions(m,n)
    assert w.shape==(n,m) and np.all(w>=0)
    np.testing.assert_allclose(w.sum(axis=1),1)
    assert len(np.unique(w,axis=0))==n
    assert all(any(np.array_equal(a,b) for a in w) for b in np.eye(m))

def test_association_axes():
    d=np.eye(3)
    idx,dist=associate(d,d)
    np.testing.assert_array_equal(idx,[0,1,2])
    np.testing.assert_allclose(dist,0)
    assert np.isfinite(normalize_objectives(np.ones((5,3)))).all()

def test_niching_keeps_extremes():
    f=np.array([[1.,0.],[.5,.5],[0.,1.]])
    x=f.copy()
    a,_,_=nsga3_survival(x,f,np.zeros(3),2,np.eye(2),np.random.default_rng(1))
    assert len(a)==2
    assert len(np.unique(a,axis=0))==2

@pytest.mark.parametrize("alg",["nsga3","moead","surrogate"])
def test_many_objective(alg):
    p=dtlz2(8,3)
    r=optimize(p,Config(population=16,generations=4,algorithm=alg))
    assert r.evaluations==80 and r.feasible.all() and r.f.shape[1]==3
    np.testing.assert_allclose(r.f,np.stack([p.objective(x) for x in r.x]))
