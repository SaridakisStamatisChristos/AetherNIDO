from dataclasses import replace
import numpy as np
import pytest
from nido import Problem, Config, optimize, hypervolume_2d, igd
from nido.core import ranks_and_fronts, crowding, survival, sbx, mutate
from nido.problems import zdt1, dtlz2

def test_fronts_and_constraint_dominance():
    f = np.array([[1,2],[2,1],[3,3],[0,0],[4,4],[1,2.]])
    ranks, fronts = ranks_and_fronts(f,np.array([0,0,0,2,1,0]))
    assert ranks.tolist() == [0,0,1,3,2,0]
    assert set(fronts[0]) == {0,1,5}

def test_crowding_noncontiguous():
    f = np.array([[9,9],[0,4],[8,8],[1,3],[2,2],[3,1],[4,0.]])
    d = crowding(f,np.array([1,3,4,5,6]))
    assert np.isinf(d[[0,4]]).all()
    np.testing.assert_allclose(d[1:-1],1.)
    x = np.arange(len(f))[:,None]
    sx, _, _ = survival(x,f,np.zeros(len(f)),2)
    assert set(sx[:,0]) == {1,6}

def test_dominance_against_reference():
    rng = np.random.default_rng(4)
    for _ in range(50):
        f = rng.integers(0,8,(20,3))
        cv = rng.integers(0,3,20)
        rank,_ = ranks_and_fronts(f,cv)
        left = set(range(len(f)))
        level = 0
        def dom(i,j):
            return cv[i]<cv[j] or (cv[i]==cv[j]==0 and all(f[i]<=f[j]) and any(f[i]<f[j]))
        while left:
            front = {i for i in left if not any(dom(j,i) for j in left)}
            assert front == {i for i in left if rank[i]==level}
            left -= front
            level += 1

@pytest.mark.parametrize("algorithm",["nsga2","de","random","nsga3","moead","surrogate"])
def test_budget_determinism_and_bounds(algorithm):
    p = zdt1(5)
    c = Config(population=21,generations=8,algorithm=algorithm)
    a = optimize(p,c)
    b = optimize(p,replace(c,workers=2))
    assert a.evaluations == 189 and a.generation == 8
    np.testing.assert_array_equal(a.x,b.x)
    np.testing.assert_array_equal(a.f,b.f)
    assert np.all((a.x>=0)&(a.x<=1)) and a.feasible.all()
    np.testing.assert_allclose(a.f,np.stack([p.objective(x) for x in a.x]))
    ranks,_ = ranks_and_fronts(a.f,a.violation)
    assert not ranks.any()

@pytest.mark.parametrize("algorithm",["nsga2","de","random","nsga3","moead","surrogate"])
def test_resume(tmp_path,algorithm):
    p = zdt1(4)
    c = Config(population=20,generations=10,algorithm=algorithm)
    path = tmp_path/"state.json"
    optimize(p,replace(c,generations=4),checkpoint=path)
    a = optimize(p,c,checkpoint=path,resume=True)
    b = optimize(p,c)
    np.testing.assert_array_equal(a.x,b.x)
    np.testing.assert_array_equal(a.f,b.f)
    assert a.evaluations == b.evaluations
    with pytest.raises(ValueError):
        optimize(p,replace(c,seed=5),checkpoint=path,resume=True)

def test_metrics():
    p = [[1,3],[2,2],[3,1],[3,3],[1,3]]
    assert hypervolume_2d(p,[4,4]) == 6
    assert hypervolume_2d(np.empty((0,2)),[4,4]) == 0
    assert igd([[0,0]],[[3,4]]) == 5

def test_constraints_and_mixed_direction():
    p = Problem("mixed", [0.],[1.],lambda x:[x[0],x[0]],2,
                lambda x:[.2-x[0]],(1,-1))
    a = optimize(p,Config(population=25,generations=10))
    assert a.feasible.all() and np.all(a.x>=.2)
    np.testing.assert_allclose(a.f[:,0],a.f[:,1])
    impossible = replace(p,constraints=lambda x:[1+x[0]])
    b = optimize(impossible,Config(population=10,generations=2))
    assert not b.feasible.any()

def test_operators():
    rng = np.random.default_rng(2)
    c = Config(mutation=1)
    for _ in range(100):
        a,b = sbx(rng.random(8),rng.random(8),c,rng)
        for x in (a,b,mutate(a,c,rng)):
            assert np.isfinite(x).all() and np.all((x>=0)&(x<=1))

def test_invalid_and_zero_budget():
    with pytest.raises(ValueError):
        Problem("bad",[1],[1],lambda x:[0,0],2)
    p = zdt1(4)
    with pytest.raises(ValueError):
        optimize(replace(p,objective=lambda x:[np.nan,1]),Config(generations=0))
    assert optimize(p,Config(population=8,generations=0)).evaluations == 8

def test_dtlz2_on_front():
    p = dtlz2()
    x = np.full(12,.5)
    assert np.isclose(np.linalg.norm(p.objective(x)),1)
