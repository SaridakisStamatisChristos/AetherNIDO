import numpy as np
import pytest
from dataclasses import replace
from nido import Config,optimize
from nido.core import ranks_and_fronts,_quadratic_ranks
from nido.fast import batched_offspring
from nido.problems import zdt1

@pytest.mark.parametrize("kind",["integer","continuous","chain","antichain","duplicate","infeasible"])
def test_rank_sweep_oracle(kind):
    rng=np.random.default_rng(42)
    for n in [1,2,7,30,100]:
        for _ in range(10):
            f=rng.random((n,2))
            cv=rng.choice([0.,0.,0.,.1,.2],n)
            if kind=="integer": f=rng.integers(-3,4,(n,2))
            if kind=="chain": f=np.column_stack([np.arange(n)]*2);cv[:]=0
            if kind=="antichain": f=np.column_stack([np.arange(n),-np.arange(n)]);cv[:]=0
            if kind=="duplicate": f[:]=1;cv[:]=0
            if kind=="infeasible": cv+=1
            a,af=ranks_and_fronts(f,cv)
            b,bf=_quadratic_ranks(f,cv)
            np.testing.assert_array_equal(a,b)
            assert len(af)==len(bf)
            for x,y in zip(af,bf): np.testing.assert_array_equal(x,y)

def test_fast_operators_and_resume(tmp_path):
    p=zdt1(4)
    cfg=Config(population=21,generations=9,algorithm="nsga2-fast",seed=7)
    a=optimize(p,cfg)
    path=tmp_path/"state.json"
    optimize(p,replace(cfg,generations=4),checkpoint=path)
    b=optimize(p,cfg,checkpoint=path,resume=True)
    np.testing.assert_array_equal(a.x,b.x)
    np.testing.assert_array_equal(a.f,b.f)
    assert a.evaluations==210 and a.feasible.all()
    assert np.all((a.x>=0)&(a.x<=1))
    np.testing.assert_allclose(a.f,np.stack([p.objective(x) for x in a.x]))

def test_no_variation():
    rng=np.random.default_rng(1)
    x=rng.random((11,3))
    f=x[:,:2]
    c=Config(population=11,algorithm="nsga2-fast",crossover=0,mutation=0)
    y=batched_offspring(x,f,np.zeros(len(x)),c,rng)
    assert all(any(np.array_equal(a,b) for b in x) for a in y)
