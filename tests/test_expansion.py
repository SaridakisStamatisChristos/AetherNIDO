import numpy as np
import pytest
from nido import *

def test_permutation_exact_budget_and_validity():
    seen=[]
    def f(x):
        assert sorted(x)==list(range(7));seen.append(x)
        return [sum(abs(i-j) for i,j in enumerate(x)),sum(abs(i-j) for i,j in enumerate(x[::-1]))]
    p=PermutationProblem("routing",7,f)
    a=optimize_permutation(p,Config(population=13,generations=5,archive=True))
    assert a.evaluations==len(seen)==78
    assert all(sorted(row)==list(range(7)) for row in a.x)
    np.testing.assert_allclose(a.f,np.stack([f(tuple(row)) for row in a.x]))

def test_active_learning():
    calls=[]
    def f(x):calls.append(x.copy());return float(x[0]**2)
    a=active_learning(f,[0],[1],budget=12,initial=5,pool=32)
    assert a["evaluations"]==len(calls)==12
    np.testing.assert_allclose(a["y"],a["x"][:,0]**2)
    q=predictive_uncertainty(a["x"],a["y"],[[.2],[.4]])
    assert np.all(q["lower"]<=q["mean"]) and np.all(q["mean"]<=q["upper"])

def test_hybrid_exact_budget():
    from nido.problems import zdt1
    p=zdt1(4)
    a,meta=auto_optimize(p,budget=160,seed=2)
    assert a.evaluations==160 and meta["allocations"]["bayes"]>0
    np.testing.assert_allclose(a.f,np.stack([p.objective(x) for x in a.x]))
    b,meta=auto_optimize(p,budget=17,seed=2,reference=[1.1,10.1])
    assert b.evaluations==17 and meta["strategy"]=="sequential-bayesian"

def test_observers():
    from nido.problems import zdt1
    p=zdt1(4);rows=[]
    a=optimize(p,Config(population=8,generations=3),observer=rows.append)
    assert [r["evaluations"] for r in rows]==[8,16,24,32]
    rows=[]
    b=bayesian_optimize(p,BayesianConfig(budget=10,initial=6,pool=32),reference=[1.1,10.1],observer=rows.append)
    assert [r["evaluations"] for r in rows]==[6,7,8,9,10]
