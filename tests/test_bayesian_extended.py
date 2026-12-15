from dataclasses import replace
import numpy as np
import pytest
from nido import Problem,BayesianConfig,bayesian_optimize,simulator_problem
from nido.bayesian import probability_feasible
from nido.problems import dtlz2

def test_probability():
    np.testing.assert_allclose(probability_feasible([0,-1,1],[1,0,0]),[.5,1,0])

@pytest.mark.parametrize("kind",["ehvi","parego","impossible","joint"])
def test_resume_constraints_and_budget(kind,tmp_path):
    if kind=="parego":
        p=dtlz2(5,3);ref=None
    elif kind=="joint":
        p=simulator_problem("joint",[0],[1],lambda x:{"a":x[0],"b":1-x[0],"g":.2-x[0]},
                            ["a","b"],["g"],revision="v1")
        ref=[1.1,1.1]
    else:
        p=Problem(kind,[0],[1],lambda x:[x[0],1-x[0]],2,
                  (lambda x:[1+x[0]]) if kind=="impossible" else (lambda x:[.2-x[0]]))
        ref=[1.1,1.1]
    c=BayesianConfig(budget=18,initial=6,pool=48,seed=5,max_training=10)
    path=tmp_path/"bayes.json"
    optimize=lambda cfg,**kw:bayesian_optimize(p,cfg,reference=ref,**kw)
    optimize(replace(c,budget=10),checkpoint=path)
    a=optimize(c,checkpoint=path,resume=True)
    b=optimize(c)
    for field in ("x","f","violation"):
        np.testing.assert_array_equal(getattr(a,field),getattr(b,field))
    assert a.evaluations==18
    assert a.feasible.all() if kind!="impossible" else not a.feasible.any()
    np.testing.assert_allclose(a.f,np.stack([p.objective(x) for x in a.x]))
    with pytest.raises(ValueError):
        optimize(replace(c,seed=6),checkpoint=path,resume=True)

def test_joint_calls_once():
    calls=[]
    def sim(x):
        calls.append(x.copy())
        return {"a":x[0],"b":1-x[0],"g":.99-x[0]}
    p=simulator_problem("count",[0],[1],sim,["a","b"],["g"],revision="v1")
    a=bayesian_optimize(p,BayesianConfig(budget=12,initial=4,pool=32),reference=[1.1,1.1])
    assert len(calls)==a.evaluations==12
    assert np.isfinite(a.violation).all()
