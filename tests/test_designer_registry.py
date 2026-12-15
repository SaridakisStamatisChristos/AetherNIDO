import numpy as np
import pytest
from nido.designer import problem_from_spec,compile_expression
from nido.registry import ExperimentRegistry
from nido.workstation import Workstation
from nido import Config,optimize

def test_custom_design():
    p=problem_from_spec(dict(name="test",variables=[dict(name="x",lower=0,upper=1)],
        objectives=["x*x","(1-x)**2"],constraints=[".2-x"]))
    a=optimize(p,Config(population=12,generations=4,archive=True))
    assert a.feasible.all()
    np.testing.assert_allclose(a.f,np.c_[a.x[:,0]**2,(1-a.x[:,0])**2])

@pytest.mark.parametrize("expr",["__import__('os')","x.__class__","[a for a in x]","x[0]","open('x')","(lambda:1)()","1e999"])
def test_reject_unsafe_expression(expr):
    with pytest.raises(ValueError):compile_expression(expr,["x"])

def test_registry_recovery(tmp_path):
    r=ExperimentRegistry(tmp_path/"history.json")
    r.save({"abc":dict(state="running",settings={})})
    w=Workstation(r)
    assert w.snapshot()["abc"]["state"]=="interrupted"
    assert r.load()["abc"]["state"]=="interrupted"
