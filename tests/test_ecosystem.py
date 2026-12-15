import importlib.util
import os
import numpy as np
import pytest
from nido import Config,optimize
from nido.ecosystem import PROBLEMS,grid_search_local

@pytest.mark.parametrize("name,package",[
    ("physics","aetherphysics"),("circuit","aethercircuit"),("optics","aetheroptics"),
    ("materials","aethermaterials"),("fluid","aetherfluid"),("control","aethercontrol")],
    ids=["AetherPhysics","AetherCircuit","AetherOptics","AetherMaterials","AetherFluid","AetherControl"])
def test_real_adapter(name,package):
    if importlib.util.find_spec(package) is None:
        if os.environ.get("NIDO_REQUIRE_ECOSYSTEM")=="1":pytest.fail("required upstream missing")
        pytest.skip("optional upstream not installed")
    p=PROBLEMS[name]()
    a=optimize(p,Config(population=8,generations=2))
    assert a.evaluations==24 and np.isfinite(a.f).all()
    np.testing.assert_allclose(a.f,np.stack([p.joint(x)[0] for x in a.x]))

def test_AetherGrid():
    if importlib.util.find_spec("aethergrid") is None:
        if os.environ.get("NIDO_REQUIRE_ECOSYSTEM")=="1":pytest.fail("required upstream missing")
        pytest.skip("optional upstream not installed")
    assert grid_search_local(0,20,7)=={"index":7,"score":0}
