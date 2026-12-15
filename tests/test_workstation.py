import time
import pytest
from nido.workstation import Workstation,validate

def settings():return dict(problem="zdt1",algorithm="nsga2-fast",dim=4,population=8,generations=2,seed=1)

def test_workstation_run():
    ws=Workstation();key=ws.submit(settings())
    deadline=time.monotonic()+10
    while time.monotonic()<deadline:
        row=ws.snapshot()[key]
        if row["state"]!="running":break
        time.sleep(.01)
    assert row["state"]=="completed" and row["evaluations"]==24 and row["result"]["f"]

def test_limits():
    s=settings();s["algorithm"]="exec"
    with pytest.raises(ValueError):validate(s)
    s=settings();s["population"]=128;s["generations"]=200
    with pytest.raises(ValueError):validate(s)
