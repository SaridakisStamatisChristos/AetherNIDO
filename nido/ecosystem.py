"""Lazy adapters to inspected Aether APIs. Install only the required package.

The source refs in ecosystem-lock.json are the tested contract targets.
No implicit network, cloud service, or arbitrary remote execution.
"""
from types import SimpleNamespace
import hashlib
import json
import numpy as np
from .adapters import simulator_problem

def physics_oscillator():
    from aetherphysics.oscillators import free_oscillator
    t=np.linspace(0,5,101)
    def sim(x):
        k,c=x
        y=free_oscillator(t,1.,k,c,1.,0.)
        return {"error":float(np.mean(y*y)),"damping":float(c),"residual":abs(y[-1])-.1}
    return simulator_problem("physics-oscillator",[.2,.1],[20,10],sim,
        ["error","damping"],["residual"],revision="aetherphysics-free-oscillator-v1")

def circuit_filter(target_hz=1000.):
    from aethercircuit.analog import ac
    def sim(x):
        r,c=map(float,x)
        project=dict(schema_version=1,kind="aether-analog",name="RC inverse design",nodes=["0","in","out"],
          components=[dict(id="V1",kind="V",p="in",n="0",dc=0.,ac_magnitude=1.),
                      dict(id="R1",kind="R",p="in",n="out",value=r),
                      dict(id="C1",kind="C",p="out",n="0",value=c)])
        sample=ac(project,[float(target_hz)],output="out",reference="in")["samples"][0]
        return {"error":abs(sample["transfer"]["magnitude"]-2**-.5),"capacitance":c*1e9}
    return simulator_problem("circuit-rc",[100,1e-9],[20000,1e-6],sim,
        ["error","capacitance"],revision=f"aethercircuit-ac-v1:{target_hz}")

def optics_focus(target=.1):
    from aetheroptics.paraxial import paraxial_matrix
    def sim(x):
        focal,length=x
        m=paraxial_matrix([SimpleNamespace(kind="lens",n=1.,focal_m=focal),
                           SimpleNamespace(kind="space",n=1.,distance_m=length)])
        # Parallel input ray: normalized transverse height at sensor = A.
        return {"blur":abs(m[0,0]),"length":length,"target_error":abs(length-target)/target-.5}
    return simulator_problem("optics-focus",[.02,.02],[.2,.2],sim,
        ["blur","length"],["target_error"],revision=f"aetheroptics-abcd-v1:{target}")

def materials_elastic():
    from aethermaterials.elastic import isotropic,apply
    def sim(x):
        E,nu=x
        response=apply(isotropic(E,nu),stress_Pa=[1e6,0,0,0,0,0])
        return {"strain":abs(response["strain_engineering"][0]),"modulus":E/1e9}
    return simulator_problem("materials-elastic",[1e9,.05],[200e9,.45],sim,
        ["strain","modulus"],revision="aethermaterials-isotropic-v1")

def fluid_diffusion():
    from aetherfluid.model import GridSpec
    from aetherfluid.numerics.transport import scalar_step
    g=GridSpec(8,8,1.,1.)
    c=np.zeros((8,8));c[3:5,3:5]=1.
    u=np.zeros((8,9));v=np.zeros((9,8))
    def sim(x):
        diffusion,dt=map(float,x)
        s={"boundary":{k:{"kind":"periodic"} for k in ("left","right","bottom","top")},
           "diffusivity_m2_s":diffusion}
        new,diag=scalar_step(c,u,v,g,s,np.zeros_like(c),dt)
        return {"variance":float(np.var(new)),"diffusivity":diffusion,
                "mass_error":abs(diag["balance_error"])-1e-9}
    return simulator_problem("fluid-diffusion",[.001,.001],[.05,.05],sim,
        ["variance","diffusivity"],["mass_error"],revision="aetherfluid-scalar-step-v1")

def control_response():
    from aethercontrol.models import mass_spring
    from aethercontrol.analysis import step_response
    t=np.linspace(0,5,101)
    def sim(x):
        k,b=x
        y=np.asarray(step_response(mass_spring(1.,b,k),t)).reshape(-1)
        return {"tracking":float(np.mean((k*y-1)**2)),"damping":b}
    return simulator_problem("control-response",[.2,.1],[20,10],sim,
        ["tracking","damping"],revision="aethercontrol-step-v1")

def grid_search_local(start,count,target):
    """Actual AetherGrid approved scalar profile, executed locally."""
    from aethergrid.science import grid
    return grid(dict(start=start,count=count,target=target))

def grid_search_remote(grid,start,count,target,*,timeout=120,key=None):
    """Explicit owner-provided Grid session; only approved grid_search profile."""
    from aethergrid.domain import job
    params=dict(start=start,count=count,target=target)
    spec=job("grid_search",params)
    key=key or "nido-"+hashlib.sha256(json.dumps(params,sort_keys=True).encode()).hexdigest()[:32]
    record=grid.submit(spec,key)
    job_id=record["id"]
    finished=grid.wait(job_id,timeout=timeout)
    if finished["state"]!="SUCCEEDED": raise RuntimeError("Grid job did not succeed")
    result=json.loads(grid.result(job_id))
    # Independently validate the bounded approved profile result.
    expected=grid_search_local(start,count,target)
    if result!=expected: raise ValueError("Grid result mismatch")
    return result

PROBLEMS={"physics":physics_oscillator,"circuit":circuit_filter,"optics":optics_focus,
          "materials":materials_elastic,"fluid":fluid_diffusion,"control":control_response}
