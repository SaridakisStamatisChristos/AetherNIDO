"""Selected CEC2009 UF problems and external WFG/BBOB bridges."""
import numpy as np
from .core import Problem

def uf1(dim=30):
    if dim<3:raise ValueError("UF1 requires >=3 variables")
    j=np.arange(2,dim+1)
    odd=j%2==1;even=~odd
    def objective(x):
        y=x[1:]-np.sin(6*np.pi*x[0]+j*np.pi/dim)
        return np.array([x[0]+2*np.mean(y[odd]**2),1-np.sqrt(x[0])+2*np.mean(y[even]**2)])
    return Problem("uf1",np.r_[0.,np.full(dim-1,-1.)],np.ones(dim),objective,2)

def uf2(dim=30):
    if dim<3:raise ValueError("UF2 requires >=3 variables")
    j=np.arange(2,dim+1);odd=j%2==1;even=~odd
    def objective(x):
        phase=6*np.pi*x[0]+j*np.pi/dim
        amp=.3*x[0]**2*np.cos(24*np.pi*x[0]+4*j*np.pi/dim)+.6*x[0]
        y=x[1:]-amp*np.where(odd,np.cos(phase),np.sin(phase))
        return np.array([x[0]+2*np.mean(y[odd]**2),1-np.sqrt(x[0])+2*np.mean(y[even]**2)])
    return Problem("uf2",np.r_[0.,np.full(dim-1,-1.)],np.ones(dim),objective,2)

def wfg(index=1,dim=8,objectives=2):
    from pymoo.problems import get_problem
    if not 1<=index<=9:raise ValueError("WFG index 1..9")
    if objectives<2:raise ValueError("WFG requires >=2 objectives")
    step=objectives-1
    k=max(2,(4+step-1)//step)*step
    if dim<=k or (index in (2,3) and (dim-k)%2):raise ValueError("invalid WFG position/distance dimensions")
    p=get_problem(f"wfg{index}",n_var=dim,n_obj=objectives,k=k)
    return Problem(f"wfg{index}",p.xl,p.xu,lambda x:np.asarray(p.evaluate(x)),objectives)

def bbob(index,instance=1,dim=5):
    import ioh
    p=ioh.get_problem(index,instance,dim,ioh.ProblemClass.BBOB)
    return p,np.full(dim,-5.),np.full(dim,5.)
