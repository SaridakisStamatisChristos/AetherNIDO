"""BoTorch finite-pool sequential log-EHVI comparator, CPU, equal budgets."""
import json,platform,time
import numpy as np
import torch
import botorch
from botorch.models import SingleTaskGP
from botorch.fit import fit_gpytorch_mll
from botorch.acquisition.multi_objective.logei import qLogExpectedHypervolumeImprovement
from botorch.utils.multi_objective.box_decompositions.non_dominated import NondominatedPartitioning
from botorch.sampling.normal import SobolQMCNormalSampler
from gpytorch.mlls import ExactMarginalLogLikelihood
from nido import BayesianConfig,bayesian_optimize,hypervolume_2d,igd
from nido.science import latin_hypercube
from nido.archive import nondominated_indices
from nido.problems import zdt1,zdt2

def botorch_run(p,budget,seed):
    torch.manual_seed(seed);torch.set_num_threads(1)
    rng=np.random.default_rng(seed)
    x=latin_hypercube(8,4,seed)
    f=np.stack([p.objective(a) for a in x])
    ref=torch.tensor([-1.1,-10.1],dtype=torch.double)
    for step in range(8,budget):
        tx=torch.tensor(x,dtype=torch.double)
        ty=-torch.tensor(f,dtype=torch.double)
        model=SingleTaskGP(tx,ty)
        fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood,model),
                         optimizer_kwargs={"options":{"maxiter":60}})
        partition=NondominatedPartitioning(ref_point=ref,Y=ty)
        acq=qLogExpectedHypervolumeImprovement(model=model,ref_point=ref.tolist(),partitioning=partition,
                     sampler=SobolQMCNormalSampler(sample_shape=torch.Size([64]),seed=seed+step))
        idx=nondominated_indices(f,np.zeros(len(f)))
        local=np.clip(x[rng.choice(idx,64)]+rng.normal(0,.12,(64,4)),0,1)
        pool=np.vstack((local,rng.random((64,4))))
        seen={tuple(a) for a in x};pool=np.array([a for a in pool if tuple(a) not in seen])
        with torch.no_grad():scores=acq(torch.tensor(pool,dtype=torch.double).unsqueeze(1))
        y=pool[int(scores.argmax())]
        x=np.vstack((x,y));f=np.vstack((f,p.objective(y)))
    return f[nondominated_indices(f,np.zeros(len(f)))],len(x)

def main():
    rows=[];t=np.linspace(0,1,1001);budget=24
    for name,make,y in [("zdt1",zdt1,1-np.sqrt(t)),("zdt2",zdt2,1-t*t)]:
        for seed in range(3):
            p=make(4)
            for alg in ("native-ehvi","botorch-log-ehvi"):
                start=time.perf_counter()
                if alg=="native-ehvi":
                    a=bayesian_optimize(p,BayesianConfig(budget=budget,initial=8,pool=128,seed=seed),reference=[1.1,10.1]);f,count=a.f,a.evaluations
                else:f,count=botorch_run(p,budget,seed)
                if count!=budget:raise RuntimeError("budget mismatch")
                rows.append(dict(problem=name,algorithm=alg,seed=seed,evaluations=count,
                    seconds=time.perf_counter()-start,hv=hypervolume_2d(f,[1.1,1.1]),igd=igd(f,np.c_[t,y])))
    print(json.dumps(dict(platform=platform.platform(),python=platform.python_version(),torch=torch.__version__,
                          botorch=botorch.__version__,records=rows),indent=2,allow_nan=False))

if __name__=="__main__":main()
