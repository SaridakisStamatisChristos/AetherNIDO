import argparse
import json
from .core import Config, optimize
from .problems import zdt1, zdt2, dtlz2, shifted_sphere, truss_toy
from .engineering import rc_lowpass, cantilever
from .bayesian import BayesianConfig,bayesian_optimize
from .hybrid import auto_optimize
from .portfolio import PortfolioConfig,optimize_portfolio
from .designer import problem_from_spec
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description="AetherNIDO")
    parser.add_argument("--problem", choices=["zdt1","zdt2","dtlz2","sphere","truss","rc","cantilever","custom"], default="zdt1")
    parser.add_argument("--algorithm", choices=["nsga2","nsga2-fast","de","random","nsga3","moead","surrogate","bayesian","auto","portfolio"], default="nsga2")
    for name, default in [("dim",8),("population",100),("generations",100),("seed",42),("workers",1)]:
        parser.add_argument("--"+name, type=int, default=default)
    parser.add_argument("--archive", action="store_true", help="return all evaluated nondominated designs")
    parser.add_argument("--spec",help="custom problem JSON file")
    parser.add_argument("--reference",nargs="+",type=float)
    parser.add_argument("--checkpoint")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    fixed = {"rc":rc_lowpass,"cantilever":cantilever}
    if args.problem=="custom":
        if not args.spec:parser.error("--spec required for custom problem")
        p=problem_from_spec(json.loads(Path(args.spec).read_text(encoding="utf-8")))
    else:
        p = fixed[args.problem]() if args.problem in fixed else dict(zdt1=zdt1,zdt2=zdt2,dtlz2=dtlz2,sphere=shifted_sphere,truss=truss_toy)[args.problem](args.dim)
    budget=args.population*(args.generations+1)
    if args.algorithm in ("bayesian","auto","portfolio"):
        if args.algorithm!="bayesian" and (args.resume or args.checkpoint):parser.error("checkpoint not available for portfolio or auto")
        if args.algorithm=="bayesian":
            mode="auto" if args.reference or p.n_objectives>2 else "parego"
            r=bayesian_optimize(p,BayesianConfig(budget=budget,initial=min(12,budget),seed=args.seed,acquisition=mode),reference=args.reference,checkpoint=args.checkpoint,resume=args.resume)
        elif args.algorithm=="auto":r,_=auto_optimize(p,budget=budget,seed=args.seed,reference=args.reference)
        else:r=optimize_portfolio(p,PortfolioConfig(budget=budget,population=args.population,seed=args.seed,arms=("nsga2-fast","de","random","bayes"))).result
        print(json.dumps(dict(problem=p.name,algorithm=args.algorithm,evaluations=r.evaluations,generation=r.generation,x=r.x.tolist(),f=r.f.tolist(),violation=r.violation.tolist()),allow_nan=False))
        return
    cfg = Config(population=args.population,generations=args.generations,seed=args.seed,
                 workers=args.workers,algorithm=args.algorithm,archive=args.archive)
    r = optimize(p,cfg,checkpoint=args.checkpoint,resume=args.resume)
    print(json.dumps(dict(problem=p.name,algorithm=cfg.algorithm,evaluations=r.evaluations,
                          generation=r.generation,x=r.x.tolist(),f=r.f.tolist(),
                          violation=r.violation.tolist()),allow_nan=False))

if __name__ == "__main__":
    main()
