import argparse
import json
from .core import Config, optimize
from .problems import zdt1, zdt2, dtlz2, shifted_sphere, truss_toy
from .engineering import rc_lowpass, cantilever

def main():
    parser = argparse.ArgumentParser(description="AetherNIDO")
    parser.add_argument("--problem", choices=["zdt1","zdt2","dtlz2","sphere","truss","rc","cantilever"], default="zdt1")
    parser.add_argument("--algorithm", choices=["nsga2","nsga2-fast","de","random","nsga3","moead","surrogate"], default="nsga2")
    for name, default in [("dim",8),("population",100),("generations",100),("seed",42),("workers",1)]:
        parser.add_argument("--"+name, type=int, default=default)
    parser.add_argument("--archive", action="store_true", help="return all evaluated nondominated designs")
    parser.add_argument("--checkpoint")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    fixed = {"rc":rc_lowpass,"cantilever":cantilever}
    p = fixed[args.problem]() if args.problem in fixed else dict(zdt1=zdt1,zdt2=zdt2,dtlz2=dtlz2,sphere=shifted_sphere,truss=truss_toy)[args.problem](args.dim)
    cfg = Config(population=args.population,generations=args.generations,seed=args.seed,
                 workers=args.workers,algorithm=args.algorithm,archive=args.archive)
    r = optimize(p,cfg,checkpoint=args.checkpoint,resume=args.resume)
    print(json.dumps(dict(problem=p.name,algorithm=cfg.algorithm,evaluations=r.evaluations,
                          generation=r.generation,x=r.x.tolist(),f=r.f.tolist(),
                          violation=r.violation.tolist()),allow_nan=False))

if __name__ == "__main__":
    main()
