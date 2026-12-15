"""Equal-evaluation comparison, raw per-seed records, no performance claim."""
import argparse
import json
import platform
import time
import numpy as np
from nido import Config, optimize, hypervolume_2d, igd
from nido.problems import zdt1, zdt2

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds",type=int,default=5)
    parser.add_argument("--population",type=int,default=80)
    parser.add_argument("--generations",type=int,default=60)
    parser.add_argument("--dim",type=int,default=8)
    args = parser.parse_args()
    rows = []
    t = np.linspace(0,1,1001)
    for name, make, y in [("zdt1",zdt1,1-np.sqrt(t)),("zdt2",zdt2,1-t*t)]:
        reference = np.column_stack((t,y))
        for algorithm in ("random","nsga2","de","nsga3","moead","surrogate"):
            for seed in range(args.seeds):
                start = time.perf_counter()
                r = optimize(make(args.dim),Config(args.population,args.generations,seed,algorithm))
                elapsed = time.perf_counter()-start
                f = r.f[r.feasible]
                rows.append(dict(problem=name,algorithm=algorithm,seed=seed,
                                 evaluations=r.evaluations,seconds=elapsed,
                                 hv=hypervolume_2d(f,[1.1,1.1]),igd=igd(f,reference)))
    print(json.dumps(dict(python=platform.python_version(),numpy=np.__version__,
                          platform=platform.platform(),settings=vars(args),records=rows),
                     indent=2,allow_nan=False))

if __name__ == "__main__":
    main()
