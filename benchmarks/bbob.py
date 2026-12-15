"""Official IOH BBOB functions; separate environment from NumPy 1.x competitors."""
import json,platform,time
import numpy as np
from nido import ScalarConfig,scalar_optimize
from nido.suites import bbob

def main():
    rows=[]
    for index in (1,3,8,15,21):
        for seed in range(5):
            for alg in ("cmaes","pso","jade","shade","lshade"):
                p,lo,hi=bbob(index,instance=1,dim=5)
                start=time.perf_counter()
                a=scalar_optimize(p,lo,hi,ScalarConfig(algorithm=alg,budget=512,population=24,seed=seed))
                if a.evaluations!=512 or p.state.evaluations!=512:raise RuntimeError("evaluation counter mismatch")
                rows.append(dict(problem=f"bbob-{index}",algorithm=alg,seed=seed,evaluations=a.evaluations,
                    seconds=time.perf_counter()-start,value=a.value))
    print(json.dumps(dict(platform=platform.platform(),python=platform.python_version(),numpy=np.__version__,records=rows),indent=2,allow_nan=False))

if __name__=="__main__":main()
