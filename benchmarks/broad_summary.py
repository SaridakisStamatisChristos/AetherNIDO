"""Paired nonparametric comparisons; descriptive five-seed evidence only."""
import json,statistics,sys,itertools,math
from collections import defaultdict

def sign_test(differences):
    positive=sum(x>0 for x in differences);negative=sum(x<0 for x in differences)
    n=positive+negative
    if not n:return 1.
    return min(1.,2*sum(math.comb(n,k) for k in range(min(positive,negative)+1))/2**n)

def summarize(rows):
    groups=defaultdict(list)
    for r in rows:groups[r["problem"]].append(r)
    result=[]
    for problem,rs in sorted(groups.items()):
        if len({r["evaluations"] for r in rs})!=1:raise ValueError("unequal budgets")
        metric="value" if "value" in rs[0] else "hv" if "hv" in rs[0] else "igd"
        algs=defaultdict(dict)
        for r in rs:
            if r["seed"] in algs[r["algorithm"]]:raise ValueError("duplicate seed")
            algs[r["algorithm"]][r["seed"]]=r
        stats=[]
        for name,a in algs.items():
            vals=[r[metric] for r in a.values()]
            stats.append(dict(algorithm=name,median=statistics.median(vals),minimum=min(vals),maximum=max(vals),
                              median_seconds=statistics.median(r["seconds"] for r in a.values())))
        pairs=[]
        for a,b in itertools.combinations(sorted(algs),2):
            x,y=algs[a],algs[b]
            if x.keys()!=y.keys():raise ValueError("unmatched seeds")
            d=[x[s][metric]-y[s][metric] for s in x]
            pairs.append(dict(a=a,b=b,median_difference=statistics.median(d),sign_p=sign_test(d)))
        # Holm correction across all comparisons within this problem.
        prev=0.
        for i,p in enumerate(sorted(pairs,key=lambda p:p["sign_p"])):
            prev=max(prev,min(1.,p["sign_p"]*(len(pairs)-i)));p["holm_p"]=prev
        result.append(dict(problem=problem,metric=metric,evaluations=rs[0]["evaluations"],algorithms=stats,pairs=pairs))
    return result

if __name__=="__main__":
    with open(sys.argv[1]) as f:print(json.dumps(summarize(json.load(f)["records"]),indent=2,allow_nan=False))
