"""Validate equal budgets and summarize raw benchmark records."""
import json
import statistics
import sys
from collections import defaultdict

def summarize(data):
    groups=defaultdict(list)
    for row in data["records"]:
        groups[(row["problem"],row["algorithm"])].append(row)
    result=[]
    for (problem,algorithm),rows in sorted(groups.items()):
        if len({r["seed"] for r in rows})!=len(rows):
            raise ValueError("duplicate benchmark seed")
        peers=[r for r in data["records"] if r["problem"]==problem]
        if len({r["evaluations"] for r in peers})!=1:
            raise ValueError("unequal evaluation budgets")
        if set(r["seed"] for r in rows)!=set(r["seed"] for r in peers):
            raise ValueError("unmatched seeds")
        summary={"problem":problem,"algorithm":algorithm,"seeds":len(rows),
                 "evaluations":rows[0]["evaluations"]}
        for metric in ("hv","igd","seconds"):
            vals=[r[metric] for r in rows if r[metric] is not None]
            if vals:
                summary[metric+"_median"]=statistics.median(vals)
                summary[metric+"_min"]=min(vals)
                summary[metric+"_max"]=max(vals)
        result.append(summary)
    return result

if __name__=="__main__":
    with open(sys.argv[1],encoding="utf-8") as inp:
        print(json.dumps(summarize(json.load(inp)),indent=2,allow_nan=False))
