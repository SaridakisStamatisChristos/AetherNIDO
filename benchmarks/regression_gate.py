"""Predeclared quality floors against archived green-run reference.

No hard shared-runner wall-clock gate: noisy scheduling is unsuitable for
absolute timing certification. Report speed ratios and guard algorithm
quality/evaluation budgets with deterministic matched-seed comparisons.
"""
import json,sys,statistics
with open(sys.argv[1]) as f:rows=json.load(f)["records"]
# Frozen floors below verified five-seed medians (run 49553429691).
floors={"zdt1":.82,"zdt2":.46}
for name,floor in floors.items():
    rs=[r for r in rows if r["problem"]==name and r["algorithm"]=="native-nsga2-fast"]
    if len(rs)!=5 or {r["seed"] for r in rs}!=set(range(5)) or any(r["evaluations"]!=2460 for r in rs):
        raise SystemExit("invalid regression cohort "+name)
    med=statistics.median(r["hv"] for r in rs)
    if med<floor:raise SystemExit(f"{name}: quality regression {med} < {floor}")
    print(f"{name}: median HV {med:.8f} >= floor {floor}")
