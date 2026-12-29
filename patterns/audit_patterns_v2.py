# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
import json, numpy as np
from patterns import *
def block_cross(a,b,rng):
    out=a.copy()
    for s in range(5):
        if rng.random()<0.5: out[s*3:(s+1)*3]=b[s*3:(s+1)*3]
    return out
def run(seeds):
    bs=[];ds=[];bd=[]
    for seed in seeds:
        rng=np.random.default_rng(seed+777); X,y=generate(seed)
        def viab(fn,same,n=200):
            ok=0
            for _ in range(n):
                i=rng.integers(len(X)); pool=np.where(y==y[i])[0] if same else np.where(y!=y[i])[0]
                ok+=viable(fn(X[i],X[pool[rng.integers(len(pool))]],rng))
            return ok/n
        bs.append(viab(block_cross,True)); ds.append(viab(crossover,True)); bd.append(viab(block_cross,False))
    out=dict(Q1=float(np.mean(bs)),dim=float(np.mean(ds)),block_diff=float(np.mean(bd)))
    checks=[out["Q1"]>=0.70,out["Q1"]>out["dim"]+0.15,out["block_diff"]<=out["Q1"]-0.20]
    return out,checks
res={}
for name,seeds in [("C",range(2026123110,2026123118)),("D",range(2026223110,2026223118))]:
    out,checks=run(list(seeds)); res[name]={"values":out,"checks":checks,"score":int(sum(checks))}
    print(name,sum(checks),"/3",checks,json.dumps(out))
json.dump(res,open(__file__.replace("audit_patterns_v2.py","results_patterns_v2.json"),"w"),indent=1)
