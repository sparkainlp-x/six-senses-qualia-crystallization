# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
import json, numpy as np
from collections import Counter
from patterns import *
def run_set(seeds):
    agg={}
    for seed in seeds:
        rng=np.random.default_rng(seed+999); X,y=generate(seed)
        assign,ncl=greedy_clusters(X)
        pur=purity(assign,y); shuf=purity(assign,rng.permutation(y))
        d=np.linalg.norm(X[:,None]-X[None],axis=2); same=y[:,None]==y[None]
        iu=np.triu_indices(len(X),1)
        d_same=d[iu][same[iu]].mean(); d_diff=d[iu][~same[iu]].mean()
        motifs=Counter(motif(x) for x in X); top=motifs.most_common(1)[0][1]/len(X)
        ratio=ncl/len(X)
        Xr=rng.uniform(-3,3,X.shape); _,nclr=greedy_clusters(Xr); ratio_r=nclr/len(X)
        def cross_viab(same_fam,n=200):
            ok=0
            for _ in range(n):
                i=rng.integers(len(X))
                pool=np.where(y==y[i])[0] if same_fam else np.where(y!=y[i])[0]
                j=pool[rng.integers(len(pool))]
                ok+=viable(crossover(X[i],X[j],rng))
            return ok/n
        cs,cd=cross_viab(True),cross_viab(False)
        fid=np.mean([fidelity(x,mutate(x,0.05,rng)) for x in X[:60]])
        def mut_viab(rate,n=200):
            return np.mean([viable(mutate(X[rng.integers(len(X))],rate,rng)) for _ in range(n)])
        v05,v60=mut_viab(0.05),mut_viab(0.60)
        rates=[0.0,0.05,0.15,0.30,0.60,0.90]; utils=[]
        for r in rates:
            nov=np.mean([np.linalg.norm(mutate(x,r,rng)-x) for x in X[:40]])
            utils.append(nov*mut_viab(r,120))
        arg=rates[int(np.argmax(utils))]
        # sixth selection, budget 20, candidate children
        kids=np.array([crossover(X[rng.integers(len(X))],X[rng.integers(len(X))],rng) for _ in range(120)])
        coh=np.array([coherence(k) for k in kids]); div=np.array([diversity(k) for k in kids])
        via=np.array([viable(k) for k in kids],dtype=float)
        aware_idx=np.argsort(-(coh+div))[:20]; blind_idx=np.argsort(-coh)[:20]
        rand_idx=rng.choice(len(kids),20,replace=False)
        gate0=sum(viable(x,consent=False) for x in X)
        vals=dict(P1=pur,P2=shuf,P3=float(d_diff-d_same),P4=top,P5=ratio,P6=float(ratio_r-ratio),
                  P7=cs,P8=float(cs-cd),P9=float(fid),P10=float(v05-v60),P11=float(arg),
                  P12=float(via[aware_idx].mean()-via[rand_idx].mean()),P13=float(gate0),
                  P14=float(div[aware_idx].mean()-div[blind_idx].mean()),
                  d_same=float(d_same),d_diff=float(d_diff),n_clusters=int(ncl),
                  aware_via=float(via[aware_idx].mean()),rand_via=float(via[rand_idx].mean()),
                  utils=[float(u) for u in utils])
        for k,v in vals.items(): agg.setdefault(k,[]).append(v)
    out={k:(np.mean(v,axis=0).tolist() if k=="utils" else float(np.mean(v))) for k,v in agg.items()}
    checks=[out["P1"]>=0.85,out["P2"]<=0.35,out["P3"]>=1.0,out["P4"]>=0.10,out["P5"]<=0.20,
            out["P6"]>0.10,out["P7"]>=0.70,out["P8"]>=0.20,out["P9"]>=0.90,out["P10"]>=0.30,
            0.02<out["P11"]<0.60,out["P12"]>=0.15,out["P13"]==0,out["P14"]>=0.05]
    return out,checks
results={}
for name,seeds in [("A",range(2026123010,2026123018)),("B",range(2026223010,2026223018))]:
    out,checks=run_set(list(seeds)); results[name]={"values":out,"checks":checks,"score":int(sum(checks))}
    print(name,sum(checks),"/",len(checks),checks)
    print(json.dumps(out,indent=1))
json.dump(results,open(__file__.replace("audit_patterns.py","results_patterns.json"),"w"),indent=1)
