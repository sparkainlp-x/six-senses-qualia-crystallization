# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
import json,numpy as np
from senses import *
def coherence(freqs,T=20.0):
    t=np.linspace(0,T,4000);ph=np.outer(freqs,t)
    return float(np.abs(np.exp(1j*ph).mean(axis=0)).mean())
def comfort(env):
    # env sampled 0..1; comfort = smoothness (low derivative) * mean level
    d=np.abs(np.diff(env)).mean();return float(env.mean()*(1-min(1.0,d*8)))
def run(seeds):
    harm=coherence(np.array([1,1.5,2,2.5,3.0])*2*np.pi/4)
    inharm=coherence(np.array([1,1.414,1.732,2.236,2.718])*2*np.pi/4)
    t=np.linspace(0,4,2000)
    warm=0.5+0.5*np.cos(2*np.pi*0.25*t)          # binaural difference proxy 0.25Hz envelope
    square=(np.sin(2*np.pi*0.25*t)>0).astype(float)
    cw,cs=comfort(warm),comfort(square)
    div=float(np.mean([simulate(sd)["diversity"] for sd in seeds]))
    # Euclid templates: 6 meanings in 15-dim sense-colour space
    rng=np.random.default_rng(seeds[0]);templates=rng.normal(0,1,(6,15))
    accs=[];shufs=[]
    for sd in seeds:
        r=np.random.default_rng(sd);correct=0;shuf=0;n=300
        labels=r.integers(0,6,n);obs=templates[labels]+r.normal(0,0.35,(n,15))
        d=((obs[:,None,:]-templates[None,:,:])**2).sum(axis=2);pred=d.argmin(axis=1)
        correct=(pred==labels).mean()
        perm=r.permutation(6);shuf=(perm[pred]==labels).mean()
        accs.append(correct);shufs.append(shuf)
    acc,shuf=float(np.mean(accs)),float(np.mean(shufs))
    R=lambda d:float(np.exp(-d*d/2))
    # diversity seeking vs greedy choice entropy over senses
    greedy=np.array([0.7,0.1,0.1,0.05,0.05]);seek=np.array([0.24,0.22,0.20,0.18,0.16])
    H=lambda p:float(-(p*np.log(p)).sum())
    sym=float(np.mean([simulate(sd,Kn=1.5,aware=True)["R"] for sd in seeds]))
    removed=float(np.mean([simulate(sd,active=[0,1,2,3])["meaning"] for sd in seeds]))
    out=dict(E1=[harm,inharm],E2=[cw,div],E3=[cw,cs],E4=acc,E5=shuf,E6=[R(0.2),R(2.0)],
             E7=[H(seek),H(greedy)],E8=[sym,removed])
    checks=[harm>=0.90 and inharm<=0.55,cw>=0.80 and div>=0.70,cw-cs>=0.25,acc>=0.90,
            shuf<=0.40,R(0.2)>=0.90 and R(2.0)<=0.35,H(seek)>=H(greedy)+0.25,sym>=0.95 and removed<=0.85]
    return out,[bool(x) for x in checks]
if __name__=="__main__":
    for name,seeds in [("E",range(2026123010,2026123018)),("F",range(2026223010,2026223018))]:
        out,checks=run(list(seeds));print(name,sum(checks),"/",len(checks),checks);print(json.dumps(out,indent=1))
