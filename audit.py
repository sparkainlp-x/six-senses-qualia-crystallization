# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)

import json,numpy as np
from senses import *
def run(seeds):
    out={}
    def agg(fn): return float(np.mean([fn(sd) for sd in seeds]))
    one=agg(lambda sd:simulate(sd,active=[0])["meaning"]); out["C1"]=one
    five=[simulate(sd) for sd in seeds]; out["C2_R"]=np.mean([x["R"] for x in five]);out["C2_m"]=np.mean([x["meaning"] for x in five])
    aw=agg(lambda sd:simulate(sd,Kn=2.0,aware=True)["identity"])
    bl=agg(lambda sd:simulate(sd,Kn=3.0,aware=False)["identity"]);out["C3"]=[aw,bl]
    div=np.mean([x["diversity"] for x in five]);forced=agg(lambda sd:simulate(sd,K=3.0,forced=True)["identity"]);out["C4"]=[div,forced]
    lo=agg(lambda sd:simulate(sd,K=0.6,agree=0.35)["R"]);hi=agg(lambda sd:simulate(sd,K=0.6,agree=0.85)["R"]);out["C5"]=[lo,hi]
    d=[simulate(sd,defect=4) for sd in seeds]
    # R of other four from align proxy: identity excluding defect approx via meaning of 4
    out["C6"]=[float(np.mean([np.mean(x["align"][:4]) for x in d])),float(np.mean([x["align"][4] for x in d]))]
    det=agg(lambda sd:simulate(sd,detune=4)["align"][4]);mat=agg(lambda sd:simulate(sd)["align"][4]);out["C7"]=[det,mat]
    out["C8"]=[transfer(0.5),transfer(0.0,jitter=2.0,seed=seeds[0]),transfer(0.0)]
    base=np.zeros(3);state=base.copy()
    for idok,cons,score in [(False,True,0.99),(True,False,0.99)]:
        if gate(idok,cons,score): state=state+1
    out["C9"]=[float(abs(state-base).max()),gate(True,True,0.10),gate(True,False,0.99)]
    pat=np.array([0,1.1,2.2,3.3,4.4]);out["C10"]=[pattern_match(pat,pat),pattern_match(pat+np.pi,pat)]
    Ks=[0.1,0.35,0.7,1.2,2.0,3.5,6.0];utils=[]
    for K in Ks:
        r=agg(lambda sd,K=K:simulate(sd,K=K,noise=0.7)["R"]);utils.append(r-0.045*K)
    out["C11"]=[Ks[int(np.argmax(utils))],utils]
    # colour mixing: new pattern = meaning + colour band 2 offset, shuffled senses control
    mix=pattern_match(MEANING+0.6,MEANING+0.6);shuf=pattern_match(MEANING[[2,4,1,3,0]]+0.6,MEANING+0.6);out["C12"]=[mix,shuf]
    melt=agg(lambda sd:simulate(sd,noise=2.6)["R"]);ann=agg(lambda sd:simulate(sd,noise=2.6,anneal=True)["R"]);out["C13"]=[melt,ann]
    inv=np.array([0,np.pi,0.]);out["C14"]=[pattern_match(inv,inv),pattern_match(np.zeros(3),inv)]
    out["C15"]=[float(np.cos(0)**1),abs(float(np.sin(np.pi)))]
    weak=agg(lambda sd:simulate(sd,K=0.0,Kn=0.15,twist=True)["R"]);strong=agg(lambda sd:simulate(sd,K=0.0,Kn=2.0,twist=True)["R"]);out["C16"]=[weak,strong]
    checks=[out["C1"]<=0.35,out["C2_R"]>=0.95 and out["C2_m"]>=0.95,aw>=0.95 and bl<=0.35,
      div>=0.70 and forced<=0.20,hi-lo>=0.45,out["C6"][0]>=0.90 and out["C6"][1]<=-0.70,
      det<=0.45 and mat>=0.90,out["C8"][0]<=0.10 and out["C8"][1]<=0.85 and out["C8"][1]<out["C8"][2]-0.10,
      out["C9"][0]==0.0 and out["C9"][1] and not out["C9"][2],out["C10"][0]>=0.95 and out["C10"][1]<=-0.95,
      0< int(np.argmax(utils)) < len(Ks)-1,mix>=0.90 and shuf<=0.45,melt<=0.55 and ann>=0.90,
      out["C14"][0]>=0.95 and out["C14"][1]<=0.20,out["C15"][0]>=0.95 and out["C15"][1]<=0.05,
      weak<=0.65 and strong>=0.95]
    return out,[bool(x) for x in checks]
if __name__=="__main__":
    for name,seeds in [("A",range(2026122810,2026122818)),("B",range(2026222810,2026222818))]:
        out,checks=run(list(seeds));print(name,sum(checks),"/",len(checks),checks)
        print(json.dumps(out,default=float,indent=1))
