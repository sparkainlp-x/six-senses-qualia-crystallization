# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
import json,numpy as np
from senses import *
def run(seeds):
    agg=lambda fn:float(np.mean([fn(sd) for sd in seeds]))
    lo=agg(lambda sd:simulate(sd,K=0.6,agree=0.35,steps=60)["R"])
    hi=agg(lambda sd:simulate(sd,K=0.6,agree=0.85,steps=60)["R"])
    others=[];defect=[]
    for sd in seeds:
        x=simulate(sd,defect=4);theta,s,c=x["theta"],x["s"],x["c"]
        orig=MEANING[s]+COLOURS[c];phi=theta-orig;_,psi=R_of(phi[s!=4])
        others.append(np.cos(phi[s!=4]-psi).mean());defect.append(np.cos(phi[s==4]-psi).mean())
    weak=agg(lambda sd:simulate(sd,K=0.0,Kn=0.15,twist=True,steps=100)["R"])
    strong=agg(lambda sd:simulate(sd,K=0.0,Kn=2.0,twist=True,steps=100)["R"])
    out=dict(D5=[lo,hi],D6=[float(np.mean(others)),float(np.mean(defect))],D16=[weak,strong])
    checks=[hi-lo>=0.45,out["D6"][0]>=0.90 and out["D6"][1]<=-0.70,weak<=0.65 and strong>=0.95]
    return out,[bool(x) for x in checks]
if __name__=="__main__":
    for name,seeds in [("C",range(2026122910,2026122918)),("D",range(2026222910,2026222918))]:
        out,checks=run(list(seeds));print(name,sum(checks),"/",len(checks),checks);print(json.dumps(out,indent=1))
