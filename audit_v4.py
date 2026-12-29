# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
import json,numpy as np
from senses import *
def recurrence(freqs,T=4.0):
    # pattern at t=T vs t=0: harmonic ratios return, inharmonic do not
    return float(np.cos(2*np.pi*freqs*T).mean())
def comfort(env,dt):
    harsh=np.abs(np.diff(env)).max()/dt
    return float(env.mean()/(1+harsh))
def run(seeds):
    harm=recurrence(np.array([0.25,0.375,0.5,0.625,0.75]))
    inharm=recurrence(np.array([0.25,0.3535,0.433,0.559,0.6795]))
    t=np.linspace(0,4,2000);dt=t[1]-t[0]
    warm=0.75+0.25*np.cos(2*np.pi*0.25*t)
    square=np.where(np.sin(2*np.pi*0.25*t)>0,1.0,0.5)
    cw,cs=comfort(warm,dt),comfort(square,dt)
    div=float(np.mean([simulate(sd)["diversity"] for sd in seeds]))
    out=dict(F1=[harm,inharm],F2=[cw,div],F3=[cw,cs])
    checks=[harm>=0.90 and inharm<=0.55,cw>=0.80 and div>=0.70,cw-cs>=0.25]
    return out,[bool(x) for x in checks]
if __name__=="__main__":
    for name,seeds in [("G",range(2026123110,2026123118)),("H",range(2026223110,2026223118))]:
        out,checks=run(list(seeds));print(name,sum(checks),"/",len(checks),checks);print(json.dumps(out,indent=1))
