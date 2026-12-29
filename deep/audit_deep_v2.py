# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
import json, os, numpy as np
from sensedeep import fragment_fidelity

def pi_torque(offset):
    phi = np.array([np.pi, np.pi, np.pi, 0.0, 1.1, 2.2])  # opposed subset + others
    ref = 0.0 + offset
    torque = np.sin(ref - phi[:3])
    return float(np.abs(torque).mean())

def spectral_comfort(warm):
    t = np.linspace(0, 4, 8000)
    sig = np.sin(2*np.pi*3*t)*(0.6+0.4*np.sin(2*np.pi*0.5*t)) if warm else np.sign(np.sin(2*np.pi*3*t))
    spec = np.abs(np.fft.rfft(sig))**2
    freqs = np.fft.rfftfreq(len(t), t[1]-t[0])
    harm = spec[freqs > 6].sum() / spec.sum()
    return float(1 - harm)

def gated60(seed, use_key):
    rng = np.random.default_rng(seed); x = rng.normal(0,1,60)
    A = rng.normal(0,1,(32,60))/np.sqrt(60)
    signs = np.random.default_rng(99).choice([-1.,1.],32)
    y = signs*(A@x)
    Au = signs[:,None]*A if use_key else A
    xh,*_ = np.linalg.lstsq(Au,y,rcond=None)
    return float(np.corrcoef(x,xh)[0,1])

def orbital_id(seed, noise=0.25):
    rng=np.random.default_rng(seed)
    base=np.array([[2,0,0,0],[2,6,0,0],[2,6,10,0],[2,6,10,14],[2,6,10,14]],float)
    base[:,0]+=np.array([0,1,2,3,4.])
    c=0
    for _ in range(200):
        k=rng.integers(5); obs=base[k]+rng.normal(0,noise,4)
        c+=int(int(np.argmin(((base-obs)**2).sum(1)))==k)
    return c/200

if __name__=="__main__":
    res={}
    for name,seeds in [("G",range(2026123010,2026123018)),("H",range(2026223010,2026223018))]:
        seeds=list(seeds); m=lambda f: float(np.mean([f(s) for s in seeds]))
        out={"R1_exact":pi_torque(0.0),"R1_offset":pi_torque(0.10),
             "R2_warm":spectral_comfort(True),"R2_harsh":spectral_comfort(False),
             "R3_nokey":m(lambda s:gated60(s,False)),"R3_key":m(lambda s:gated60(s,True)),
             "R4":m(orbital_id)}
        checks={"R1":out["R1_exact"]==0.0 and out["R1_offset"]>=0.09,
                "R2":out["R2_warm"]-out["R2_harsh"]>=0.30,
                "R3":out["R3_nokey"]<=0.25 and out["R3_key"]>=0.55,
                "R4":out["R4"]>=0.97}
        print(name,f"{sum(checks.values())}/4",{k:round(v,3) for k,v in out.items()},"breaks",[k for k,v in checks.items() if not v])
        res[name]={"score":sum(checks.values()),"metrics":out,"checks":checks}
    json.dump(res,open(os.path.join(os.path.dirname(__file__),"results_deep_v2.json"),"w"),indent=1)
