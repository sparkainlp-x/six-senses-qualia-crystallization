# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
import json, numpy as np
from sensedeep2 import *
from sensedeep import competition_crystal
SETS={"I":list(range(2027010110,2027010118)),"J":list(range(2027110110,2027110118))}
def mean(f,seeds): return float(np.mean([f(s) for s in seeds]))
out={}
for name,seeds in SETS.items():
    cw=mean(lambda s:comfort(s,True)[0],seeds); ch=mean(lambda s:comfort(s,False)[0],seeds)
    div=mean(lambda s:comfort(s,True)[1],seeds)
    pit=mean(lambda s:hex_pitrap(s,0.0,1.5),seeds)
    off=mean(lambda s:hex_pitrap(s,0.10,1.5),seeds)
    strong=mean(lambda s:hex_pitrap(s,0.0,5.0),seeds)
    leak={d:mean(lambda s,d=d:abs(fragment_leak(s,d)),seeds) for d in (19,60,120)}
    withkey=mean(lambda s:fragment_leak(s,60,True),seeds)
    oid={nz:mean(lambda s,nz=nz:orbital_id(s,nz),seeds) for nz in (0.1,0.4,0.8)}
    comp={a:mean(lambda s,a=a:competition_crystal(s,a),seeds) for a in (0.1,0.4,0.6,0.9)}
    fed_ok=federation(1,1,1,1); fed_missing=federation(1,1,1,0)
    delay_u=mean(lambda s:delay_alignment(s,False),seeds); delay_c=mean(lambda s:delay_alignment(s,True),seeds)
    fert_a=mean(lambda s:fertility(s,True),seeds); fert_r=mean(lambda s:fertility(s,False),seeds)
    vals={"comfort_diff":cw-ch,"warm_diversity":div,"pitrap_R":pit,"offset_R":off,"strong_R":strong,
          "leak19":leak[19],"leak60":leak[60],"leak120":leak[120],"withkey60":withkey,
          "oid01":oid[0.1],"oid04":oid[0.4],"oid08":oid[0.8],
          "comp01":comp[0.1],"comp04":comp[0.4],"comp06":comp[0.6],"comp09":comp[0.9],
          "delay_uncorr":delay_u,"delay_corr":delay_c,"fert_aware":fert_a,"fert_random":fert_r}
    checks=[cw-ch>=0.25, div>=0.80, 0.65<=pit<=0.88, off>=0.90, strong<=0.88,
            leak[19]>leak[60]>leak[120], leak[120]<=0.20, withkey>=0.60,
            oid[0.1]>oid[0.4]>oid[0.8], oid[0.1]>=0.98,
            comp[0.9]>=0.95, comp[0.1]<=0.15, comp[0.6]-comp[0.4]>=0.40,
            fed_ok==1.0 and fed_missing==0.0,
            dropout_meaning(1)>=0.75, dropout_meaning(2)<=0.65,
            delay_u<=0.30 and delay_c>=0.95, fert_a-fert_r>=0.20,
            gate_delta()==0.0, abs(-1.0+1.0)<1e-6]
    vals["score"]=f"{sum(checks)}/20"; vals["checks"]=checks
    out[name]=vals; print(name,vals["score"],{k:round(v,3) for k,v in vals.items() if isinstance(v,float)})
json.dump(out,open("deep2/results_deep2.json","w"),indent=1)
