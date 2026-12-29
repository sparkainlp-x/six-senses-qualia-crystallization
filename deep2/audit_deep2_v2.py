# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
import json, numpy as np
from sensedeep2 import hex_pitrap_ref, comfort_parts
SETS={"K":list(range(2027010210,2027010218)),"L":list(range(2027110210,2027110218))}
def mean(f,seeds): return float(np.mean([f(s) for s in seeds]))
out={}
for name,seeds in SETS.items():
    r0=mean(lambda s:hex_pitrap_ref(s,0.0),seeds); r1=mean(lambda s:hex_pitrap_ref(s,0.10),seeds)
    pw=[comfort_parts(s,True) for s in seeds]; ph=[comfort_parts(s,False) for s in seeds]
    mult_w=float(np.mean([np.prod(p) for p in pw])); mult_h=float(np.mean([np.prod(p) for p in ph]))
    smooth_diff=float(np.mean([p[0] for p in pw])-np.mean([p[0] for p in ph]))
    checks=[r0<=0.88, r1>=0.90, mult_w-mult_h>=0.25, smooth_diff>=0.10]
    vals={"R_ref0":r0,"R_ref01":r1,"comfort_mult_diff":mult_w-mult_h,"smooth_diff":smooth_diff,
          "score":f"{sum(checks)}/4","checks":checks}
    out[name]=vals; print(name,vals["score"],{k:round(v,3) for k,v in vals.items() if isinstance(v,float)})
json.dump(out,open("deep2/results_deep2_v2.json","w"),indent=1)
