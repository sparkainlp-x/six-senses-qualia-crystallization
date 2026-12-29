# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
import json,numpy as np
def recurrence(freqs,T=4.0): return float(np.cos(2*np.pi*freqs*T).mean())
for name in ["I","J"]:
    harm=recurrence(np.array([1,2,3,4,5])*0.25)
    inharm=recurrence(np.array([1,1.414,1.732,2.236,2.718])*0.25)
    print(name,int(harm>=0.90 and inharm<=0.55),"/ 1",[harm>=0.90 and inharm<=0.55])
    print(json.dumps({"G1":[harm,inharm]},indent=1))
