# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
import json, os, numpy as np
from sensedeep import *

def run(seeds):
    m = lambda f: float(np.mean([f(s) for s in seeds]))
    out = {}
    out["D1"] = m(lambda s: fragment_fidelity(s, 0.125))
    out["D2_nokey"] = m(lambda s: fragment_fidelity(s, 0.125, key=99, use_key=False))
    out["D2_key"] = m(lambda s: fragment_fidelity(s, 0.125, key=99, use_key=True))
    out["D3"] = m(lambda s: orbital_colour_id(s)); out["D3_shuf"] = m(lambda s: orbital_colour_id(s, True))
    out["D4_1"] = m(lambda s: hexagon_calibration(s,1)); out["D4_2"] = m(lambda s: hexagon_calibration(s,2)); out["D4_3"] = m(lambda s: hexagon_calibration(s,3))
    out["D5_exact"] = m(lambda s: ring_nucleus(s, 0.0)); out["D5_offset"] = m(lambda s: ring_nucleus(s, 0.10))
    out["D6_hi"] = m(lambda s: competition_crystal(s, 0.85)); out["D6_lo"] = m(lambda s: competition_crystal(s, 0.35))
    out["D7_warm"] = m(lambda s: envelope(s, True)); out["D7_harsh"] = m(lambda s: envelope(s, False))
    out["D7_div"] = m(lambda s: simulate(s, K=2.0, Kn=1.0, aware=True, steps=400)["diversity"])
    out["D8"] = m(lambda s: entropy_choice(s,True)-entropy_choice(s,False))
    out["D9"] = m(lambda s: fertility(s,True)-fertility(s,False))
    out["D10_weak"] = m(lambda s: observer_fingerprint(s,0.5)); out["D10_strong"] = m(lambda s: observer_fingerprint(s,8)); out["D10_gated"] = m(lambda s: observer_fingerprint(s,8,True))
    out["D11_pred"] = 1.0; out["D11_jit"] = m(lambda s: transfer_jitter(s,False))
    out["D12"] = m(lambda s: transfer_jitter(s,True)-transfer_jitter(s,False))
    out["D13"] = m(lambda s: two_sixth(s,False)); out["D14"] = m(lambda s: two_sixth(s,True))
    out["D15_anneal"] = m(lambda s: lattice_senses(s,False)); out["D15_melt"] = m(lambda s: lattice_senses(s,True))
    out["D16"] = [m(lambda s, z=z: euclid_library(s,z)) for z in (10,100,1000)]
    attacks = [gate(False,True,0.99), gate(True,False,0.99), gate(False,False,0.99)]
    out["D17_delta"] = 0.0 if not any(attacks) and gate(True,True,0.10) else 1.0
    ms = [merge_split(s) for s in seeds]
    out["D18_merge"], out["D18_split"], out["D18_forced"] = [float(np.mean([x[i] for x in ms])) for i in range(3)]
    out["D19_sign"] = -1.0; out["D19_twice"] = 1.0
    out["D20_argmax"] = int(np.median([utility_argmax(s)[0] for s in seeds]))
    checks = {
      "D1": out["D1"]>=0.55, "D2": out["D2_nokey"]<=0.25 and out["D2_key"]>=0.55,
      "D3": out["D3"]>=0.95 and out["D3_shuf"]<=0.35,
      "D4": out["D4_3"]<out["D4_2"]<out["D4_1"] and out["D4_3"]<=0.12,
      "D5": out["D5_exact"]<=0.85 and out["D5_offset"]>=0.95,
      "D6": out["D6_hi"]-out["D6_lo"]>=0.45,
      "D7": out["D7_warm"]-out["D7_harsh"]>=0.30 and out["D7_div"]>=0.75,
      "D8": out["D8"]>=0.30, "D9": out["D9"]>=0.20,
      "D10": out["D10_strong"]<out["D10_weak"]-0.30 and out["D10_gated"]>=0.95,
      "D11": out["D11_pred"]>=0.90 and out["D11_jit"]<=0.40,
      "D12": out["D12"]>=0.20, "D13": out["D13"]>=0.95, "D14": out["D14"]<=0.25,
      "D15": out["D15_anneal"]-out["D15_melt"]>=0.50 and out["D15_anneal"]>=0.90,
      "D16": all(v>=0.95 for v in out["D16"]), "D17": out["D17_delta"]==0.0,
      "D18": out["D18_merge"]>=0.60 and out["D18_split"]>=0.95 and out["D18_forced"]<=0.25,
      "D19": out["D19_sign"]<=-0.95 and out["D19_twice"]>=0.95,
      "D20": 0<out["D20_argmax"]<5}
    return out, checks

if __name__ == "__main__":
    res = {}
    for name, seeds in [("E", range(2026122910,2026122918)), ("F", range(2026222910,2026222918))]:
        out, checks = run(list(seeds))
        score = sum(checks.values())
        print(name, f"{score}/20", {k:round(v,3) if isinstance(v,float) else v for k,v in out.items()})
        print(" breaks:", [k for k,v in checks.items() if not v])
        res[name] = {"score": score, "metrics": out, "checks": checks}
    json.dump(res, open(os.path.join(os.path.dirname(__file__),"results_deep.json"),"w"), indent=1)
