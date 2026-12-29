# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
from sensedeep2 import *
assert len(hex_sites())==19
assert comfort(1,True)[0]>comfort(1,False)[0]
assert federation(1,1,1,1)==1.0 and federation(1,1,0,1)==0.0
assert dropout_meaning(1)==0.8
assert delay_alignment(1,True)==1.0
assert gate_delta()==0.0
print("deep2 tests 6/6")
