# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
from sensedeep import *
from audit_deep_v2 import pi_torque, spectral_comfort
assert fragment_fidelity(1, 0.5) > 0.9
assert hexagon_calibration(1,3) < hexagon_calibration(1,1)
assert competition_crystal(1,0.85) > competition_crystal(1,0.35)
assert euclid_library(1,100) >= 0.95
assert abs(pi_torque(0.0)) < 1e-12 and pi_torque(0.10) > 0.09
assert spectral_comfort(True) > spectral_comfort(False)
print("deep tests 6/6")
