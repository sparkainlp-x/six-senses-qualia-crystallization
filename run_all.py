# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)

import subprocess,sys
for cmd in [[sys.executable,"audit.py"],[sys.executable,"audit_v2.py"],[sys.executable,"audit_v3.py"],[sys.executable,"audit_v4.py"],[sys.executable,"audit_v5.py"],[sys.executable,"test_senses.py"],[sys.executable,"patterns/audit_patterns.py"],[sys.executable,"patterns/audit_patterns_v2.py"],[sys.executable,"patterns/test_patterns.py"],[sys.executable,"deep/audit_deep.py"],[sys.executable,"deep/audit_deep_v2.py"],[sys.executable,"deep/test_deep.py"],[sys.executable,"deep2/audit_deep2.py"],[sys.executable,"deep2/audit_deep2_v2.py"],[sys.executable,"deep2/test_deep2.py"]]:
    print("+"," ".join(cmd));subprocess.run(cmd,check=True)
print("ALL DONE")
