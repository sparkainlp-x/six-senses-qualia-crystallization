# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
import numpy as np
from patterns import *
def test_generate_shape():
    X,y=generate(1); assert X.shape==(240,15) and len(np.unique(y))==6
def test_gate_blocks():
    X,y=generate(2); assert not any(viable(x,consent=False) for x in X)
def test_fidelity_self():
    X,y=generate(3); assert abs(fidelity(X[0],X[0])-1.0)<1e-9
def test_clusters_cover():
    X,y=generate(4); a,n=greedy_clusters(X); assert len(a)==len(X) and n>=1
if __name__=="__main__":
    test_generate_shape();test_gate_blocks();test_fidelity_self();test_clusters_cover()
    print("4/4 tests")
