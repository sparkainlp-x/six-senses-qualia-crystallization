# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
"""Pattern mining: abstract sense-colour codes, clustering, recombination,
inheritance. Fertility/DNA are metaphor labels only. Classical toy."""
import numpy as np, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from senses import MEANING, COLOURS, gate
OFF = np.array([MEANING[s] for s in range(5) for c in range(3)])
def prototype(f):
    return np.array([f*1.05 + MEANING[s] + COLOURS[c] + 0.35*np.sin(f*(c+1)+s)
                     for s in range(5) for c in range(3)])
def generate(seed, per=40):
    rng = np.random.default_rng(seed); X=[]; y=[]
    for f in range(6):
        X.append(prototype(f) + rng.normal(0,0.15,(per,15))); y += [f]*per
    return np.vstack(X), np.array(y)
def coherence(p): return float(abs(np.exp(1j*(p-OFF)).mean()))
def diversity(p):
    means=[np.angle(np.exp(1j*p[s*3:(s+1)*3]).mean()) for s in range(5)]
    return float(1-abs(np.exp(1j*np.array(means)).mean()))
def viable(p, identity_ok=True, consent=True):
    return bool(coherence(p)>=0.85 and diversity(p)>=0.25 and gate(identity_ok,consent,coherence(p)))
def greedy_clusters(X, radius=0.9):
    centers=[]; assign=np.full(len(X),-1)
    for i,x in enumerate(X):
        placed=False
        for j,c in enumerate(centers):
            if np.linalg.norm(x-c)<=radius: assign[i]=j; placed=True; break
        if not placed: centers.append(x.copy()); assign[i]=len(centers)-1
    return assign, len(centers)
def purity(assign,y):
    tot=0
    for j in np.unique(assign):
        m=assign==j; tot+=np.bincount(y[m],minlength=6).max()
    return tot/len(y)
def motif(p):
    return tuple(int(np.sign(np.cos(p[s*3:(s+1)*3]-OFF[s*3:(s+1)*3]).mean())) for s in range(5))
def crossover(a,b,rng):
    mask=rng.random(15)<0.5; return np.where(mask,a,b)
def mutate(p,rate,rng):
    m=rng.random(15)<rate
    return p + m*rng.normal(0,1.2,15)
def fidelity(a,b): return float(np.cos(a-b).mean())
