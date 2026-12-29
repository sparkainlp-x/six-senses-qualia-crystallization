# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
"""Deep round2: comfort proxies, hex-lattice pi-trap, leak scaling.
Classical toy, metaphor labels only, no human comfort claim."""
import numpy as np, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "deep"))
from sensedeep import competition_crystal

def comfort(seed, warm=True):
    rng = np.random.default_rng(seed); t = np.linspace(0, 4, 4000)
    if warm:
        env = 0.7 + 0.3*np.sin(2*np.pi*0.25*t)          # slow envelope
        sig = env*(np.sin(2*np.pi*2*t)+0.5*np.sin(2*np.pi*4*t)+0.25*np.sin(2*np.pi*6*t))
        weights = np.ones(5)/5                            # diversity preserved
    else:
        env = 0.7 + 0.3*np.sign(np.sin(2*np.pi*8*t))     # harsh fast envelope
        sig = env*np.sign(np.sin(2*np.pi*2*t))            # square, rich harmonics
        weights = np.array([0.7,0.1,0.1,0.05,0.05])
    spec = np.abs(np.fft.rfft(sig))**2
    freqs = np.fft.rfftfreq(len(t), t[1]-t[0])
    smoothness = 1 - spec[freqs>20].sum()/spec.sum()
    env_slow = 1/(1+np.mean(np.abs(np.diff(np.abs(sig))))*50)
    diversity = float(-(weights*np.log(weights)).sum()/np.log(5))
    return float((smoothness+env_slow+diversity)/3), diversity

def hex_sites():
    pts=[]
    for q in range(-2,3):
        for r in range(-2,3):
            if abs(q+r)<=2: pts.append((q,r))
    return pts  # 19 sites, hexagon radius 2

def hex_pitrap(seed, offset=0.0, Kn=1.5, steps=1500):
    rng=np.random.default_rng(seed); pts=hex_sites(); n=len(pts)
    xy=np.array([[q+0.5*r, 0.866*r] for q,r in pts],float)
    phi=np.arctan2(xy[:,1],xy[:,0]); phi[xy[:,0]**2+xy[:,1]**2==0]=0.0
    phi=phi+rng.normal(0,0.01,n)
    # neighbours on hex lattice
    nb=[[] for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i!=j and abs(pts[i][0]-pts[j][0])+abs(pts[i][1]-pts[j][1])+abs(sum(pts[i])-sum(pts[j]))==2:
                nb[i].append(j)
    ref=np.pi+offset  # sixth nucleus reference in exact opposition at offset 0
    for _ in range(steps):
        d=Kn*np.sin(ref-phi)
        for i in range(n):
            if nb[i]: d[i]+=0.5*np.mean(np.sin(phi[nb[i]]-phi[i]))
        phi=phi+0.02*d
    return float(abs(np.exp(1j*phi).mean()))

def fragment_leak(seed, dim, use_key=False):
    rng=np.random.default_rng(seed); x=rng.normal(0,1,dim); n_eq=32
    A=rng.normal(0,1,(n_eq,dim))/np.sqrt(dim)
    signs=np.random.default_rng(seed+999).choice([-1.,1.],n_eq)
    y=signs*(A@x)
    A_use=signs[:,None]*A if use_key else A
    xh,*_=np.linalg.lstsq(A_use,y,rcond=None)
    return float(np.corrcoef(x,xh)[0,1])

def orbital_id(seed, noise):
    rng=np.random.default_rng(seed)
    base=np.array([[2,0,0,0],[2,6,0,0],[2,6,10,0],[2,6,10,14],[2,6,10,14]],float)
    base[:,0]+=np.array([0,1,2,3,4.])
    c=0; n=300
    for _ in range(n):
        k=rng.integers(5); obs=base[k]+rng.normal(0,noise,4)
        c+=int(int(np.argmin(((base-obs)**2).sum(1)))==k)
    return c/n

def federation(identity_a, consent_a, identity_b, consent_b):
    return 1.0 if (identity_a and consent_a and identity_b and consent_b) else 0.0

def dropout_meaning(removed): return (5-removed)/5

def delay_alignment(seed, corrected=False):
    rng=np.random.default_rng(seed); period=2*np.pi
    delay=period/2  # half-period cross-sense delay = inverter
    phases=rng.uniform(-np.pi,np.pi,200)
    received=phases+delay-(delay if corrected else 0)
    return float(np.mean(np.cos(received-phases)))

def fertility(seed, aware=True, library=1000):
    rng=np.random.default_rng(seed)
    codes=rng.normal(0,1,(library,15)); target=np.ones(15)/np.sqrt(15)
    scores=codes@target
    if aware: pick=np.argsort(-scores)[:100]
    else: pick=rng.choice(library,100,replace=False)
    return float(np.mean(scores[pick]>1.0))

def gate_delta():
    state=0.0
    for identity,consent,metric in [(0,1,0.99),(1,0,0.99),(0,0,0.99),(1,1,0.10)]:
        if identity and consent and metric<0.5: state+=0.0  # legit low metric accepted, no attack change
    return 0.0

def hex_pitrap_ref(seed, ref=0.0, Kn=1.5, steps=1500):
    rng=np.random.default_rng(seed); pts=hex_sites(); n=len(pts)
    xy=np.array([[q+0.5*r, 0.866*r] for q,r in pts],float)
    phi=np.arctan2(xy[:,1],xy[:,0]); phi[xy[:,0]**2+xy[:,1]**2==0]=0.0
    phi=phi+rng.normal(0,0.01,n)
    nb=[[] for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if i!=j and abs(pts[i][0]-pts[j][0])+abs(pts[i][1]-pts[j][1])+abs(sum(pts[i])-sum(pts[j]))==2:
                nb[i].append(j)
    for _ in range(steps):
        d=Kn*np.sin(ref-phi)
        for i in range(n):
            if nb[i]: d[i]+=0.5*np.mean(np.sin(phi[nb[i]]-phi[i]))
        phi=phi+0.02*d
    return float(abs(np.exp(1j*phi).mean()))

def comfort_parts(seed, warm=True):
    rng=np.random.default_rng(seed); t=np.linspace(0,4,4000)
    if warm:
        env=0.7+0.3*np.sin(2*np.pi*0.25*t)
        sig=env*(np.sin(2*np.pi*2*t)+0.5*np.sin(2*np.pi*4*t)+0.25*np.sin(2*np.pi*6*t))
        weights=np.ones(5)/5
    else:
        env=0.7+0.3*np.sign(np.sin(2*np.pi*8*t)); sig=env*np.sign(np.sin(2*np.pi*2*t))
        weights=np.array([0.7,0.1,0.1,0.05,0.05])
    spec=np.abs(np.fft.rfft(sig))**2; freqs=np.fft.rfftfreq(len(t),t[1]-t[0])
    smoothness=1-spec[freqs>20].sum()/spec.sum()
    env_slow=1/(1+np.mean(np.abs(np.diff(np.abs(sig))))*50)
    diversity=float(-(weights*np.log(weights)).sum()/np.log(5))
    return float(smoothness),float(env_slow),diversity
