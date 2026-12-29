# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)

"""Six senses qualia crystallization: classical toy.
5 sense populations, colour = phase sub-bands, 6th = nucleus calibrator
proposing agreement. Metaphor labels only; no consciousness claim."""
import numpy as np
SENSES=["sight","hearing","touch","taste","smell"]
MEANING=np.array([0.0,1.1,2.2,3.3,4.4])      # sense identity offsets
COLOURS=np.array([-0.6,0.0,0.6])               # colour bands inside a sense
def agents():
    s,c=np.meshgrid(np.arange(5),np.arange(3),indexing="ij")
    s=s.ravel();c=c.ravel();s=np.repeat(s,4);c=np.repeat(c,4)
    return s,c,MEANING[s]+COLOURS[c]
def R_of(phi):
    z=np.exp(1j*phi).mean();return abs(z),np.angle(z)
def simulate(seed,K=2.0,Kn=0.0,aware=True,forced=False,noise=0.0,anneal=False,
             defect=None,detune=None,agree=1.0,twist=False,steps=600,dt=0.05,active=None):
    rng=np.random.default_rng(seed);s,c,off=agents()
    if active is not None:
        m=np.isin(s,active);s,c,off=s[m],c[m],off[m]
    off=off.copy()
    if defect is not None: off=np.where(s==defect,off+np.pi,off)
    spread=(1-agree)*2.2
    phi=rng.normal(0,0.25+spread,len(off))
    if twist: phi=np.linspace(0,2*np.pi,len(off),endpoint=False)+rng.normal(0,0.02,len(off))
    theta=phi+off
    omega=rng.normal(0,0.03,len(off))
    if detune is not None: omega=np.where(s==detune,2.5,omega)
    align_hist=[]
    for t in range(steps):
        sig=noise*(1-t/steps) if anneal else noise
        phi=theta-off
        _,psi=R_of(phi);_,psi_t=R_of(theta)
        if forced:
            d=omega+K*np.sin(psi_t-theta)
        elif aware:
            d=omega+K*np.sin(psi-phi)+Kn*np.sin(0.0-phi)
        else: # blind sixth pulls raw theta to one phase: erases identity
            d=omega+0.3*K*np.sin(psi-phi)+Kn*np.sin(0.0-theta)
        theta=theta+dt*d+rng.normal(0,sig*np.sqrt(dt),len(off)) if sig else theta+dt*d
        if t>=steps-100:
            phi=theta-off;_,psi=R_of(phi)
            align_hist.append([np.cos(theta[s==k]-off[s==k]-psi).mean() if np.any(s==k) else 0.0 for k in range(5)])
    phi=theta-off;R,psi=R_of(phi)
    identity=float(np.cos(phi-psi).mean())
    sense_means=np.array([np.angle(np.exp(1j*theta[s==k]).mean()) if np.any(s==k) else 0 for k in range(5)])
    diversity=float(1-abs(np.exp(1j*sense_means).mean()))
    meaning=float(np.mean([np.cos(theta[s==k]-off[s==k]-psi).mean() if np.any(s==k) else 0.0 for k in range(5)]))
    align=np.mean(align_hist,axis=0)
    return dict(R=float(R),identity=identity,diversity=diversity,meaning=meaning,
                align=[float(x) for x in align],theta=theta,off=off,s=s,c=c)
def transfer(delay=0.0,jitter=0.0,seed=0,n=4000):
    rng=np.random.default_rng(seed);T=1.0
    ph=2*np.pi*(delay+rng.normal(0,jitter*0.08,n))/T
    return float(np.cos(ph).mean())
def gate(identity_ok,consent,score):
    return bool(identity_ok and consent)  # metric never gates
def pattern_match(pat,target):
    return float(np.cos(np.array(pat)-np.array(target)).mean())
