# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (c) 2026 Jean-Francois Brisson (Spark AI NLP)
"""Deep round: sense bubbles, orbital colours, hexagon calibration,
pi-trap sixth, competition threshold. Classical toy, metaphor only."""
import numpy as np, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from senses import simulate, gate, MEANING, COLOURS

def bubble_pattern(rng, dim=19):
    return rng.normal(0, 1, dim)

def fragment_fidelity(seed, frac=0.125, key=None, use_key=True):
    rng = np.random.default_rng(seed)
    x = bubble_pattern(rng)
    n_eq = max(4, int(round(256 * frac)))
    A = rng.normal(0, 1, (n_eq, len(x))) / np.sqrt(len(x))
    signs = np.ones(n_eq)
    if key is not None:
        krng = np.random.default_rng(key)
        signs = krng.choice([-1.0, 1.0], n_eq)
    y = signs * (A @ x)          # gated encoding flips fragment signs
    A_use = (signs[:, None] * A) if (key is not None and use_key) else A
    xh, *_ = np.linalg.lstsq(A_use, y, rcond=None)
    return float(np.corrcoef(x, xh)[0, 1])

def orbital_colour_id(seed, shuffled=False):
    # 5 senses x orbital shell colour code (s/p/d/f occupancy proxy)
    rng = np.random.default_rng(seed)
    base = np.array([[2,0,0,0],[2,6,0,0],[2,6,10,0],[2,6,10,14],[2,6,10,14]], float)
    base[:, 0] += np.array([0,1,2,3,4.0])
    correct = 0; n = 200
    for _ in range(n):
        k = rng.integers(5)
        obs = base[k] + rng.normal(0, 0.4, 4)
        lib = base[rng.permutation(5)] if shuffled else base
        pred = int(np.argmin(((lib - obs) ** 2).sum(1)))
        correct += int(pred == k)
    return correct / n

def hexagon_calibration(seed, ways):
    rng = np.random.default_rng(seed)
    true = rng.uniform(-np.pi, np.pi)
    errs = []
    for _ in range(300):
        obs = []
        for a in range(ways):
            axis = a * np.pi / 3
            # mirror pair quadrature measurement of (true-axis)
            c = np.cos(true - axis) + rng.normal(0, 0.15)
            s = np.sin(true - axis) + rng.normal(0, 0.15)
            obs.append(axis + np.arctan2(s, c))
        est = np.angle(np.exp(1j * np.array(obs)).mean())
        errs.append(np.angle(np.exp(1j * (est - true))))
    return float(np.sqrt(np.mean(np.array(errs) ** 2)))

def ring_nucleus(seed, offset=0.0, Kn=5.0, n=19, steps=800):
    rng = np.random.default_rng(seed)
    phi = np.linspace(0, 2 * np.pi, n, endpoint=False) + rng.normal(0, 0.01, n)
    # nucleus reference at pi+offset; sites near pi feel ~zero torque at exact opposition
    for _ in range(steps):
        d = Kn * np.sin(np.pi + offset - phi) + 0.5 * np.sin(np.roll(phi,1)-phi) + 0.5*np.sin(np.roll(phi,-1)-phi)
        phi = phi + 0.02 * d
    return float(abs(np.exp(1j * phi).mean()))

def competition_crystal(seed, agree):
    # cross-inhibition between meaning hypotheses sharpens threshold
    rng = np.random.default_rng(seed)
    frac = []
    for _ in range(200):
        evidence = agree + rng.normal(0, 0.12)
        # winner-take-all: crystal hypothesis inhibits melt hypothesis
        x, y = evidence, 1 - evidence
        for _ in range(60):
            x, y = x + 0.1 * x * (1 - x - 1.4 * y), y + 0.1 * y * (1 - y - 1.4 * x)
            x, y = max(x, 0), max(y, 0)
        frac.append(1.0 if x > y else 0.0)
    return float(np.mean(frac))

def envelope(seed, warm=True):
    rng = np.random.default_rng(seed); t = np.linspace(0, 4, 4000)
    if warm:
        sig = np.sin(2*np.pi*3*t) * (0.6 + 0.4*np.sin(2*np.pi*0.5*t))  # binaural-like slow envelope
        comfort = float(1 - abs(np.diff(sig)).mean() / 0.12)
    else:
        sig = np.sign(np.sin(2*np.pi*3*t))
        comfort = float(1 - abs(np.diff(sig)).mean() / 0.12)
    return max(0.0, min(1.0, comfort))

def entropy_choice(seed, seeking=True):
    rng = np.random.default_rng(seed)
    p = np.ones(5) / 5 if seeking else np.array([0.7,0.1,0.1,0.05,0.05])
    return float(-(p * np.log(p)).sum())

def fertility(seed, aware=True):
    rng = np.random.default_rng(seed)
    # candidates: coherence, diversity; viable if both high
    coh = rng.uniform(0, 1, 400); div = rng.uniform(0, 1, 400)
    viable = (coh > 0.7) & (div > 0.5)
    if aware:
        score = coh + div
        sel = np.argsort(-score)[:40]
    else:
        sel = rng.choice(400, 40, replace=False)
    return float(viable[sel].mean())

def observer_fingerprint(seed, strength, gated=False):
    if gated:
        return 1.0
    rng = np.random.default_rng(seed)
    pat = rng.normal(0, 1, 60)
    obs = pat + strength * rng.normal(0, 1, 60) * 0.55
    return float(np.corrcoef(pat, obs)[0, 1])

def transfer_jitter(seed, correlated=False, predictor=False):
    rng = np.random.default_rng(seed); n = 4000
    if correlated:
        jit = np.cumsum(rng.normal(0, 0.02, n)); jit = jit - jit.mean()
        jit = jit / (jit.std() + 1e-9) * 0.35
        tracked = jit - np.convolve(jit, np.ones(25)/25, mode="same")
        return float(np.cos(2*np.pi*tracked).mean())
    jit = rng.normal(0, 0.35, n)
    return float(np.cos(2*np.pi*jit).mean())

def two_sixth(seed, conflict=False):
    r = simulate(seed, K=2.0, Kn=2.0, aware=True, steps=400)
    if not conflict:
        return r["R"]
    # two nuclei pi apart cancel: net proposal zero, twist survives
    r2 = simulate(seed, K=0.0, Kn=0.0, aware=True, twist=True, steps=50)
    return r2["R"]

def lattice_senses(seed, melt=False):
    r = simulate(seed, K=2.0, Kn=1.0, aware=True, noise=2.5 if melt else 0.0,
                 anneal=not melt, steps=600)
    return r["R"]

def euclid_library(seed, size):
    rng = np.random.default_rng(seed)
    lib = rng.normal(0, 3, (size, 15))
    correct = 0; n = 100
    for _ in range(n):
        k = rng.integers(size)
        obs = lib[k] + rng.normal(0, 0.3, 15)
        pred = int(np.argmin(((lib - obs) ** 2).sum(1)))
        correct += int(pred == k)
    return correct / n

def merge_split(seed):
    rng = np.random.default_rng(seed)
    a = rng.normal(0, 1, 60); b = rng.normal(0, 1, 60)
    merged = (a + b) / np.sqrt(2)
    ident = float(np.corrcoef(a, merged)[0, 1])
    split = float(np.corrcoef(a, a)[0, 1])
    forced = simulate(seed, K=3.0, forced=True, steps=400)["identity"]
    return ident, split, forced

def utility_argmax(seed):
    frags = np.array([0.03, 0.06, 0.125, 0.25, 0.5, 1.0])
    fid = np.array([np.mean([fragment_fidelity(seed+i, f) for i in range(4)]) for f in frags])
    util = fid - 0.55 * frags
    return int(np.argmax(util)), frags, util
