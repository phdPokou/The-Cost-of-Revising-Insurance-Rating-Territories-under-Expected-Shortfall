"""Policy families over the same signal filtration. No foresight in the solver."""

from time import perf_counter
import numpy as np
from .core import stream, score, check


def simple(m, kind):
    choices = []
    for node in range(len(m.raw)):
        prev = choices[(node - 1) // 2] if node else m.init
        if kind == "ADMIN-IND":
            i = m.admin_rule[node]
        elif kind == "ANNUAL":
            i = m.annual_rule[node]
        elif kind == "MYOPIC-NET":
            i = np.argmax(
                m.raw[node, :, 0]
                + m.s.lam * m.raw[node, :, 1]
                - (1 + m.s.lam) * m.cost[prev]
            )
        else:
            raise KeyError(kind)
        choices.append(i)
    return np.array(choices)


def rules(m, beta, kind, forced=None):
    # All coefficients are fixed at deployment. History-specific signals enter through
    # ex ante features. Every price decision in a fixed policy uses the same map.
    plans = np.zeros((len(beta), len(m.phi)), int)
    for node, feat in enumerate(m.phi):
        t = (node + 1).bit_length() - 1
        prev = plans[:, (node - 1) // 2] if node else np.full(len(beta), m.init)
        a = beta[:, :6].copy()
        a[:, 0] += beta[:, 8] * t / m.s.T
        a[:, 1] += beta[:, 9] * t / m.s.T
        quality = a @ feat.T
        quality -= (
            beta[:, 6, None] * (m.costp[prev] + m.penalty[prev]) * 1000 / m.annual
        )
        quality -= beta[:, 7, None] * m.costz[prev] * 1000 / m.annual
        if kind == "FIX-PRICE":
            quality[:, m.map != 0] = -np.inf
        if kind == "DIRECT-F" and node:
            quality[m.map[None, :] != m.map[plans[:, 0], None]] = -np.inf
        plans[:, node] = np.argmax(quality, axis=1)
        if forced is not None and node == 0:
            plans[:, node] = forced
    if kind in ("DIRECT-F", "FIX-PRICE"):
        check(
            np.all(m.map[plans] == m.map[plans[:, 0, None]]),
            "map changed under fixed policy",
        )
    return plans


def unique(a):
    return np.sort(np.unique(a, axis=0, return_index=True)[1])


def direct(run, m, kind, search, selection, forced=None, budget=1):
    t = perf_counter()
    s = m.s
    lam = 0.0 if kind == "DIRECT-MEAN" else s.lam
    cfg = run.cfg
    rng = stream(cfg["seed"], m.root, "search", 901)
    count = cfg["proposals"] * budget
    init = 4 if run.quick else 32
    beta = rng.normal(size=(init, 10))
    beta[:4] = 0
    beta[0, 0] = 1
    beta[1, 1] = 1
    beta[2, :2] = [1, lam]
    beta[3, 6:8] = 1
    beta[:, 6:8] = abs(beta[:, 6:8])
    beta[:, 0:2] = abs(beta[:, 0:2])
    candidates = []
    weights = []
    values = []
    while len(values) < count:
        if kind == "DIRECT-MEAN":
            beta[:, [1, 9]] = 0
        beta = beta / np.maximum(np.linalg.norm(beta, axis=1, keepdims=True), 1e-8)
        a = rules(m, beta, kind, forced)
        v = score(m.cash(a, search), s.alpha, lam)
        candidates.extend(a)
        weights.extend(beta)
        values.extend(v)
        num = min(4 if run.quick else 16, count - len(values))
        if not num:
            break
        top = np.argsort(-np.array(values), kind="stable")[: min(8, len(values))]
        beta = np.array(weights)[rng.choice(top, num)] + rng.normal(0, 0.15, (num, 10))
        beta[:, 6:8] = abs(beta[:, 6:8])
    cand = np.array(candidates)
    idx = unique(cand)
    chosen = idx[np.argsort(-np.array(values)[idx], kind="stable")[: cfg["shortlist"]]]
    shortlist = cand[chosen]
    sv = score(m.cash(shortlist, selection), s.alpha, lam)
    best = chosen[np.argmax(sv)]
    return cand[best], dict(
        method=kind,
        distinct=len(idx),
        evaluated=count,
        selected=len(chosen),
        search_paths=count * search.n,
        selection_paths=len(chosen) * selection.n,
        select_score=float(sv.max()),
        seconds=perf_counter() - t,
        coefficients=np.array(weights)[best].tolist(),
        plan=cand[best].tolist(),
        pool=shortlist.tolist(),
    )


def competitors(run, m, search, selection):
    plans = {name: simple(m, name) for name in ("ADMIN-IND", "ANNUAL", "MYOPIC-NET")}
    trace = []
    for name in ["FIX-PRICE", "DIRECT-F", "DIRECT-D", "DIRECT-MEAN", "COMMON-ROOT"]:
        forced = plans["DIRECT-F"][0] if name == "COMMON-ROOT" else None
        plan, rec = direct(run, m, name, search, selection, forced)
        trace.append(rec)
        plans[name] = plan
    plans["ANNUAL-ROOT"] = plans["ANNUAL"].copy()
    plans["ANNUAL-ROOT"][0] = plans["DIRECT-F"][0]
    pair = np.array([plans["DIRECT-D"], plans["DIRECT-F"]])
    plans["UNION"] = pair[score(m.cash(pair, selection), m.s.alpha, m.s.lam).argmax()]
    return plans, trace
