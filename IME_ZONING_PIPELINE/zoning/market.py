"""Ex ante connected map and tariff menus, paired shocks and matched underwriting."""

from dataclasses import dataclass, asdict
from types import SimpleNamespace
import numpy as np
import networkx as nx
import torch
from .core import check, stream, es


@dataclass(frozen=True)
class Spec:
    eps: float = 0.30
    fee: float = 1.0
    independent: bool = False
    kp: float = 1.0
    theta: float = 0.5
    floor: float = 0.98
    highfloor: float = 0.95
    charge: float = 0.0
    band: float = 0.2
    loading: float = 0.08
    delta: float = 0.97
    alpha: float = 0.95
    lam: float = 0.75
    T: int = 3
    signal: float = 0.75
    freq: float = 1.0
    severity: float = 1.0
    concentrate: float = 0.0
    normalized: bool = False
    spread: float = 0.38
    legacy: str = "none"
    factor: float = 1.0
    hetero: bool = False


def canonical(z):
    # Unique labels in first-cell order, regardless of original labels.
    lut = {}
    return tuple(lut.setdefault(int(v), len(lut)) for v in z)


def valid(graph, z, w, kmax, minimum):
    if len(z) != len(w) or len(set(z)) > kmax:
        return False
    return all(
        w[z == k].sum() + 1e-14 >= minimum
        and nx.is_connected(graph.subgraph(np.flatnonzero(z == k)))
        for k in set(z)
    )


def map_catalog(d, size=24, kmax=12, minimum=0.01, queen=False):
    graph = d.queen if queen else d.graph
    n = len(d.w)
    w = d.weights
    target = min(kmax, 9 if kmax <= 12 else 15)

    # Adjacent Ward-type merges with priority to blocks under the exposure floor.
    def cluster(risk, goal):
        groups = {i: {i} for i in range(n)}
        z = np.arange(n)
        while len(groups) > 1:
            mass = np.bincount(z, w, minlength=n)
            need = (mass > 0) & (mass < minimum)
            if not need.any() and len(groups) <= goal:
                break
            val = np.bincount(z, w * risk, minlength=n) / np.where(mass > 0, mass, 1.0)
            pairs = {
                tuple(sorted((z[i], z[j]))) for i, j in graph.edges if z[i] != z[j]
            }

            def cost(pair):
                i, j = pair
                return (
                    not (need[i] or need[j]),
                    (val[i] - val[j]) ** 2 * mass[i] * mass[j] / (mass[i] + mass[j]),
                    i,
                    j,
                )

            i, j = min(pairs, key=cost)
            z[z == j] = i
            groups[i].update(groups.pop(j))
        return canonical(z)

    center = cluster(d.mu, target)
    z = np.array(center)
    seen = {center}
    catalog = [center]
    tags = ["KEEP"]
    stats = {}

    def add(tag, v):
        key = canonical(v)
        stats.setdefault(
            tag, dict(proposed=0, duplicate=0, rejected=0, eligible=0, retained=0)
        )
        s = stats[tag]
        s["proposed"] += 1
        if key in seen:
            s["duplicate"] += 1
            return
        seen.add(key)
        if not valid(graph, np.array(key), w, kmax, minimum):
            s["rejected"] += 1
            return
        s["eligible"] += 1
        options[tag].append(key)

    options = {t: [] for t in ["SPLIT", "MERGE", "SHIFT", "REZONE"]}
    for k in set(z):
        block = graph.subgraph(np.flatnonzero(z == k))
        if len(block) < 2:
            continue
        # Each cut of a spanning tree gives two connected pieces.
        tree = nx.minimum_spanning_tree(block)
        for a, b in list(tree.edges):
            tree.remove_edge(a, b)
            v = z.copy()
            v[list(nx.node_connected_component(tree, a))] = z.max() + 1
            tree.add_edge(a, b)
            add("SPLIT", v)
    for a, b in sorted(graph.edges):
        if z[a] == z[b]:
            continue
        v = z.copy()
        v[z == z[a]] = z[b]
        add("MERGE", v)
        for i, j in [(a, b), (b, a)]:
            if (z == z[i]).sum() <= 1:
                continue
            v = z.copy()
            v[i] = z[j]
            add("SHIFT", v)
    for s in (-1, 1):
        add("REZONE", cluster(d.mu * (1 + 0.07 * d.zone_sign * s), target))

    def dispersion(key):
        v = np.array(key)
        e = np.bincount(v, w)
        return sum(
            np.dot(w, (u - (np.bincount(v, w * u) / e)[v]) ** 2)
            for u in (d.mu, 4 * d.zone_sign)
        )

    for tag in options:
        options[tag].sort(key=lambda a: (dispersion(a), a))
    # Place both fresh signal-based maps in the common catalog. Preserve nested prefixes.
    schedule = (
        ["REZONE", "REZONE"]
        + ["SHIFT", "SPLIT", "MERGE"] * 5
        + ["SHIFT", "SPLIT", "SHIFT", "MERGE", "SHIFT", "SPLIT"]
    )
    while len(catalog) < size and any(options.values()):
        for tag in schedule:
            if options[tag]:
                catalog.append(options[tag].pop(0))
                tags.append(tag)
                stats[tag]["retained"] += 1
                if len(catalog) == size:
                    break
    check(
        all(valid(graph, np.array(k), w, kmax, minimum) for k in catalog),
        "invalid map in catalog",
    )
    return SimpleNamespace(
        maps=np.array(catalog),
        tags=tags,
        stats=stats,
        graph=graph,
        kmax=kmax,
        minimum=minimum,
        queen=queen,
    )


def project(z, target, base, w, band):
    # Weighted projection onto common block prices, individual bands and neutral quote.
    k = z.max() + 1
    mass = np.bincount(z, w)
    low = np.zeros(k)
    high = np.full(k, np.inf)
    np.maximum.at(low, z, base * (1 - band))
    np.minimum.at(high, z, base * (1 + band))
    budget = base @ w
    if (low > high).any() or low @ mass > budget or high @ mass < budget:
        return None
    y = np.array([np.bincount(z, u * w) / mass for u in target])
    left = (low - y).min(1)
    right = (high - y).max(1)
    for _ in range(50):
        mid = (left + right) / 2
        need = np.clip(y + mid[:, None], low, high) @ mass < budget
        left = np.where(need, mid, left)
        right = np.where(need, right, mid)
    return np.clip(y + ((left + right) / 2)[:, None], low, high)[:, z]


def demand(r, b, w, theta, eps):
    return w / (theta + (1 - theta) * (r / b) ** (eps / (1 - theta)))


def shocks(run, d, spec, root, phase, block, n):
    # Distinct fixed RNG components. All methods use the identical external bank.
    def rng(k):
        return stream(run.cfg["seed"], root, phase, block, k)

    T = spec.T
    I = len(d.w)
    regime = np.ones((n, T), dtype=np.int8)
    regime[:, 0] = rng(0).choice([-1, 1], n)
    if T > 1:
        regime[:, 1:] = regime[:, 0, None] * np.cumprod(
            np.where(rng(1).random((n, T - 1)) < 0.8, 1, -1), axis=1
        )
    signal = regime * np.where(rng(2).random((n, T)) < spec.signal, 1, -1)
    signal[:, 0] = 0
    nodes = np.zeros((n, T), dtype=np.int32)
    for t in range(1, T):
        nodes[:, t] = 2 * nodes[:, t - 1] + 1 + (signal[:, t] > 0)
    # Frequency stress changes the Poisson rate of the event component.
    counts = rng(3).poisson(6 * spec.freq, (n, T))
    evt = np.zeros((n * T, I), dtype=float)
    loc = np.repeat(np.arange(n * T), counts.ravel())
    dates = rng(4).integers(len(d.impact), size=len(loc))
    intensity = rng(5).lognormal(-0.5 * 0.55**2, 0.55, size=len(loc))
    for start in range(0, len(loc), 8192):
        ix = slice(start, start + 8192)
        np.add.at(evt, loc[ix], d.impact[dates[ix]] * intensity[ix, None] / 6)
    evt = evt.reshape(n, T, I)
    evt[:, :, d.unseen] = 1
    local = rng(6).lognormal(-0.5 * 0.18**2, 0.18, size=(n, T, I))
    factor = 1 + spec.spread * regime[:, :, None] * d.zone_sign
    x = d.mu * (0.65 * local + 0.35 * factor * evt * spec.severity)
    if spec.concentrate:
        mult = 1 + spec.concentrate * d.high
        if spec.normalized:
            mult *= np.dot(d.weights, d.mu) / np.dot(d.weights, d.mu * mult)
        x *= mult
    if spec.independent:
        # Whole trajectories permuted within observed signal histories.
        rnd = rng(7)
        for group in np.unique(nodes[:, -1]):
            rows = np.flatnonzero(nodes[:, -1] == group)
            if len(rows) < 2:
                continue
            original = x[rows]
            ordering = rnd.random((len(rows), I)).argsort(axis=0)
            x[rows] = original[ordering, :, np.arange(I)].transpose(0, 2, 1)
            check(
                np.allclose(original.sum(0), x[rows].sum(0), rtol=1e-11, atol=1e-9),
                "permutation drift",
            )
    check(np.isfinite(x).all() and (x >= 0).all(), "invalid shock")
    return SimpleNamespace(x=x, nodes=nodes, signal=signal, n=n)


def matmul(a, b, device):
    if device == "cpu":
        return a @ b.T
    with torch.inference_mode():
        bt = torch.as_tensor(b.T.copy(), dtype=torch.float64, device=device)
        out = []
        for start in range(0, len(a), 4096):
            out.append(
                (
                    torch.as_tensor(
                        a[start : start + 4096], device=device, dtype=torch.float64
                    )
                    @ bt
                )
                .cpu()
                .numpy()
            )
        return np.vstack(out)


class Market:
    def __init__(self, run, d, catalog, spec, root, prices=None):
        self.d = d
        self.catalog = catalog
        self.s = spec
        self.device = run.device
        self.root = root
        self.price_count = prices or run.cfg["prices"]
        w = d.weights
        b = d.mu * (1 + spec.loading)
        self.base = b
        self.annual = b @ w
        self.discounts = spec.delta ** np.arange(spec.T)
        self.pref = self.annual * self.discounts.sum()
        self.c = self.annual * spec.fee / 1e4
        self.eps = spec.eps * (np.where(d.high, 1.5, 0.9) if spec.hetero else 1.0)
        # Targets depend on training data only, with plus and minus signal tilts available ex ante.
        t = d.zone_sign
        h = d.high.astype(float) * 2 - 1
        u = (b - b.mean()) / b.std()
        targets = [
            b,
            np.full_like(b, self.annual),
            b * (1 + 0.055 * t),
            b * (1 - 0.055 * t),
            b * (1 + 0.06 * h),
            b * (1 - 0.045 * h),
            b * (1 + 0.02 * u),
            b * (1 - 0.02 * u),
        ]
        targets.extend(
            [b * (1 + a * v) for a in [0.035, -0.035, 0.08, -0.08] for v in [t, h]]
        )
        prices = []
        maps = []
        ind = []
        reject = 0
        dup = 0
        for i, z in enumerate(catalog.maps):
            candidates = project(z, targets[: self.price_count], b, w, spec.band)
            if candidates is None:
                reject += self.price_count
                continue
            distinct = set()
            for j, r in enumerate(candidates):
                key = np.round(r, 11).tobytes()
                if key in distinct:
                    dup += 1
                    continue
                distinct.add(key)
                vol = demand(r, b, w, spec.theta, self.eps)
                if (
                    vol.sum() < spec.floor - 1e-12
                    or vol[d.high].sum() < spec.highfloor * w[d.high].sum() - 1e-12
                    or vol @ d.mu < spec.charge * (w @ d.mu) - 1e-12
                ):
                    reject += 1
                    continue
                prices.append(r)
                maps.append(i)
                ind.append(j)
        check(
            len(prices) > 0 and 0 in maps,
            f"NO_CANDIDATE for reference map {asdict(spec)}",
        )
        self.counts = dict(
            proposed=len(catalog.maps) * self.price_count,
            accepted=len(prices),
            rejected=reject,
            duplicates=dup,
        )
        self.r = np.array(prices)
        self.map = np.array(maps)
        self.price_id = np.array(ind)
        self.q = demand(self.r, b, w, spec.theta, self.eps)
        self.premium = (self.q * self.r).sum(1)
        check(
            np.allclose(self.r @ w, self.annual, atol=1e-9, rtol=0)
            and np.all(abs(self.r / b - 1) <= spec.band + 1e-10),
            "quote bounds",
        )
        check(
            np.all(self.q >= 0) and np.all(self.q <= w / spec.theta + 1e-11),
            "invalid market size",
        )
        self.volume = self.q.sum(1)
        self.high = self.q[:, d.high].sum(1) / w[d.high].sum()
        self.cover = (self.q @ d.mu) / (w @ d.mu)
        self.admin = int(np.flatnonzero(self.map == 0)[0])
        self.A = len(prices)
        self.init = self.A
        from scipy.spatial.distance import cdist

        self.logmove = cdist(
            np.log(np.vstack([self.r, b])) * w, np.log(self.r) * w, "cityblock"
        )
        self.moves = np.vstack(
            [self.map[:, None] != self.map, np.zeros(self.A, bool)]
        ).astype(float)
        self.costp = spec.kp * 0.01 * self.annual * self.logmove
        self.costz = self.moves * self.c
        self.penalty = np.zeros_like(self.moves)
        self.turnover = np.zeros_like(self.moves)
        boundaries = np.array(
            [[z[i] != z[j] for i, j in catalog.graph.edges] for z in catalog.maps]
        )
        self.turnover[:-1] = cdist(
            boundaries[self.map], boundaries[self.map], metric="hamming"
        )
        if spec.legacy != "none":
            psi = ((self.r / self.annual - b / self.annual) ** 2) @ w
            mass = [np.bincount(z, w) for z in catalog.maps]
            cred = np.array([np.sqrt(v.min()) * np.sqrt(v).sum() for v in mass])[
                self.map
            ]
            terms = {
                "psi": 1e6 * psi,
                "cred": 25000 * cred,
                "price": 50000 * self.logmove,
                "zone": 150000 * self.turnover,
            }
            self.penalty = (
                sum(
                    value * (spec.factor if term == spec.legacy else 1.0)
                    for term, value in terms.items()
                )
                / d.w.sum()
            )
        self.cost = self.costp + self.costz + self.penalty
        self.internal = shocks(
            run,
            d,
            spec,
            root,
            "construction",
            0,
            max(256 if not run.quick else 64, 20 * 2 ** (spec.T - 1)),
        )
        self.features()

    def features(self):
        d = self.d
        w = d.weights
        risk = self.q * d.mu
        conc = np.square(risk / risk.sum(1)[:, None]).sum(1)
        self.raw = []
        self.phi = []
        for node in range(2**self.s.T - 1):
            t = (node + 1).bit_length() - 1
            mask = self.internal.nodes[:, t] == node
            check(mask.any(), "empty integration branch")
            x = self.internal.x[mask, t, :]
            returns = self.premium[None, :] - matmul(x, self.q, self.device)
            # Moment features are ex ante, costs for the actual inherited action are added below.
            raw = np.column_stack(
                [
                    returns.mean(0),
                    -es(-returns.T, self.s.alpha),
                    self.volume,
                    self.high,
                    self.cover,
                    -conc,
                ]
            )
            self.raw.append(raw)
            sc = raw.std(0)
            self.phi.append((raw - raw.mean(0)) / np.where(sc > 1e-10, sc, 1.0))
        self.phi = np.array(self.phi)
        self.raw = np.array(self.raw)
        self.annual_rule = []
        self.admin_rule = []
        for node in range(len(self.phi)):
            signal = 0 if node == 0 else (1 if node % 2 == 0 else -1)
            want = self.base * (1 + 0.055 * signal * d.zone_sign)
            distance = np.square(self.r - want) @ w
            self.annual_rule.append(int(np.argmin(distance)))
            self.admin_rule.append(
                int(np.argmin(np.where(self.map == 0, distance, np.inf)))
            )

    def bank(self, run, phase, block, n, sh=None):
        if sh is None:
            sh = shocks(run, self.d, self.s, self.root, phase, block, n)
        check(sh.n == n and sh.x.shape[1] == self.s.T, "bank size mismatch")
        loss = matmul(sh.x.reshape(-1, len(self.base)), self.q, self.device).reshape(
            n, self.s.T, self.A
        )
        return SimpleNamespace(loss=loss, nodes=sh.nodes, n=n)

    def cash(self, plans, bank):
        # Policies indexed by public binary signal histories. Profit feedback is reserved for the exact tree.
        ids = np.arange(bank.n)
        g = np.zeros((len(plans), bank.n))
        prev = self.init
        for t, disc in enumerate(self.discounts):
            act = plans[:, bank.nodes[:, t]]
            g += disc * (
                self.premium[act] - bank.loss[ids, t, act] - self.cost[prev, act]
            )
            prev = act
        return g

    def ledger(self, plan, bank):
        ids = np.arange(bank.n)
        prev = self.init
        rows = []
        g = np.zeros(bank.n)
        for t, disc in enumerate(self.discounts):
            act = plan[bank.nodes[:, t]]
            p = self.premium[act]
            l = bank.loss[ids, t, act]
            cp = self.costp[prev, act]
            cz = self.costz[prev, act]
            pen = self.penalty[prev, act]
            g += disc * (p - l - cp - cz - pen)
            rows.append(
                dict(
                    path=ids,
                    period=t,
                    node=bank.nodes[:, t],
                    action=act,
                    map_id=self.map[act],
                    premium=p,
                    loss=l,
                    price_cost=cp,
                    map_cost=cz,
                    penalty=pen,
                    move=self.moves[prev, act],
                    boundary=self.turnover[prev, act],
                    volume=self.volume[act],
                    high=self.high[act],
                    coverage=self.cover[act],
                    discount=np.full(bank.n, disc),
                    cum=g.copy(),
                )
            )
            prev = act
        check(
            np.allclose(g, self.cash(plan[None], bank)[0], rtol=1e-10, atol=1e-9),
            "ledger failure",
        )
        return g, rows
