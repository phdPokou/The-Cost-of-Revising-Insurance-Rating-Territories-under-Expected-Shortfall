"""Independent finite-tree checks, ES certificates and nested policy gaps."""

from fractions import Fraction as F
from itertools import product
import numpy as np
import pandas as pd
import networkx as nx
from .core import es, score, save, check, stream, write


def rational(c):
    # Independent direct enumeration on the 3-cell problem; all quantities are rational.
    p = (F(1, 40), F(19, 40)) * 2
    answers = []
    for fixed in [True, False]:
        best = None
        for root in [1, -1]:
            choices = []
            for hot in [0, 2]:
                rows = []
                for side in [root] if fixed else [1, -1]:
                    for i in range(-4, 5):
                        x = F(i, 4)
                        dx = [x, -x / 2, -x / 2][::side]
                        charge = sum(u * u for u in dx) + c * int(side != root)
                        rows.append(
                            (
                                charge + 6 * (4 - dx[hot]),
                                charge - F(6, 19) * (4 - dx[hot]),
                            )
                        )
                choices.append(rows)
            for a, b in product(*choices):
                y = a + b
                mass = F(1, 20)
                tail = 0
                for v, w in sorted(zip(y, p), reverse=True):
                    take = min(mass, w)
                    tail += take * v * 20
                    mass -= take
                j = -sum(v * w for v, w in zip(y, p)) - tail
                if best is None or j > best:
                    best = j
        answers.append(best)
    return answers


def vertices(prob, alpha):
    # At most one unsaturated coordinate at a vertex.
    cap = prob / (1 - alpha)
    out = []
    for i in range(len(cap)):
        for bits in product([0, 1], repeat=len(cap) - 1):
            q = cap * np.insert(np.array(bits), i, 0)
            q[i] = 1 - q.sum()
            if -1e-12 <= q[i] <= cap[i] + 1e-12:
                out.append(q)
    return np.unique(np.round(out, 13), axis=0)


def augmented_dp(rewards, maps, k, c, alpha, fixed):
    # Each signal decision is common to its two descendants. One global threshold.
    best = -np.inf
    for root in range(k):
        allow = (maps == root) if fixed else np.ones(len(maps), bool)
        profits = rewards[:, allow, :] - c * (maps[allow] != root)[None, :, None]
        thresholds = np.unique(-profits)
        utility = (
            profits[None]
            - thresholds[:, None, None, None]
            - np.maximum(-profits[None] - thresholds[:, None, None, None], 0)
            / (1 - alpha)
        )
        conditional = utility @ np.array([0.05, 0.95])
        best = max(best, conditional.max(axis=2).mean(axis=1).max())
    return best


def three_dates():
    # Initial commitment, intermediate accumulated margin, last offer before terminal shock.
    p = np.array([0.25] * 4)
    leaves = np.array([[-3, 1], [2, 4]])
    rows = []
    for hist in (-2, 3):
        rows.append(hist + leaves)
    plans = [np.r_[rows[0][i], rows[1][j]] for i, j in product(range(2), repeat=2)]
    a = max(np.dot(p, w) - es(-w, 0.75, p) for w in plans)
    b = max(
        np.mean(
            [
                max(np.mean(w - t - 4 * np.maximum(-w - t, 0)) for w in node)
                for node in rows
            ]
        )
        for t in np.unique(-np.array(rows))
    )
    check(abs(a - b) < 1e-12, "three-date cumulative state")
    return a


def fixture(n, grid, case):
    graph = nx.cycle_graph(4) if grid else nx.path_graph(n)
    partitions = []
    for bits in product([0, 1], repeat=n - 1):
        z = np.array((0,) + bits)
        if z.sum() and all(
            nx.is_connected(graph.subgraph(np.flatnonzero(z == i))) for i in (0, 1)
        ):
            partitions.append(z)
    mids = []
    xs = []
    for i, z in enumerate(partitions):
        v = np.where(z == 0, 1.0, -(z == 0).sum() / z.sum())
        v /= np.max(np.abs(v))
        for u in np.arange(-4, 5) / 4:
            x = v * u
            if case == "floor" and (x[0] > 0.25 or x[-1] > 0.25):
                continue
            mids.append(i)
            xs.append(x)
    x = np.array(xs)
    maps = np.array(mids)
    slope = np.ones(n)
    if case == "inelastic":
        slope[:] = 0
    if case == "heterogeneous":
        slope = np.linspace(0.5, 1.4, n)
    q = 4 - slope * x
    gross = (x * q).sum(1)
    rewards = []
    for s, hot in enumerate([0, 0 if case == "stable" else n - 1]):
        amp = 6 if case != "rerank" or s == 0 else 0.2
        common = -24 * s if case == "rerank" else 0
        rewards.append(
            (gross + common)[:, None] - q[:, hot, None] * np.array([amp, -amp / 19])
        )
    return np.array(rewards), maps, x, q, len(partitions)


def analyse(run, n, grid, case, alpha, costs):
    rewards, maps, x, q, k = fixture(n, grid, case)
    root, i, j = np.indices((k, len(x), len(x))).reshape(3, -1)
    m = (
        np.column_stack([maps[i] != root, maps[j] != root])
        .repeat(2, axis=1)
        .astype(float)
    )
    w = np.column_stack([rewards[0, i], rewards[1, j]])
    p = np.array([0.025, 0.475, 0.025, 0.475])
    dual = vertices(p, alpha)
    pay = w @ (p + dual).T
    slopes = m @ (p + dual).T
    fixed = m.sum(1) == 0
    v0 = pay.min(1)
    vf = v0[fixed].max()
    mobile = ~fixed
    critical = max(0.0, ((pay[mobile] - vf) / slopes[mobile]).min(1).max())
    tail = np.array([0.5, 0, 0.5, 0])
    results = []
    gaps = []
    family = ("grid4" if grid else f"path{n}") + "-" + case
    rng = stream(
        run.cfg["seed"],
        101,
        "select",
        100,
        n,
        int(grid),
        int(alpha * 1000),
        ["mobile", "stable", "rerank", "inelastic", "floor", "heterogeneous"].index(
            case
        ),
    )
    sampled = rng.choice(4, 64, p=p)
    for fee in costs:
        profit = w - fee * m
        # Enumerate policies by direct sorting, independently of threshold DP.
        order = profit.argsort(axis=1)
        prob = p[order]
        taken = np.clip(1 - alpha - (np.cumsum(prob, axis=1) - prob), 0, prob)
        means = profit @ p
        risk = -(np.take_along_axis(profit, order, axis=1) * taken).sum(1) / (1 - alpha)
        v = means - risk
        check(
            np.allclose(v, (pay - fee * slopes).min(1), atol=2e-10, rtol=0),
            "ES dual parity",
        )
        vd = v.max()
        res = max(
            abs(augmented_dp(rewards, maps, k, fee, alpha, True) - vf),
            abs(augmented_dp(rewards, maps, k, fee, alpha, False) - vd),
        )
        check(res < 1e-9, "DP versus enumeration")
        check((vd > vf + 1e-8) == (fee < critical - 1e-8), "critical cost")
        # Shared worst-event certificate only at alpha=.95. At other levels use a feasible dual vector.
        witness = tail if abs(alpha - 0.95) < 1e-9 else dual[np.argmax(dual @ tail)]
        upper = profit @ (p + witness)
        sf = np.where(fixed, upper, -np.inf).argmax()
        sd = upper.argmax()
        lb = max(0.0, v[sd] - upper[sf])
        ub = upper[sd] - v[sf]
        check(lb <= vd - vf + 1e-8 and vd - vf <= ub + 1e-8, "invalid gain bounds")
        # Remove only floating-point inversions of coincident dual bounds.
        if ub < lb:
            ub = lb
        # Nested families, coarse price menu then symmetric contingent moves, independent SELECT
        use = np.max(abs(x), axis=1)
        menu = (np.isclose(2 * use[i], np.round(2 * use[i]))) & (
            np.isclose(2 * use[j], np.round(2 * use[j]))
        )
        pool = menu & np.isclose(use[i], use[j])
        idx = np.flatnonzero(pool)
        selected = idx[score(profit[idx][:, sampled], alpha, 1.0).argmax()]
        vm = v[menu].max()
        vp = v[pool].max()
        losses = np.array([vd - vm, vm - vp, vp - v[selected]])
        check(
            losses.min() > -1e-9 and abs(losses.sum() - (vd - v[selected])) < 1e-9,
            "non-nested gaps",
        )
        gaps.append(
            dict(
                family=family,
                alpha=alpha,
                cost=fee,
                V_all=vd,
                V_menu=vm,
                V_pool=vp,
                J_selected=v[selected],
                menu_gap=losses[0],
                generation_gap=losses[1],
                selection_gap=losses[2],
                regret=losses.sum(),
                gain=vd - vf,
            )
        )
        best_fixed = np.where(fixed, v, -np.inf).argmax()
        volume = (q[i].sum(1) + q[j].sum(1)) / 2
        match = (abs(means - means[best_fixed]) <= 0.0001 * 40 * n + 1e-12) & (
            abs(volume - volume[best_fixed]) <= 0.01 * volume[best_fixed]
        )
        counts = {}
        for bp, pct in [(0, 0), (0.5, 0.5), (2, 2)]:
            valid = (abs(means - means[best_fixed]) <= bp * 1e-4 * 40 * n + 1e-12) & (
                abs(volume - volume[best_fixed])
                <= pct * 0.01 * volume[best_fixed] + 1e-12
            )
            counts[f"matched_{bp}"] = int(valid.sum())
        results.append(
            dict(
                **counts,
                family=family,
                n=n,
                alpha=alpha,
                cost=fee,
                plans=len(v),
                fixed_plans=int(fixed.sum()),
                fixed=vf,
                dynamic=vd,
                gain=vd - vf,
                threshold=critical,
                lower=lb,
                upper=ub,
                width=ub - lb,
                certified=abs(upper[sd] - v[sd]) + abs(upper[sf] - v[sf]) < 1e-9,
                dp_error=res,
                matched=match.sum(),
                ES_min=risk[match].min(),
                ES_max=risk[match].max(),
                status="PASS",
            )
        )
    return results, gaps


def exact(run):
    check(abs(es([0, 10, 30], 0.95, [0.9, 0.08, 0.02]) - 18) < 1e-10, "ATOM")
    check(np.isclose(score(np.array([100.0])), 175), "SIGN")
    check(
        np.isclose(es([0, 1, 2], 0.95, [0.9025, 0.095, 0.0025]), 1.05)
        and np.isclose(es([0, 2], 0.95, [0.95, 0.05]), 2),
        "DEP",
    )
    tests = {}
    for fee in [F(0), F(1), F(9, 8), F(5, 4), F(8)]:
        a, b = rational(fee)
        check(a == F(-177, 8) and b - a == max(0, F(9, 8) - fee), "SPACE")
        tests[str(fee)] = [str(a), str(b)]
    p = np.array([0.5, 0.5])
    v = vertices(p, 0.5) + p
    cstar = min((v @ [1, 3]) / (v @ [0, 1])[...])
    check(abs(cstar - 10 / 3) < 1e-10, "SWITCH")
    write(
        run.metrics / "rational.json",
        dict(space=tests, switch=cstar, three_dates=three_dates()),
    )
    rows = []
    gaps = []
    for n, grid in [(3, False), (4, False), (5, False), (4, True)]:
        run.event("TREE", n=n, grid=grid)
        for case in [
            "mobile",
            "stable",
            "rerank",
            "inelastic",
            "floor",
            "heterogeneous",
        ]:
            for alpha in [0.95] if run.quick else [0.9, 0.95, 0.975]:
                costs = (
                    [0, 0.25, 0.5, 0.75, 1, 1.125, 1.25, 1.5, 2, 4, 8]
                    if n == 3 and alpha == 0.95
                    else [0, 1, 1.125, 1.25, 8]
                )
                a, b = analyse(run, n, grid, case, alpha, costs)
                if n == 3 and case == "mobile" and alpha == 0.95:
                    check(abs(a[0]["threshold"] - 1.125) < 1e-8, "grid threshold")
                rows += a
                gaps += b
    save(run.metrics / "exact_cost_curve.csv", pd.DataFrame(rows))
    return pd.DataFrame(gaps)


def oracle_gaps(run, df):
    check(
        (df[["menu_gap", "generation_gap", "selection_gap"]].sum(axis=1) - df.regret)
        .abs()
        .max()
        < 1e-8,
        "regret mismatch",
    )
    save(run.metrics / "oracle_gaps.csv", df)
