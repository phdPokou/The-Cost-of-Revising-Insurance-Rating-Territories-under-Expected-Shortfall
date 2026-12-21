"""Economic experiments. All monetary summaries use a common reference exposure."""

from dataclasses import replace, asdict
from time import perf_counter
import numpy as np
import pandas as pd
import torch
from .core import es, score, check, save, write, read, stream, sha, PHASES
from .market import Market, Spec, map_catalog, matmul, shocks
from .policies import competitors, direct
from .learning import learning, gradient_test, train

F = "DIRECT-F"
D = "DIRECT-D"


def frame(run, name, rows):
    df = pd.DataFrame(rows)
    save(run.metrics / (name + ".csv"), df)
    return df


def banks(run, m):
    return m.bank(run, "search", 0, run.cfg["search"]), m.bank(
        run, "select", 0, run.cfg["select"]
    )


def cashblocks(run, m, plans, phase, n):
    # Independent, immutable 8192-path blocks. Doubling preserves the prefix.
    parts = []
    for i, start in enumerate(range(0, n, 8192)):
        bank = m.bank(run, phase, i, min(n - start, 8192))
        parts.append(m.cash(plans, bank))
    return np.hstack(parts)


def contrast(g, ref, m):
    dm = (g.mean() - ref.mean()) * 1e4 / m.pref
    de = (es(-ref, m.s.alpha) - es(-g, m.s.alpha)) * 1e4 / m.pref
    return dict(
        mean=g.mean(),
        ES=es(-g, m.s.alpha),
        J=score(g, m.s.alpha, m.s.lam),
        delta_mean_bp=dm,
        minus_delta_es_bp=de,
        delta_J_bp=dm + m.s.lam * de,
    )


def influence(g, s):
    # Empirical influence of mean minus lambda times ES, for pilot sizing only.
    loss = -g
    v = np.quantile(loss, s.alpha, axis=-1, method="inverted_cdf", keepdims=True)
    return g - s.lam * (v + np.maximum(0, loss - v) / (1 - s.alpha))


def accounts(run, d):
    cfg = run.cfg
    cat = map_catalog(d, cfg["menu"])
    write(
        run.dir / "metadata" / "menu.json",
        dict(tags=cat.tags, stats=cat.stats, maps=cat.maps, codes=d.codes),
    )
    models = {}
    vals = []
    pilot = []
    ledgers = []
    cover = []
    cells = []
    edges = []
    rows = []
    for root in cfg["roots"]:
        m = Market(run, d, cat, Spec(), root)
        run.event("MENU", root=root, **m.counts)
        plans, trace = competitors(run, m, *banks(run, m))
        check(plans["COMMON-ROOT"][0] == plans[F][0], "starting action")
        write(
            run.snap / f"policies_{root}.json",
            dict(plans=plans, trace=trace, reference=m.pref, spec=asdict(m.s)),
        )
        np.savez_compressed(
            run.snap / f"menu_{root}.npz",
            rates=m.r,
            volumes=m.q,
            map_id=m.map,
            price_id=m.price_id,
            reference=m.base,
            weights=d.weights,
            mean=d.mu,
            high=d.high,
        )
        models[root] = (m, plans)
        validation = cashblocks(
            run, m, np.array(list(plans.values())), "val", cfg["val"]
        )
        for method, x in zip(plans, validation):
            vals.append(
                dict(
                    root=root,
                    method=method,
                    **contrast(x, validation[list(plans).index(F)], m),
                )
            )
        # Representative public history chosen in advance, not a median of boundaries.
        node = 2 ** (m.s.T - 1) - 1
        f, b = plans[F][node], plans[D][node]
        for i, code in enumerate(d.codes):
            cells.append(
                dict(
                    root=root,
                    code=code,
                    node=node,
                    risk=d.mu[i],
                    r_F=m.r[f, i],
                    r_D=m.r[b, i],
                    q_F=m.q[f, i],
                    q_D=m.q[b, i],
                    price_pct=100 * (m.r[b, i] / m.r[f, i] - 1),
                    volume_pct=100 * (m.q[b, i] / m.q[f, i] - 1),
                )
            )
        for i, j in cat.graph.edges:
            left, right = cat.maps[m.map[[f, b]]]
            edges.append(
                dict(
                    root=root,
                    i=i,
                    j=j,
                    node=node,
                    change=int(right[i] != right[j]) - int(left[i] != left[j]),
                )
            )
    frame(run, "validation", vals)
    frame(run, "cell_effects", cells)
    frame(run, "boundaries", edges)
    n = cfg["conf"]
    if not run.quick:
        while True:
            variances = []
            for root, (m, plans) in models.items():
                g = cashblocks(run, m, np.array([plans[F], plans[D]]), "pilot", n)
                delta = np.diff(influence(g, m.s), axis=0)[0] * 1e4 / m.pref
                variances.append(delta.var(ddof=1) / n)
            half = 1.96 * np.sqrt(sum(variances)) / len(models)
            pilot.append(dict(n=n, halfwidth_bp=half))
            run.event("PILOT", n=n, halfwidth_bp=half)
            if half <= 0.5 or n >= 131072:
                break
            n *= 2
    write(
        run.snap / "before_conf.json",
        dict(
            paths=n,
            pilot=pilot,
            policy_sha256={
                str(k): sha(run.snap / f"policies_{k}.json") for k in models
            },
        ),
    )
    samples = {}
    for root, (m, plans) in models.items():
        run.event("CONF", root=root, n=n)
        samples[root] = {name: [] for name in plans}
        for i, start in enumerate(range(0, n, 8192)):
            bank = m.bank(run, "conf", i, min(n - start, 8192))
            for name, plan in plans.items():
                g, raw = m.ledger(plan, bank)
                samples[root][name].append(g)
                df = pd.concat([pd.DataFrame(x) for x in raw], ignore_index=True)
                df["path"] += start
                save(run.dir / "shards" / f"{root}_{name}_{i}.parquet", df)
                a = {
                    k: (df[k] * df.discount).sum() / n
                    for k in ["premium", "loss", "price_cost", "map_cost", "penalty"]
                }
                ledgers.append(dict(root=root, method=name, **a, net=g.sum() / n))
                c = {
                    k: df[k].sum() / n / m.s.T
                    for k in ["volume", "high", "coverage", "boundary"]
                }
                cover.append(
                    dict(root=root, method=name, **c, revisions=df.move.sum() / n)
                )
        samples[root] = {k: np.concatenate(v) for k, v in samples[root].items()}
        for name, g in samples[root].items():
            rows.append(
                dict(
                    root=root,
                    method=name,
                    paths=n,
                    reference=m.pref,
                    **contrast(g, samples[root][F], m),
                )
            )
    for name, arr in [("ledger_summary", ledgers), ("coverage_summary", cover)]:
        df = pd.DataFrame(arr).groupby(["root", "method"], as_index=False).sum()
        if name == "ledger_summary":
            check(
                np.max(
                    abs(
                        df.premium
                        - df.loss
                        - df.price_cost
                        - df.map_cost
                        - df.penalty
                        - df.net
                    )
                )
                < 1e-8,
                "accounting",
            )
        else:
            check(
                (df.volume >= 0.98 - 1e-10).all() and (df.high >= 0.95 - 1e-10).all(),
                "floor",
            )
        frame(run, name, df)
    frame(run, "seed_scores", rows)
    return models, samples


def paired(run, models, samples):
    B = run.cfg["boot"]
    rows = []
    loo = []
    dist = {}
    for root, (m, plans) in models.items():
        data = samples[root]
        n = len(data[F])
        run.event("BOOTSTRAP", root=root, draws=B, paths=n)
        rng = stream(run.cfg["seed"], root, "bootstrap", 0)
        # Reuse identical resampling indices and duplicate policies within a repetition.
        reps = {}
        keys = {}
        for k, v in data.items():
            keys[k] = next((j for j in reps if np.array_equal(data[j], v)), k)
            if keys[k] == k:
                reps[k] = np.zeros(B)
        for start in range(0, B, 16):
            ix = rng.integers(n, size=(min(16, B - start), n), dtype=np.int32)
            for k, a in reps.items():
                a[start : start + len(ix)] = score(data[k][ix], m.s.alpha, m.s.lam)
            if start % 400 == 0:
                run.event("BOOT", root=root, completed=start + len(ix), total=B)
        for k in plans:
            dist.setdefault(k, []).append(
                (reps[keys[k]] - reps[keys[F]]) * 1e4 / m.pref
            )
    for k, v in dist.items():
        bootstrap = np.mean(v, axis=0)
        lo, hi = np.quantile(bootstrap, [0.025, 0.975])
        x = np.array(
            [
                contrast(samples[r][k], samples[r][F], m)["delta_J_bp"]
                for r, (m, _) in models.items()
            ]
        )
        if len(x) > 1:
            for i, r in enumerate(models):
                loo.append(dict(method=k, omit=r, delta_J_bp=np.delete(x, i).mean()))
        rows.append(
            dict(
                method=k,
                estimate=x.mean(),
                lo=lo,
                hi=hi,
                mc_halfwidth=(hi - lo) / 2,
                minimum=x.min(),
                maximum=x.max(),
                median=np.median(x),
                positive=(x > 0).sum(),
                roots=len(x),
                status="DIAGNOSTIC"
                if run.quick
                else ("IMPRECISE" if hi - lo > 1 else "OK"),
            )
        )
    if loo:
        frame(run, "leave_one_out", loo)
    frame(run, "paired_uncertainty", rows)
    frame(run, "bootstrap_draws", {k: np.mean(v, axis=0) for k, v in dist.items()})


def fit_pair(run, m, budget=1):
    a, b = banks(run, m)
    return np.array([direct(run, m, k, a, b, budget=budget)[0] for k in [F, D]])


def outcome(m, plans, bank):
    pair = m.cash(plans, bank)
    z = contrast(pair[1], pair[0], m)
    err = np.diff(influence(pair, m.s), axis=0)[0] * 1e4 / m.pref
    z.update(
        J_F=score(pair[0], m.s.alpha, m.s.lam),
        mc_se=err.std(ddof=1) / np.sqrt(bank.n),
        n=bank.n,
    )
    for label, plan in zip(["F", "D"], plans):
        a = plan[bank.nodes]
        z["volume_" + label] = m.volume[a].mean()
        z["high_" + label] = m.high[a].mean()
        z["coverage_" + label] = m.cover[a].mean()
        z["moves_" + label] = (m.map[a[:, 1:]] != m.map[a[:, :-1]]).sum() / bank.n
        z["price_" + label] = m.premium[a].mean()
    return z


def cache(run, key, func):
    path = run.snap / (key + ".json")
    receipt = path.with_suffix(".sha256")
    if (
        run.resuming
        and path.is_file()
        and receipt.is_file()
        and receipt.read_text(encoding="utf-8") == sha(path)
    ):
        return read(path)
    rows = func()
    write(path, rows)
    receipt.write_text(sha(path), encoding="utf-8")
    return rows


def grid(run, models):
    cfg = run.cfg
    rows = []
    for root, (base, plans) in models.items():
        for independent in [False, True]:
            for i, eps in enumerate(cfg["eps_grid"]):
                run.event("GRID", root=root, independent=independent, elasticity=eps)

                def group():
                    group_rows = []
                    s = Spec(eps=eps, independent=independent)
                    m = Market(run, base.d, base.catalog, s, root)
                    frozen = fit_pair(run, m)
                    bank = m.bank(run, "stress", 0, cfg["secondary"])
                    for fee in cfg["fee_grid"]:
                        # Only the map invoice changes. Reuse identical shocks and legal actions.
                        m.s = replace(s, fee=fee)
                        m.c = fee * m.annual / 1e4
                        m.costz = m.moves * m.c
                        m.cost = m.costp + m.penalty + m.costz
                        fitted = fit_pair(run, m) if fee != 1 else frozen
                        for mode, p in [("frozen", frozen), ("refit", fitted)]:
                            group_rows.append(
                                dict(
                                    root=root,
                                    independent=independent,
                                    eps=eps,
                                    fee=fee,
                                    mode=mode,
                                    **outcome(m, p, bank),
                                    status="OK",
                                    plans=p.tolist(),
                                )
                            )
                    return group_rows

                rows.extend(cache(run, f"grid_{root}_{int(independent)}_{i}", group))
    df = frame(run, "stress_cells", rows)
    check(
        len(df) == len(models) * len(cfg["eps_grid"]) * len(cfg["fee_grid"]) * 4
        and not df.duplicated(["root", "eps", "fee", "mode", "independent"]).any(),
        "grid incomplete",
    )


def variants(quick):
    for k, levels in dict(
        freq=[1.25],
        severity=[1.25],
        concentrate=[0.5],
        signal=[0.5, 1.0],
        kp=[0, 0.5, 2, 4],
        delta=[1.0],
        alpha=[0.90, 0.975],
        lam=[0, 0.25, 1.5],
        theta=[0.2, 0.8],
        floor=[1.0],
        highfloor=[1.0],
        charge=[0.98],
        band=[0.1, 0.3],
        T=[1, 5],
        loading=[0.04, 0.12],
        hetero=[True],
    ).items():
        if quick and k not in ["freq", "signal", "kp", "charge", "T"]:
            continue
        for x in levels:
            yield f"{k}_{x}", Spec(**{k: x}), {}
    if quick:
        return
    yield "concentration_normalized", Spec(concentrate=0.5, normalized=True), {}
    for k, levels in dict(queen=[True], kmax=[6, 18], minimum=[0.005, 0.02]).items():
        for x in levels:
            yield f"{k}_{x}", Spec(), {k: x}
    for eps in [0, 0.1, 0.6, 1.0]:
        for kp in [0, 0.5, 1, 2, 4]:
            yield f"eps{eps}_kp{kp}", Spec(eps=eps, kp=kp), {}
    for spread in [0, 0.6]:
        for fee in [0, 0.25, 1, 4, 16]:
            yield f"spread{spread}_fee{fee}", Spec(spread=spread, fee=fee), {}
    for k, v in [("base", 1)] + [
        (k, v) for k in ["psi", "cred", "price", "zone"] for v in [0, 0.5, 2, 4]
    ]:
        yield f"legacy_{k}_{v}", Spec(legacy=k, factor=v), {}


def transfer(m, base, p):
    # Only identical legal prices and labelled maps may be transferred.
    if m.s.T != base.s.T or not np.array_equal(m.catalog.maps, base.catalog.maps):
        return None
    keys = {(a, b): i for i, (a, b) in enumerate(zip(m.map, m.price_id))}
    a = np.array(
        [keys.get((base.map[i], base.price_id[i]), -1) for i in p.ravel()]
    ).reshape(p.shape)
    if (a < 0).any() or not np.allclose(m.r[a], base.r[p], rtol=0, atol=1e-10):
        return None
    return a


def sensitivity(run, models):
    import copy

    rows = []
    cfg = run.cfg
    experiments = list(variants(run.quick))
    for root, (base, plans) in models.items():
        for i, (key, s, opts) in enumerate(experiments):
            run.event(
                "SENSITIVITY",
                root=root,
                index=i + 1,
                total=len(experiments),
                scenario=key,
            )

            def solve():
                cat = map_catalog(base.d, cfg["menu"], **opts) if opts else base.catalog
                m = Market(run, base.d, cat, s, root)
                bank = m.bank(run, "stress", 1, cfg["secondary"])
                pair = fit_pair(run, m)
                fixed = transfer(m, base, np.array([plans[F], plans[D]]))
                info = dict(
                    root=root,
                    scenario=key,
                    accepted=m.A,
                    status="OK",
                    eps=s.eps,
                    fee=s.fee,
                    kp=s.kp,
                    legacy=s.legacy,
                )
                results = [
                    dict(
                        **info,
                        mode="refit",
                        transfer="available" if fixed is not None else "incompatible",
                        **outcome(m, pair, bank),
                    )
                ]
                if fixed is not None:
                    results.append(
                        dict(
                            **info,
                            mode="frozen",
                            transfer="available",
                            **outcome(m, fixed, bank),
                        )
                    )
                if s.legacy != "none":
                    # Dedicated DEV refits, paired initialization across penalty variants.
                    dev = copy.copy(run)
                    dev.cfg = dict(cfg, stages=2, updates=100, transitions=2000)
                    dev.snap = run.snap / f"dev_{key}"
                    dev.snap.mkdir(exist_ok=True)
                    sel = m.bank(run, "qrselect", 8, cfg["select"])
                    diag = m.bank(run, "diag", 98, 512)
                    qpool, stats = train(dev, m, 201, "tail", 0.1, sel, diag, 50)
                    choice = score(m.cash(qpool, sel), s.alpha, s.lam).argmax()
                    write(
                        dev.snap / f"fit_{root}.json",
                        dict(spec=asdict(s), selected=choice, pool=qpool, stats=stats),
                    )
                    results.append(
                        dict(
                            **info,
                            mode="DEV_QR_vs_refit_F",
                            transfer="dev",
                            **outcome(m, np.array([pair[0], qpool[choice]]), bank),
                        )
                    )
                return results

            rows.extend(cache(run, f"sensitivity_{root}_{i}", solve))
    df = frame(run, "sensitivity", rows)
    ranks = df.query("mode=='refit'").copy()
    ranks["rank"] = ranks.groupby("root").delta_J_bp.rank(ascending=False)
    frame(run, "scenario_ranks", ranks)
    # Delete complete event dates (not individual communes) from the annual training total.
    d = base.d
    tot = d.events.sum(axis=1)
    ix = np.argsort(-tot, kind="stable")[:10]
    frame(
        run,
        "large_dates",
        dict(
            event_index=ix,
            records=tot[ix],
            train_rate_without_per_1000=1000
            * (tot.sum() - tot[ix])
            / (7 * d.den.sum()),
        ),
    )


def diagnostic(run, models, samples):
    rows = []
    summary = []
    for root, (m, _) in models.items():
        start = perf_counter()
        if run.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        plans, stats = learning(run, m)
        rows += stats
        write(run.snap / f"qr_policies_{root}.json", plans)
        ref = samples[root][F]
        values = cashblocks(run, m, np.array(list(plans.values())), "conf", len(ref))
        peak = torch.cuda.max_memory_allocated() / 2**20 if run.device == "cuda" else 0
        for method, x in zip(plans, values):
            summary.append(
                dict(
                    root=root,
                    method=method,
                    **contrast(x, ref, m),
                    gpu_peak_MiB=peak,
                    root_seconds=perf_counter() - start,
                )
            )
        np.savez_compressed(
            run.dir / "shards" / f"qr_{root}.npz",
            profits=values,
            names=np.array(list(plans)),
        )
    frame(run, "qr_diagnostics", rows)
    frame(run, "qr_scores", summary)


def numerical(run, models):
    cfg = run.cfg
    check(len(set(PHASES.values())) == len(PHASES), "phase collision")
    parity = gradient_test(run.device)
    replay_check(run, next(iter(models.values()))[0])
    rows = []
    seen = set()
    for root, (m, plans) in models.items():
        run.event("NUMERICS", root=root)
        import hashlib

        for phase in PHASES:
            digest = hashlib.sha256(
                stream(cfg["seed"], root, phase, 0, 0).bytes(128)
            ).hexdigest()
            check(digest not in seen, "stream collision")
            seen.add(digest)
        sh = shocks(run, m.d, m.s, root, "diag", 204, 256)
        device = matmul(sh.x[:, 0], m.q, run.device)
        error = np.max(abs(device - sh.x[:, 0] @ m.q.T))
        check(error < 1e-7, "precision drift")
        off = Market(run, m.d, m.catalog, Spec(eps=0, kp=0, fee=0), root)
        check(np.allclose(off.q, m.d.weights) and np.ptp(off.premium) < 1e-8, "OFF")
        bank = off.bank(run, "diag", 1, 256)
        check(np.max(np.ptp(bank.loss, axis=-1)) < 1e-8, "OFF losses")
        orig = np.array([plans[F], plans[D]])
        more = fit_pair(run, m, 2)
        big = Market(
            run,
            m.d,
            map_catalog(m.d, 2 * cfg["menu"]),
            Spec(),
            root,
            prices=2 * cfg["prices"],
        )
        check(
            np.array_equal(big.catalog.maps[: len(m.catalog.maps)], m.catalog.maps),
            "menu prefix",
        )
        expanded = fit_pair(run, big, 2)
        n = cfg["secondary"]
        for name, market, p in [
            ("base", m, orig),
            ("budget2", m, more),
            ("menu2_budget2", big, expanded),
        ]:
            x = cashblocks(run, market, p, "diag", 2 * n)
            reverse = cashblocks(run, market, p[::-1], "diag", 2 * n)
            check(np.array_equal(x, reverse[::-1]), "order or replay failed")
            for k in [n, 2 * n]:
                rows.append(
                    dict(
                        root=root,
                        variant=name,
                        paths=k,
                        actions=market.A,
                        **contrast(x[1, :k], x[0, :k], market),
                    )
                )
    frame(run, "numerical", rows)
    write(
        run.metrics / "quality.json",
        dict(
            gradient_max_error=parity,
            distinct_streams=len(seen),
            ordered_replay=True,
            checkpoint_replay=True,
            device=run.device,
            backend_test="CPU/CUDA" if run.device == "cuda" else "CPU only",
            last_matmul_max_error=error,
        ),
    )


def replay_check(run, m):
    """Real stage-boundary restart with an intentionally incomplete second directory."""
    import copy
    from shutil import copyfile

    dev = copy.copy(run)
    dev.cfg = dict(run.cfg, updates=3, transitions=96, stages=2)
    dev.resuming = False
    dev.quick = True
    banksmall = m.bank(dev, "diag", 406, 128)
    original = run.snap / "reference_restart"
    dev.snap = original
    original.mkdir(exist_ok=True)
    a, b = train(dev, m, 1, "mean", 0.1, banksmall, banksmall, 61)
    dev.snap = run.snap / "partial_restart"
    dev.snap.mkdir(exist_ok=True)
    for file in original.glob("*_0.*"):
        copyfile(file, dev.snap / file.name)
    dev.resuming = True
    c, d = train(dev, m, 1, "mean", 0.1, banksmall, banksmall, 61)
    check(
        np.array_equal(a, c) and b[-1]["last_loss"] == d[-1]["last_loss"],
        "restart mismatch",
    )
    states = [
        torch.load(next(path.glob("*_1.pt")), weights_only=True, map_location="cpu")[
            "model"
        ]
        for path in [original, dev.snap]
    ]
    check(
        all(torch.equal(tensor, states[1][k]) for k, tensor in states[0].items()),
        "restart changed model parameters",
    )
    run.event("RESTART_VERIFIED", root=m.root, stages=2)
