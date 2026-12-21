"""French branch: administrative incidence, no observed indemnities."""

import gzip, json
from types import SimpleNamespace
import numpy as np
import pandas as pd
import networkx as nx
import shapely
from pyproj import Transformer
from scipy.optimize import minimize
from .core import check, read, require, save, write, stream

DEPS = [f"{i:02}" for i in range(1, 96) if i != 20]


def geography(run, pop):
    with gzip.open(run.files["geo"], "rt", encoding="utf-8") as f:
        features = json.load(f)["features"]
    selected = set(pop.code)
    shapes = {}
    parts = {d: [] for d in DEPS}
    excluded = []
    invalid = []
    for x in features:
        code = x["properties"]["code"]
        if code not in selected:
            excluded.append(code)
            continue
        check(code not in shapes, f"Duplicate geometry {code}")
        geom = shapely.geometry.shape(x["geometry"])
        if not geom.is_valid:
            invalid.append(code)
            geom = shapely.make_valid(geom)
        check(geom.area > 0 and geom.is_valid, "Invalid area " + code)
        shapes[code] = True
        parts[code[:2]].append(geom)
    check(
        not selected - set(shapes),
        f"Missing commune geometry: {sorted(selected - set(shapes))[:8]}",
    )
    run.audit(
        "geometry",
        "continental, population file membership",
        len(features),
        len(shapes),
        "exclude districts already covered and non-continental polygons",
    )
    run.audit(
        "geometry",
        "make_valid",
        len(invalid),
        len(invalid),
        "repair invalid polygons only; IDs in geometry_audit.json",
    )
    write(
        run.dir / "metadata" / "geometry_audit.json",
        {"excluded": excluded, "repaired": invalid},
    )
    del features
    run.event("DISSOLVE", departments=len(DEPS), crs=2154)
    trans = Transformer.from_crs(4326, 2154, always_xy=True)

    def project(xy):
        return np.column_stack(trans.transform(xy[:, 0], xy[:, 1]))

    geoms = []
    for dep in DEPS:
        # Source coordinates have a common precision. Union before reprojection.
        geom = shapely.union_all(parts[dep])
        geom = shapely.transform(geom, project)
        check(geom.is_valid and geom.area > 0, "Dissolve failed " + dep)
        geoms.append(geom)
    graph = nx.Graph()
    graph.add_nodes_from(range(len(DEPS)))
    queen = graph.copy()
    for i, poly in enumerate(geoms):
        for j in range(i):
            if not poly.intersects(geoms[j]):
                continue
            length = poly.boundary.intersection(geoms[j].boundary).length
            queen.add_edge(j, i)
            if length > 0:
                graph.add_edge(j, i, length_m=length)
    check(
        nx.is_connected(graph),
        "Disconnected department graph. No invented links permitted.",
    )
    save(
        run.dir / "processed" / "edges.csv",
        pd.DataFrame(
            [
                dict(
                    i=DEPS[i],
                    j=DEPS[j],
                    length_m=graph[i][j]["length_m"] if graph.has_edge(i, j) else 0.0,
                    rook=graph.has_edge(i, j),
                )
                for i, j in queen.edges
            ]
        ),
    )
    write(
        run.dir / "processed" / "departments_l93.json",
        dict(zip(DEPS, [shapely.geometry.mapping(g) for g in geoms])),
    )
    run.audit(
        "graph",
        "positive shared boundary",
        queen.number_of_edges(),
        graph.number_of_edges(),
        "Lambert 93; sensitivity includes point contact",
    )
    return graph, queen, geoms


def prepare(run):
    pop = pd.DataFrame(read(run.files["pop"]))
    require(pop, ["code", "departement"], "population")
    check(
        "population" in pop and not pop.code.duplicated().any(),
        "population schema or duplicate key",
    )
    pop["dep"] = pop.code.str[:2]
    retained = pop.dep.isin(DEPS)
    run.audit(
        "population",
        "continental France",
        len(pop),
        int(retained.sum()),
        f"exclude islands and overseas; missing population outside scope={pop.loc[~retained, 'population'].isna().sum()}",
    )
    pop = pop[retained].copy()
    require(pop, ["population"], "continental population")
    pop["population"] = pd.to_numeric(pop.population, errors="raise")
    check(
        (pop.population >= 0).all() and np.isfinite(pop.population).all(),
        "negative or infinite population",
    )
    check(
        (pop.departement.map(lambda d: d["code"]) == pop.dep).all(),
        "Inconsistent department IDs",
    )
    run.audit(
        "population",
        "keep zero residents for topology",
        int((pop.population == 0).sum()),
        int((pop.population == 0).sum()),
        "no imputation or added population",
    )
    g = (
        pop.groupby("dep")
        .agg(residents=("population", "sum"), communes=("code", "size"))
        .loc[DEPS]
    )
    require(g, ["residents", "communes"], "geographic support")
    check((g.residents > 0).all(), "No population in department")
    cat = pd.read_csv(run.files["cat"], sep=";", encoding="utf-8-sig", dtype=str)
    fields = [
        "code_commune",
        "id_gaspar",
        "date_debut",
        "date_publication_jo",
        "num_risque_jo",
    ]
    require(cat, fields, "GASPAR")
    cat = cat[fields].copy()
    check(cat.code_commune.str.fullmatch("[0-9A-Z]{5}").all(), "Unexpected commune ID")
    for col in ["date_debut", "date_publication_jo"]:
        cat[col] = pd.to_datetime(cat[col], errors="raise").dt.normalize()
    check(
        cat.date_debut.le(cat.date_publication_jo).all(), "Publication precedes event"
    )

    def retain(d, mask, note):
        run.audit("CatNat", "restrict", len(d), int(mask.sum()), note)
        return d.loc[mask].copy()

    cat = retain(
        cat, cat.num_risque_jo.isin(["ICB", "IRN"]), "ICB and IRN only, by stable code"
    )
    cat["dep"] = cat.code_commune.str[:2]
    cat = retain(
        cat,
        cat.dep.isin(DEPS),
        "continental department prefix; historic commune codes retained in department",
    )
    cat["year"] = cat.date_debut.dt.year
    cat = retain(cat, cat.year.between(2010, 2024), "event years 2010-2024")
    cat = retain(
        cat,
        cat.date_publication_jo.dt.year <= 2025,
        "censor at end 2025, no current-year publication in predictive covariates",
    )
    cat = cat.sort_values("date_publication_jo")
    cat = retain(
        cat,
        ~cat.duplicated(["code_commune", "date_debut"]),
        "one recognition per commune and start date; earliest publication",
    )
    check(
        set(cat.year) == set(range(2010, 2025)),
        "One or more GASPAR calendar years absent",
    )
    run.audit(
        "CatNat",
        "historic prefix mapping",
        len(cat),
        len(cat),
        f"{(~cat.code_commune.isin(pop.code)).sum()} non-current IDs aggregated by department prefix, no commune-level merge",
    )
    train = retain(
        cat,
        cat.year.le(2016) & cat.date_publication_jo.lt("2017-01-01"),
        "TRAIN only, public by 2016-12-31",
    )
    run.audit(
        "population",
        "fixed vintage",
        len(pop),
        len(pop),
        "current geography, retrospective only; residents are not contracts",
    )
    run.audit(
        "panel",
        "complete grid",
        len(cat.groupby(["year", "dep"])),
        15 * len(DEPS),
        "no qualifying record in a covered cell-year = zero administrative recognitions",
    )
    graph, queen, geoms = geography(run, pop)

    def panel(df, years):
        return (
            df.groupby(["year", "dep"])
            .size()
            .unstack(fill_value=0)
            .reindex(index=years, columns=DEPS, fill_value=0)
            .to_numpy(float)
        )

    historical = panel(cat, range(2010, 2025))
    fit = panel(train, range(2010, 2017))
    days = (
        train.groupby(["date_debut", "dep"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=DEPS, fill_value=0)
        .sort_index()
    )
    save(run.dir / "processed" / "train_events.parquet", days.reset_index())
    save(run.dir / "processed" / "nodes.csv", g.reset_index())
    save(
        run.dir / "processed" / "panel.csv",
        pd.DataFrame(historical, index=range(2010, 2025), columns=DEPS)
        .rename_axis("year")
        .reset_index(),
    )
    save(
        run.dir / "processed" / "fit_panel.csv",
        pd.DataFrame(fit, index=range(2010, 2017), columns=DEPS)
        .rename_axis("year")
        .reset_index(),
    )
    write(
        run.dir / "metadata" / "asof.json",
        dict(
            train_publication_cutoff="2016-12-31",
            outcomes_cutoff="2025-12-31",
            fit_windows=[[i, i + 1, i + 2] for i in range(2010, 2015)],
            vintage="contemporary topology and population, retrospective",
            economic_inputs="fit_panel and training event footprints only",
        ),
    )
    return SimpleNamespace(
        graph=graph,
        queen=queen,
        geoms=geoms,
        codes=DEPS,
        w=g.residents.to_numpy(float),
        den=g.communes.to_numpy(float),
        fit=fit,
        events=days.to_numpy(float),
        obs=historical,
    )


def estimates(data):
    n = data.den
    y = data.fit.sum(0)
    rate = y.sum() / n.sum() / 7
    cred = (y + 500 * rate) / (7 * n + 500)
    adj = nx.to_numpy_array(data.graph)
    lap = np.diag(adj.sum(1)) - adj

    def fun(u):
        m = 7 * n * rate * np.exp(u)
        return float((m - y * u).sum() + 2 * u @ lap @ u), m - y + 4 * lap @ u

    opt = minimize(fun, np.zeros(len(y)), jac=True, method="L-BFGS-B")
    check(opt.success, f"Poisson fit: {opt.message}")
    spatial = rate * np.exp(opt.x)
    data.rates = np.array([cred, spatial, y / (7 * n)])
    # bounded link to a proxy mean in scenario units, not an observed loss
    data.mu = 100 * (1 + 0.07 * np.tanh(np.log(spatial / rate)))
    data.high = spatial >= np.quantile(spatial, 0.8)
    data.weights = data.w / data.w.sum()
    data.zone_sign = np.where(
        np.array([p.centroid.x for p in data.geoms])
        > np.median([p.centroid.x for p in data.geoms]),
        1.0,
        -1.0,
    )
    # Raw footprints; sample complete dates, rescale to unit cellwise expectation.
    impact = data.events / data.den
    data.impact = impact / np.where(impact.mean(0) > 0, impact.mean(0), 1.0)
    data.unseen = impact.sum(0) == 0
    return data


def validate_observations(run, d):
    rng = stream(run.cfg["seed"], 101, "diag", 31)
    run.audit(
        "R2",
        "unseen training footprints",
        int(d.unseen.sum()),
        int(d.unseen.sum()),
        "zero event component if unobserved, unit multiplier for economic background",
    )
    n = 256 if run.quick else 4096
    pairs = np.array(list(d.graph.edges))
    th = np.quantile(d.fit, 0.9, axis=0)

    def co(x):
        ix = x > th
        left = ix[:, pairs[:, 0]]
        right = ix[:, pairs[:, 1]]
        den = int(left.sum() + right.sum())
        return dict(
            joint=int(2 * (left & right).sum()),
            support=den,
            coexceedance=float(2 * (left & right).sum() / den) if den else "NA",
        )

    outputs = []
    geo = []
    cal = []
    for j, model in enumerate(["R0", "R1", "R2", "R2-independent"]):
        pred = d.rates[min(j, 2)] * d.den
        if j < 2:
            sim = rng.poisson(pred, size=(n, len(pred)))
        elif j == 2:
            sim = rng.poisson(1 / 7, size=(n, len(d.events))) @ d.events
            paired = sim.copy()
        else:
            sim = np.stack([rng.permutation(col) for col in paired.T], axis=1)
            check(
                np.array_equal(np.sort(sim, axis=0), np.sort(paired, axis=0)),
                "marginal mismatch",
            )
        for period, lo, hi in [("DEV", 7, 10), ("VAL", 10, 12), ("CONF", 12, 15)]:
            x = d.obs[lo:hi]
            rate = pred / d.den
            out = dict(
                model=model,
                period=period,
                years=len(x),
                commune_years=int(d.den.sum() * len(x)),
                records=int(x.sum()),
                observed_predicted=x.sum() / len(x) / pred.sum(),
                mae_per_1000=np.abs(x - pred).sum() / len(x) / d.den.sum() * 1000,
                sim_aggregate_q95=np.quantile(sim.sum(1), 0.95),
                observed_max=x.sum(1).max(),
                **co(x),
                **{"sim_" + k: v for k, v in co(sim).items()},
            )
            for tau in [0.5, 0.9]:
                err = x - np.quantile(sim, tau, axis=0)
                out[f"pinball_{tau}"] = np.maximum(tau * err, (tau - 1) * err).mean()
            outputs.append(out)
            if period == "CONF" and j == 1:
                bins = pd.qcut(rate, 10, labels=False, duplicates="raise")
                for i, code in enumerate(d.codes):
                    geo.append(
                        dict(
                            code=code,
                            obs=x[:, i].mean(),
                            pred=pred[i],
                            error_per_1000=(x[:, i].mean() - pred[i]) * 1000 / d.den[i],
                            communes=d.den[i],
                        )
                    )
                for b in range(10):
                    mask = bins == b
                    cal.append(
                        dict(
                            decile=b + 1,
                            observed=x[:, mask].sum()
                            / len(x)
                            / d.den[mask].sum()
                            * 1000,
                            predicted=pred[mask].sum() / d.den[mask].sum() * 1000,
                        )
                    )
    for name, rows in [
        ("observed_metrics", outputs),
        ("geo_errors", geo),
        ("calibration_bins", cal),
    ]:
        save(run.metrics / (name + ".csv"), pd.DataFrame(rows))
