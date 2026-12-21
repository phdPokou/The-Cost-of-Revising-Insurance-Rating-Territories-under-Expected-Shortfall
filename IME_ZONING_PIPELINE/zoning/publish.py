"""Static, offline rendering. Every artifact has an entry in the evidence index."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Polygon, Rectangle
from matplotlib.collections import PatchCollection
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from .core import save, write, check, sha, read, es

ink, teal, steel, ochre, brick, purple, gray = (
    "#18324B",
    "#00796F",
    "#355C91",
    "#A96012",
    "#A54424",
    "#735598",
    "#687583",
)
div = LinearSegmentedColormap.from_list("signed", [steel, "#FAFAF7", brick], 257)
style = {
    "font.size": 8.6,
    "font.family": "DejaVu Sans",
    "axes.labelcolor": ink,
    "text.color": ink,
    "axes.edgecolor": gray,
    "xtick.color": ink,
    "ytick.color": ink,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "figure.facecolor": "white",
    "pdf.fonttype": 42,
    "svg.fonttype": "path",
    "svg.hashsalt": "ime",
    "axes.linewidth": 0.65,
    "legend.frameon": False,
}


def parts(geom):
    if geom.geom_type in ["Polygon", "LineString"]:
        yield geom
    elif hasattr(geom, "geoms"):
        for piece in geom.geoms:
            yield from parts(piece)


def choropleth(ax, d, x, label, support=None, edges=None, limit=None):
    bound = limit or np.max(np.abs(x))
    norm = Normalize(-bound, bound) if bound else Normalize(-1, 1)
    patches = []
    colors = []
    hatch = []
    for i, geom in enumerate(d.geoms):
        for g in parts(geom.simplify(550)):
            if g.geom_type != "Polygon":
                continue
            p = Polygon(np.asarray(g.exterior.coords))
            patches.append(p)
            colors.append(x[i])
            if support is not None and support[i]:
                hatch.append(p)
    col = PatchCollection(patches, cmap=div, norm=norm, edgecolor=gray, linewidth=0.32)
    col.set_array(np.array(colors))
    ax.add_collection(col)
    if hatch:
        ax.add_collection(
            PatchCollection(
                hatch, facecolor="none", edgecolor=gray, hatch="///", linewidth=0.2
            )
        )
    if edges is not None:
        for e in edges.itertuples():
            if not e.change:
                continue
            line = d.geoms[e.i].boundary.intersection(d.geoms[e.j].boundary)
            for g in parts(line):
                if g.geom_type == "LineString":
                    ax.plot(
                        *g.simplify(400).xy,
                        color=ink if e.change > 0 else ochre,
                        ls="-" if e.change > 0 else "--",
                        lw=1.35,
                    )
    ax.autoscale()
    ax.set_aspect("equal")
    ax.set_axis_off()
    bar = ax.figure.colorbar(
        col, ax=ax, orientation="horizontal", pad=0.03, shrink=0.89, aspect=26
    )
    bar.set_label(label)
    if not bound:
        bar.ax.set_visible(False)
        ax.text(
            0.5, -0.05, label + " = 0 throughout", transform=ax.transAxes, ha="center"
        )


def figures(run, d, get, register):
    def export(fig, key, sources, caption):
        try:
            if run.quick:
                fig.text(
                    0.99, -0.025, "DIAGNOSTIC", ha="right", color=brick, fontsize=8
                )
            for ext in ["pdf", "png", "svg"]:
                meta = (
                    {"CreationDate": None, "ModDate": None}
                    if ext == "pdf"
                    else {"Date": None}
                    if ext == "svg"
                    else {}
                )
                fig.savefig(
                    run.dir / "figures" / f"{key}.{ext}",
                    dpi=300,
                    bbox_inches="tight",
                    pad_inches=0.07,
                    metadata=meta,
                )
            register(key, sources, caption, "figures", ["pdf", "png", "svg"])
        finally:
            plt.close(fig)

    x = get("geo_errors")
    b = get("calibration_bins")
    check(x.code.astype(str).str.zfill(2).tolist() == list(d.codes), "geographic order")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(6.92, 3.2), layout="constrained")
    choropleth(
        ax,
        d,
        x.error_per_1000.to_numpy(),
        "Observed − predicted per 1,000",
        x.communes.to_numpy() < 200,
    )
    lim = b[["observed", "predicted"]].to_numpy().max() * 1.08
    bx.plot([0, lim], [0, lim], ls="--", color=gray, lw=1)
    bx.plot(b.predicted, b.observed, color=steel, lw=0.8)
    bx.scatter(
        b.predicted,
        b.observed,
        c=b.decile,
        cmap="viridis",
        s=40,
        edgecolor="white",
        linewidth=0.5,
        zorder=3,
    )
    bx.set(
        xlim=(0, lim),
        ylim=(0, lim),
        xlabel="Predicted / 1,000 commune-yr",
        ylabel="Observed / 1,000 commune-yr",
    )
    bx.grid(alpha=0.22)
    bx.set_box_aspect(1)
    export(
        fig,
        "F2_risk_validation",
        "geo_errors calibration_bins",
        "R1 administrative recognitions, 2022–24. Hatching indicates fewer than 200 communes. Connected dots follow predicted-rate deciles, from dark to light. Dashed line denotes calibration.",
    )
    z = get("exact_cost_curve")
    fig, axes = plt.subplots(
        1, 3, figsize=(6.95, 2.52), sharey=True, layout="constrained"
    )
    for ax, case in zip(axes, ["mobile", "stable", "rerank"]):
        f = z[
            (z.family == "path3-" + case) & (z.alpha == 0.95) & (z.cost <= 2)
        ].sort_values("cost")
        ax.axhline(0, c=gray, lw=0.7)
        ax.fill_between(
            f.cost.to_numpy(),
            f.lower.to_numpy(),
            f.upper.to_numpy(),
            color=steel,
            alpha=0.19,
        )
        ax.plot(f.cost, f.gain, "o-", c=teal, ms=3, lw=1.4)
        ax.set(xlabel="Map fee (tree units)", xticks=[0, 0.5, 1, 1.5, 2])
        ax.text(0.03, 0.94, case.capitalize(), transform=ax.transAxes, va="top")
        ax.margins(y=0.18)
        if case == "mobile":
            ax.axvline(1.125, color=ochre, ls=":", lw=1)
            ax.text(1.17, 0.54, "9/8", color=ochre)
    axes[0].set_ylabel("Revision gain (tree units)")
    export(
        fig,
        "F3_revision_value",
        "exact_cost_curve",
        "Three-cell path at 95%. Dots show exact gains up to cost 2. Shading gives dual bounds, coincident when tight. The vertical line marks the rational threshold.",
    )
    g = get("oracle_gaps")
    g = g[(g.alpha == 0.95) & g.cost.isin([0, 1, 1.125, 1.25, 8])]
    g = g.groupby("family")[["menu_gap", "generation_gap", "selection_gap"]].mean()
    fig, ax = plt.subplots(figsize=(6.95, 4.6), layout="constrained")
    pos = np.arange(len(g))
    left = np.zeros(len(g))
    for key, c, h in zip(g, [steel, ochre, purple], ["", "///", "..."]):
        ax.barh(
            pos,
            g[key],
            left=left,
            color=c,
            edgecolor="white",
            lw=0.25,
            hatch=h,
            label=key.split("_")[0].capitalize(),
        )
        left += g[key].to_numpy()
    ax.set_yticks(
        pos, labels=[s.replace("heterogeneous", "hetero.") for s in g.index], fontsize=8
    )
    ax.set_xlabel("Mean regret (tree units)")
    ax.xaxis.grid(alpha=0.2)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=3)
    export(
        fig,
        "F4_search_losses",
        "oracle_gaps",
        "Regret at 95%, averaged over costs 0, 1, 9/8, 5/4 and 8. Empty bars record zero losses up to arithmetic precision.",
    )
    cells = get("cell_effects")
    edges = get("boundaries")
    cells = cells[cells.root == 101].copy()
    edges = edges[edges.root == 101]
    cells["decile"] = pd.qcut(cells.risk, 10, labels=False) + 1
    fig = plt.figure(figsize=(6.95, 4.7), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[2.5, 1])
    limit = np.max(np.abs(cells[["price_pct", "volume_pct"]].to_numpy()))
    for j, (k, title) in enumerate(
        [
            ("price_pct", "Price change (%)"),
            ("volume_pct", "Retained volume change (%)"),
        ]
    ):
        ax = fig.add_subplot(grid[0, j])
        choropleth(ax, d, cells[k].to_numpy(), title, edges=edges, limit=limit)
    ax = fig.add_subplot(grid[1, :])
    means = cells.groupby("decile")[["price_pct", "volume_pct"]].mean()
    ax.axhline(0, c=gray, lw=0.6)
    ax.plot(
        means.index, means.price_pct, "s--", color=steel, mfc="white", label="Price"
    )
    ax.plot(means.index, means.volume_pct, "o-", color=teal, ms=3.8, label="Volume")
    ax.set(xticks=range(1, 11), xlabel="Training risk decile", ylabel="Change (%)")
    handles, labels = ax.get_legend_handles_labels()
    handles.extend([Line2D([], [], c=ink), Line2D([], [], c=ochre, ls="--")])
    ax.legend(
        handles,
        labels + ["Added", "Removed"],
        bbox_to_anchor=(1, 1.1),
        loc="upper left",
        fontsize=8,
    )
    export(
        fig,
        "F5_retained_exposure",
        "cell_effects boundaries",
        "Mobile relative to fixed, root 101, last period after two negative signals. Solid and dashed boundaries denote additions and removals. Deciles average departmental percentage changes without weights.",
    )
    s = get("seed_scores")
    fig, ax = plt.subplots(figsize=(6.95, 3.26), layout="constrained")
    ax.axvline(0, color=gray, lw=0.65)
    ax.axhline(0, color=gray, lw=0.65)
    for i, (name, grp) in enumerate(s.groupby("method", sort=False)):
        color, marker = {
            "DIRECT-D": (teal, "o"),
            "DIRECT-F": (steel, "s"),
            "ANNUAL": (ochre, "^"),
        }.get(
            name,
            (
                [gray, brick, purple, steel, ink][i % 5],
                ["P", "v", "x", "D", "+", "*"][i % 6],
            ),
        )
        ax.plot(
            grp.delta_mean_bp,
            grp.minus_delta_es_bp,
            ls="none",
            marker=marker,
            ms=8.5 if name == "DIRECT-F" else 5.2,
            color=color,
            mfc=color if name == "DIRECT-D" else "none",
            label=name,
        )
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    ax.plot(
        xlim, -np.array(xlim) / 0.75, ls="--", color=ink, lw=0.9, label="Equal score"
    )
    ax.set(
        xlim=xlim, ylim=ylim, xlabel="Mean profit gain (bp)", ylabel="ES reduction (bp)"
    )
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5), fontsize=8)
    export(
        fig,
        "F6_paired_outcomes",
        "seed_scores",
        "Paired simulated differences from DIRECT-F in cumulative reference premium basis points. One marker per root and method. Identical coordinates overlap. The dashed line has slope −1/0.75.",
    )
    t = get("stress_cells")
    t = t[t["mode"] == "refit"]
    agg = (
        t.groupby(["independent", "eps", "fee"])
        .agg(
            value=("delta_J_bp", "mean"),
            half=("mc_se", lambda x: 1.96 * np.linalg.norm(x) / len(x)),
        )
        .reset_index()
    )
    fig, axes = plt.subplots(1, 2, figsize=(6.95, 3.56), layout="constrained")
    limit = agg.value.abs().max()
    for independent, ax in zip([False, True], axes):
        x = agg[agg.independent == independent]
        v = x.pivot(index="fee", columns="eps", values="value")
        h = x.pivot(index="fee", columns="eps", values="half")
        im = ax.imshow(
            v, origin="lower", cmap=div, vmin=-limit if limit else -1, vmax=limit or 1
        )
        for (i, j), val in np.ndenumerate(v.to_numpy()):
            if h.iloc[i, j] > 0.5:
                ax.add_patch(
                    Rectangle(
                        (j - 0.5, i - 0.5),
                        1,
                        1,
                        facecolor="none",
                        edgecolor="#68758366",
                        hatch="///",
                        linewidth=0,
                    )
                )
            label = (
                "×"
                if not np.isfinite(val)
                else ("0" if abs(val) < 0.05 else f"{val:+.1f}")
            )
            ax.text(
                j,
                i,
                label,
                ha="center",
                va="center",
                color="white" if abs(val) > 0.71 * limit else ink,
                fontsize=8,
            )
        ax.set_xticks(np.arange(len(v.columns) + 1) - 0.5, minor=True)
        ax.set_yticks(np.arange(len(v)) + 0.5, minor=True)
        ax.grid(which="minor", color=gray, lw=0.4, alpha=0.5)
        ax.tick_params(which="minor", length=0)
        ax.set_xticks(range(len(v.columns)), [f"{k:g}" for k in v.columns])
        ax.set_yticks(range(len(v)), [f"{k:g}" for k in v.index])
        ax.set_xlabel("Elasticity magnitude")
        ax.set_ylabel("Map fee (annual bp)")
        ax.text(
            0.5,
            1.04,
            "Permuted" if independent else "Shared events",
            ha="center",
            transform=ax.transAxes,
        )
    bar = fig.colorbar(
        im, ax=axes, orientation="horizontal", shrink=0.68, aspect=36, pad=0.03
    )
    if not limit:
        bar.ax.set_visible(False)
        fig.text(0.5, 0.025, "Score gain = 0 bp in all cells", ha="center")
    bar.set_label("Score gain (cumulative bp)")
    export(
        fig,
        "F7_participation_cost",
        "stress_cells",
        "Refitted mobile minus fixed. Hatching denotes a linearized conditional Monte Carlo half-width above 0.5 bp. Crosses denote unavailable cells. Values are rounded to 0.1 bp. No interpolation.",
    )


def tex_escape(x):
    if isinstance(x, str):
        return x.replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")
    if isinstance(x, (int, np.integer)):
        return str(x)
    check(np.isfinite(x), "undefined table value")
    return f"{x:.3f}" if abs(x) >= 0.0005 else "0.000"


def tables(run, get, register):
    def table(key, df, headers, sources, title, note, split=None):
        check(len(df) > 0 and not df.isna().any().any(), f"invalid table {key}")
        base = run.dir / "tables" / key
        save(base.with_suffix(".csv"), df)
        label = key.split("_", 1)[1].replace("_", "-")
        title = ("Diagnostic only. " if run.quick else "") + title
        lines = [
            r"\begin{table*}[tbp]",
            r"\centering",
            r"\caption{" + title + "}",
            r"\label{tab:" + label + "}",
            r"\small\setlength{\tabcolsep}{4pt}",
            r"\begin{lrbox}{\imebox}",
            r"\begin{tabular}{@{}l" + "r" * (len(headers) - 1) + "@{}}",
            r"\toprule",
            " & ".join(headers) + r" \\",
            r"\midrule",
        ]
        check(len(headers) == df.shape[1], "column mismatch")
        for i, row in enumerate(df.itertuples(index=False, name=None)):
            if split and i in split:
                lines.extend(
                    [
                        r"\midrule" if i else r"\addlinespace",
                        r"\multicolumn{"
                        + str(len(headers))
                        + "}{l}{"
                        + split[i]
                        + r"} \\",
                    ]
                )
            lines.append(" & ".join(map(tex_escape, row)) + r" \\")
        lines.extend(
            [
                r"\bottomrule",
                r"\end{tabular}",
                r"\end{lrbox}",
                r"\ifdim\wd\imebox>\linewidth\resizebox{\linewidth}{!}{\usebox{\imebox}}\else\usebox{\imebox}\fi",
                r"\par\smallskip",
                r"\begin{minipage}{0.96\linewidth}\footnotesize",
                note,
                r"\end{minipage}",
                r"\end{table*}",
            ]
        )
        lines.insert(0, r"\ifdefined\imebox\else\newsavebox{\imebox}\fi")
        base.with_suffix(".tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
        register(key, sources, title + " " + note, "tables", ["csv", "tex"])

    x = get("observed_metrics")
    x = x.loc[
        x.period == "CONF",
        [
            "model",
            "commune_years",
            "records",
            "observed_predicted",
            "mae_per_1000",
            "coexceedance",
            "sim_coexceedance",
            "pinball_0.9",
        ],
    ]
    table(
        "T2_prediction",
        x,
        ["Model", "Commune-yr", "Records", "O/P", "MAE", "Joint", "Sim.", "QL90"],
        "observed_metrics",
        "Administrative validation in continental France, 2022--2024.",
        "O/P is the observed to predicted ratio. MAE is per 1,000 commune-years. Joint and Sim. are observed and simulated conditional neighbour exceedance frequencies. QL90 is mean pinball loss per department-year in counts.",
    )
    z = get("exact_cost_curve").merge(
        get("oracle_gaps"),
        on=["family", "cost", "alpha"],
        validate="one_to_one",
        suffixes=("", "_other"),
    )
    x = z[(z.alpha == 0.95) & (z.cost == 0)].copy()
    x = x[
        [
            "family",
            "plans",
            "fixed",
            "dynamic",
            "threshold",
            "width",
            "menu_gap",
            "regret",
        ]
    ]
    table(
        "T3_exact_results",
        x,
        ["Tree", "Plans", r"$V_F$", r"$V_D$", r"$c^\star$", "Width", "Menu", "Regret"],
        "exact_cost_curve oracle_gaps",
        "Exhaustive solutions at zero revision cost and 95\\% ES.",
        "Values are in tree units. Width is the gap between the gain bounds. Menu measures the first component of total search regret. All rows were solved by enumeration and checked by dynamic programming.",
    )
    x = get("ledger_summary").merge(
        get("coverage_summary"), on=["method", "root"], validate="one_to_one"
    )
    x = (
        x.groupby("method")
        .mean(numeric_only=True)
        .reset_index()[
            [
                "method",
                "premium",
                "loss",
                "price_cost",
                "map_cost",
                "net",
                "volume",
                "high",
                "coverage",
                "revisions",
            ]
        ]
    )
    table(
        "T4_accounts",
        x,
        [
            "Procedure",
            "Prem.",
            "Loss",
            "Price",
            "Map",
            "Net",
            "Vol.",
            "High",
            "Cover",
            "Moves",
        ],
        "ledger_summary coverage_summary",
        "Discounted simulated flows and retained exposures.",
        "Flows use scenario units per unit of reference exposure. Price and Map are adjustment costs. Volume, upper-risk volume and covered expected loss are annual ratios to their own references. Moves count revisions after inception.",
    )
    s = get("seed_scores")
    x = (
        s.groupby("method", as_index=False)[["mean", "ES", "J"]]
        .mean()
        .merge(get("paired_uncertainty"), on="method", validate="one_to_one")
    )
    x = x[
        [
            "method",
            "mean",
            "ES",
            "J",
            "estimate",
            "mc_halfwidth",
            "minimum",
            "maximum",
            "roots",
        ]
    ]
    table(
        "T5_policy_results",
        x,
        [
            "Procedure",
            "Mean",
            "ES",
            r"$J$",
            r"$\Delta J$",
            "Half-width",
            "Min",
            "Max",
            "Runs",
        ],
        "seed_scores paired_uncertainty",
        "Paired simulated performance of frozen policies.",
        "The first three measures use discounted scenario units. Differences from DIRECT-F and their range are in cumulative basis points. Half-width is half the span of a conditional 95\\% paired percentile interval. The unit of replication is a fitted policy.",
    )
    stress = get("stress_cells")
    sens = get("sensitivity")
    q = get("qr_diagnostics")
    qs = get("qr_scores")
    num = get("numerical")
    timing = pd.read_csv(run.logs / "timing.csv", encoding="utf-8").set_index("phase")
    rows = []

    def add(name, y, stage, sec=None):
        failed = int((y.status != "OK").sum()) if "status" in y else 0
        rows.append(
            dict(
                scenario=name,
                rows=len(y),
                gain_bp=y.delta_J_bp.mean(),
                minimum=y.delta_J_bp.min(),
                maximum=y.delta_J_bp.max(),
                seconds=timing.loc[stage, "seconds"] if sec is None else sec,
                failure_rate=failed / len(y),
            )
        )

    for indep in [False, True]:
        for mode in ["frozen", "refit"]:
            add(
                ("Permuted " if indep else "Shared ") + mode,
                stress[(stress.independent == indep) & (stress["mode"] == mode)],
                "E06",
            )
    for key in ["freq_1.25", "signal_0.5", "charge_0.98"]:
        add(key, sens[(sens.scenario == key) & (sens["mode"] == "refit")], "E07")
    split = len(rows)
    for h in run.cfg["heads"]:
        label = f"QR{h}-tail-k0.1-J"
        stats = q[(q["head"] == h) & (q.ranking == "tail") & (q.kappa == 0.1)]
        add(
            f"QR {h}",
            qs[qs.method == label],
            "E08",
            stats.groupby("root").seconds.max().sum(),
        )
    for k in ["base", "budget2", "menu2_budget2"]:
        add(k, num[(num.variant == k) & (num.paths == num.paths.max())], "E09")
    table(
        "T6_sensitivity_compute",
        pd.DataFrame(rows),
        ["Scenario", "Rows", "Gain", "Min", "Max", "Time (s)", "Failure"],
        "stress_cells sensitivity qr_diagnostics qr_scores numerical logs/timing",
        "Scenario sensitivity and numerical diagnostics.",
        "Gain and range use cumulative basis points. Grid rows pool cells and roots. QR uses tail ranking and score selection against DIRECT-F. Time is elapsed per entire experiment, repeated by panel row, except QR training totals by resolution. Failure is the fraction of failed rows in a completed run. Fatal errors prevent freezing.",
        {0: "A. Economic assumptions", split: "B. Numerical comparisons"},
    )


def reconcile(run):
    scores = pd.read_csv(run.metrics / "seed_scores.csv", encoding="utf-8")
    n = read(run.snap / "before_conf.json")["paths"]
    for row in scores.itertuples():
        values = []
        for i, start in enumerate(range(0, n, 8192)):
            x = pd.read_parquet(
                run.dir / "shards" / f"{row.root}_{row.method}_{i}.parquet"
            )
            check(
                len(x) == min(n - start, 8192) * run.cfg["T"]
                and not x.duplicated(["period", "path"]).any(),
                "ledger keys",
            )
            x["net"] = (
                x.premium - x.loss - x.price_cost - x.map_cost - x.penalty
            ) * x.discount
            y = x.groupby("path").net.sum()
            check(
                np.array_equal(y.index, np.arange(start, start + len(y))),
                "ledger path coverage",
            )
            values.extend(y.to_numpy())
        a = np.array(values)
        e = es(-a)
        check(
            np.allclose(
                [a.mean(), e, a.mean() - 0.75 * e],
                [row.mean, row.ES, row.J],
                rtol=0,
                atol=1e-8,
            ),
            "shard mismatch",
        )
        check(
            abs(row.delta_J_bp - row.delta_mean_bp - 0.75 * row.minus_delta_es_bp)
            < 1e-8,
            "contrast mismatch",
        )


def publish(run, d):
    def get(k):
        return pd.read_csv(run.metrics / (k + ".csv"), encoding="utf-8")

    evidence = []

    def register(key, sources, caption, folder, exts):
        info = dict(
            id=key,
            description=caption,
            sources=sources,
            roots=run.cfg["roots"],
            diagnostic=run.quick,
        )
        evidence.append(info)
        outputs = {ext: sha(run.dir / folder / f"{key}.{ext}") for ext in exts}
        write(run.dir / "metadata" / (key + ".json"), dict(**info, sha256=outputs))
        run.event("EXPORT", item=key)

    reconcile(run)
    with matplotlib.rc_context(style):
        figures(run, d, get, register)
    tables(run, get, register)
    check(len(evidence) == 11, "missing reports")
    save(run.dir / "metadata" / "claim_evidence.csv", pd.DataFrame(evidence))
