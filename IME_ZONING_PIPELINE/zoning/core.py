"""Run lifecycle, fail-closed input checks, split random streams and risk functionals."""

from pathlib import Path
import logging, time, threading, hashlib, json, random, importlib.metadata as md, sys, platform, os
from contextlib import contextmanager
from datetime import datetime, timezone
import numpy as np
import pandas as pd
import torch

SRC = Path(__file__).resolve().parents[1]
PHASES = dict(
    fit=1,
    search=2,
    select=3,
    val=4,
    conf=5,
    diag=6,
    bootstrap=7,
    construction=8,
    stress=9,
    qrselect=10,
    qrfit=11,
    pilot=12,
)
ROOTS = [101, 202, 303, 404, 505]
LEGACY = [
    "ime_parameters.json",
    "figure5_adverse_return_ecdf.csv",
    "figure7_dynamic_adaptation.csv",
    "v13_phase_diagram.csv",
]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def require(d, columns, where):
    missing = set(columns) - set(d)
    if missing:
        raise KeyError(f"{where}: missing columns {sorted(missing)}")
    bad = d[list(columns)].isna().sum()
    check(
        len(d) > 0 and bad.sum() == 0,
        f"{where}: empty or null {bad[bad > 0].to_dict()}",
    )


def sha(p):
    with p.open("rb") as binary:
        return hashlib.file_digest(binary, "sha256").hexdigest()


def now():
    return datetime.now(timezone.utc).isoformat()


def jsonable(x):
    if isinstance(x, Path):
        return str(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(type(x))


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def write(p, obj):
    t = p.with_suffix(p.suffix + ".tmp")
    t.write_text(
        json.dumps(
            obj,
            default=jsonable,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    t.replace(p)


def save(p, df):
    t = p.with_suffix(p.suffix + ".tmp")
    if p.suffix == ".parquet":
        df.to_parquet(t, index=False, compression="zstd")
    else:
        df.to_csv(t, index=False, encoding="utf-8", lineterminator="\n")
    t.replace(p)


def stream(seed, root, phase, *ids):
    check(root in ROOTS and phase in PHASES, "unknown stream")
    return np.random.Generator(
        np.random.PCG64DXSM(
            np.random.SeedSequence(
                seed, spawn_key=(root, PHASES[phase], *map(int, ids))
            )
        )
    )


def config(a):
    q = a.quick
    return dict(
        mode="FRANCE_CATNAT",
        diagnostic=q,
        seed=a.seed,
        roots=ROOTS[:1] if q else ROOTS,
        phases=PHASES,
        T=3,
        delta=0.97,
        alpha=0.95,
        lam=0.75,
        fee_bp=1.0,
        price_cost=0.01,
        penetration=0.5,
        elasticity=0.3,
        floor=0.98,
        high_floor=0.95,
        band=0.2,
        kmax=12,
        min_weight=0.01,
        loading=0.08,
        menu=9 if q else 24,
        prices=4 if q else 8,
        train=[2010, 2016],
        dev=[2017, 2019],
        validation=[2020, 2021],
        confirmation=[2022, 2024],
        search=64 if q else 256,
        proposals=8 if q else 80,
        shortlist=3 if q else 8,
        select=128 if q else 8192,
        val=128 if q else 16384,
        conf=256 if q else 32768,
        secondary=128 if q else 8192,
        boot=32 if q else 2000,
        heads=[201, 401, 801],
        stages=2 if q else 4,
        updates=3 if q else 1000,
        transitions=96 if q else 2000,
        eps_grid=[0, 0.3, 1.0] if q else [0, 0.1, 0.3, 0.6, 1.0],
        fee_grid=[0, 1, 16] if q else [0, 0.25, 1, 4, 16],
        device=a.device,
    )


def sources(data):
    if not data.is_dir():
        raise FileNotFoundError(f"Data root missing: {data}")
    raw = data / "raw"
    gas = raw / "gaspar_extracted"
    for p in (raw, gas):
        if not p.is_dir():
            raise FileNotFoundError(str(p))
    cat = list(gas.glob("catnat_gaspar_*.csv"))
    if not cat:
        raise FileNotFoundError(str(gas / "catnat_gaspar_*.csv"))
    check(len(cat) == 1, f"Ambiguous GASPAR vintages: {cat}")
    paths = dict(
        pop=raw / "api_geo_communes_population.json",
        geo=raw / "communes-100m.geojson.gz",
        cat=cat[0],
    )
    paths.update({name: SRC / "legacy" / name for name in LEGACY})
    for p in paths.values():
        if not p.is_file():
            raise FileNotFoundError(str(p))
        check(p.stat().st_size > 0, f"Empty file {p}")
    for sub in ("processed", "metadata"):
        if (data / sub).exists() and not (data / sub).is_dir():
            raise NotADirectoryError(str(data / sub))
    return paths


def runtime(seed, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    dev = (
        ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    )
    if dev == "cuda":
        torch.cuda.manual_seed_all(seed)
    import shapely, pyproj

    packages = {
        x.split(">=")[0]: md.version(x.split(">=")[0])
        for x in (SRC / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if x
    }
    return dict(
        utc=now(),
        python=sys.version,
        os=platform.platform(),
        packages=packages,
        seed=seed,
        device=dev,
        gpu=torch.cuda.get_device_name(0) if dev == "cuda" else "CPU",
        cuda_runtime=torch.version.cuda,
        geos=shapely.geos_version_string,
        proj=pyproj.proj_version_str,
        deterministic=True,
        tf32=False,
        threads=torch.get_num_threads(),
        gpu_free_total=torch.cuda.mem_get_info() if dev == "cuda" else [0, 0],
    )


class Run:
    def __init__(self, a):
        self.files = sources(a.data_root)
        self.data_root = a.data_root.resolve()
        self.cfg = config(a)
        self.quick = a.quick
        self.env = runtime(a.seed, a.device)
        self.device = self.env["device"]
        self.inputs = {
            k: dict(name=p.name, size=p.stat().st_size, sha256=sha(p))
            for k, p in self.files.items()
        }
        self.code = {
            p.relative_to(SRC).as_posix(): sha(p)
            for p in [
                SRC / "run_ime_zoning.py",
                SRC / "requirements.txt",
                *sorted((SRC / "zoning").glob("*.py")),
            ]
        }
        self.plan = dict(
            mirrors=["processed", "metadata"],
            data_root=str(self.data_root),
            parameters=self.cfg,
            inputs=self.inputs,
            source=self.code,
            stack=self.env["packages"],
            device=self.device,
        )
        self.resuming = bool(a.resume)
        if a.resume:
            self.dir = a.resume.resolve()
            check(
                not (self.dir / "RESULTS_FREEZE.json").exists(),
                "A frozen run cannot be modified",
            )
            check(
                read(self.dir / "plan.json") == self.plan,
                "Resume rejected: different source, inputs, stack, device or configuration",
            )
        else:
            a.out_dir.mkdir(exist_ok=True, parents=True)
            while True:
                self.dir = a.out_dir.resolve() / datetime.now().astimezone().strftime(
                    "IME_%Y%m%d_%H%M%S"
                )
                if any(
                    (self.data_root / sub / self.dir.name).exists()
                    for sub in ["processed", "metadata"]
                ):
                    time.sleep(0.4)
                    continue
                try:
                    self.dir.mkdir()
                    break
                except FileExistsError:
                    time.sleep(0.4)
        for sub in (
            "logs",
            "tables",
            "figures",
            "metrics",
            "snapshots",
            "shards",
            "metadata",
            "processed",
        ):
            (self.dir / sub).mkdir(exist_ok=True)
        self.logs = self.dir / "logs"
        self.metrics = self.dir / "metrics"
        self.snap = self.dir / "snapshots"
        if not self.resuming:
            write(self.dir / "plan.json", self.plan)
        write(self.logs / "env.json", self.env)
        self.log = logging.getLogger("ime")
        self.log.setLevel(logging.INFO)
        self.log.propagate = False
        for h in list(self.log.handlers):
            self.log.removeHandler(h)
            h.close()
        for h in (
            logging.FileHandler(self.logs / "run.log", encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ):
            h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
            self.log.addHandler(h)
        self.start = time.perf_counter()
        self.timings = []
        self.records = []
        self.lock = threading.RLock()
        self.stopping = threading.Event()
        self.last = "START"
        self.watch = threading.Thread(target=self.heartbeat, daemon=True)
        self.watch.start()
        self.event(
            "START",
            path=str(self.dir),
            seed=a.seed,
            roots=self.cfg["roots"],
            diagnostic=a.quick,
            device=self.device,
        )
        self.event(
            "SCOPE",
            study="FRANCE: GASPAR recognitions, population proxy, simulated losses. No NFIP or observed claims.",
        )

    def event(self, label, **kw):
        with self.lock:
            rec = dict(
                utc=now(),
                elapsed_s=round(time.perf_counter() - self.start, 4),
                event=label,
                **kw,
            )
            if self.device == "cuda":
                rec["peak_MiB"] = round(torch.cuda.max_memory_allocated() / 2**20, 2)
            self.log.info("%s %s", label, " ".join(f"{k}={v}" for k, v in kw.items()))
            with (self.logs / "events.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, default=jsonable, allow_nan=False) + "\n")
            if label != "HEARTBEAT":
                self.last = label + " " + " ".join(str(v) for v in kw.values())[:190]
                write(self.logs / "progress.json", rec)

    def heartbeat(self):
        while not self.stopping.wait(30):
            self.event("HEARTBEAT", last=self.last)

    def audit(self, source, action, before, after, reason):
        self.records.append(
            dict(
                source=source, action=action, before=before, after=after, reason=reason
            )
        )
        self.event("AUDIT", **self.records[-1])
        save(self.dir / "audit_inputs.csv", pd.DataFrame(self.records))

    @contextmanager
    def stage(self, eid):
        self.event("BEGIN", phase=eid)
        t = time.perf_counter()
        status = "FAILED"
        try:
            yield
            status = "PASS"
        finally:
            row = dict(phase=eid, seconds=time.perf_counter() - t, status=status)
            self.timings.append(row)
            save(self.logs / "timing.csv", pd.DataFrame(self.timings))
            self.event("STAGE", **row)

    def close(self):
        self.stopping.set()
        self.watch.join()
        for h in list(self.log.handlers):
            h.flush()
            h.close()
            self.log.removeHandler(h)

    def freeze(self):
        for k, p in self.files.items():
            check(sha(p) == self.inputs[k]["sha256"], f"Input changed: {p}")
        for name, digest in self.code.items():
            check(sha(SRC / name) == digest, "Source changed during run")
        # A byte-identical copy at the fixed study paths, indexed by run ID.
        from shutil import copyfile

        for sub in ("processed", "metadata"):
            dest = self.data_root / sub / self.dir.name
            if dest.resolve() == (self.dir / sub).resolve():
                continue
            if dest.exists() and not self.resuming:
                raise FileExistsError(str(dest))
            dest.mkdir(parents=True, exist_ok=True)
            for src in (self.dir / sub).iterdir():
                out = dest / src.name
                if not out.exists():
                    copyfile(src, out)
                check(sha(src) == sha(out), f"Mirror differs: {out}")
        self.event("END", seconds=time.perf_counter() - self.start, status="PASS")
        self.close()
        files = {
            p.relative_to(self.dir).as_posix(): sha(p)
            for p in sorted(self.dir.rglob("*"))
            if p.is_file()
        }
        write(
            self.dir / "RESULTS_FREEZE.json",
            dict(
                **self.plan,
                utc=now(),
                files=files,
                diagnostic=self.quick,
                scope="FRANCE semi-synthetic; validation of administrative recognitions only",
                self_excluded="RESULTS_FREEZE.json",
                elapsed_s=time.perf_counter() - self.start,
            ),
        )


def verify(folder):
    m = read(folder / "RESULTS_FREEZE.json")
    actual = {
        p.relative_to(folder).as_posix(): sha(p)
        for p in folder.rglob("*")
        if p.is_file() and p != folder / "RESULTS_FREEZE.json"
    }
    diff = [
        k for k in set(m["files"]) | set(actual) if actual.get(k) != m["files"].get(k)
    ]
    check(not diff, f"File integrity error: {diff[:5]}")
    return len(actual)


def es(loss, alpha=0.95, weights=None):
    x = np.asarray(loss, dtype=np.float64)
    check(
        x.ndim > 0 and x.shape[-1] > 0 and np.isfinite(x).all() and 0 < alpha < 1,
        "invalid ES support",
    )
    if weights is not None:
        w = np.asarray(weights, dtype=float)
        check(
            w.shape == x.shape
            and x.ndim == 1
            and np.all(w >= 0)
            and abs(w.sum() - 1) < 1e-12,
            "invalid probabilities",
        )
        ix = np.argsort(-x, kind="stable")
        p = w[ix] / w.sum()
        return np.dot(
            x[ix],
            np.minimum(p, np.maximum(0, (1 - alpha) - np.r_[0, np.cumsum(p[:-1])])),
        ) / (1 - alpha)
    n = x.shape[-1]
    tail = (1 - alpha) * n
    k = min(n - 1, int(tail))
    top = np.partition(-x, k, axis=-1)
    return -(top[..., :k].sum(axis=-1) + (tail - k) * top[..., k]) / tail


def score(g, alpha=0.95, lam=0.75):
    return g.mean(axis=-1) - lam * es(-g, alpha)


def audit_legacy(run):
    files = run.files
    params = read(files[LEGACY[0]])
    ret = pd.read_csv(files[LEGACY[1]], encoding="utf-8")
    d = pd.read_csv(files[LEGACY[2]], encoding="utf-8")
    sens = pd.read_csv(files[LEGACY[3]], encoding="utf-8")
    key = ["method", "seed", "trajectory_id"]
    require(ret, key + ["G0"], "legacy returns")
    require(
        d,
        key
        + [
            "discount",
            "reward",
            "K",
            "stress",
            "year",
            "c_zonal",
            "psi_z",
            "psi_p",
            "gamma_p",
            "z_delta",
            "decision_cost",
        ],
        "legacy steps",
    )
    require(sens, ["delta_J_tail_minus_qr"], "legacy preferences")
    check(
        (len(ret), len(d), len(sens)) == (4000, 40000, 45) and d.K.eq(96).all(),
        "unexpected V13 snapshot",
    )
    h = d[d.stress == "historical"].copy()
    run.audit("V13", "stress=historical", len(d), len(h), "ledger replay only")
    costs = ["psi", "cred", "price", "zone"]
    h["psi"] = 1e6 * (h.psi_z + h.psi_p)
    h["cred"] = 25000 * h.c_zonal
    h["price"] = 50000 * h.gamma_p
    h["zone"] = 150000 * h.z_delta
    check(
        (h[costs].sum(axis=1) - h.decision_cost).abs().max() < 1e-8, "V13 cost mismatch"
    )
    check(
        not ret.duplicated(key).any()
        and not h.duplicated(key + ["year"]).any()
        and h.groupby(key).size().eq(5).all(),
        "unpaired V13",
    )
    cols = costs + ["reward"]
    h[cols] = h[cols].mul(h.discount, axis=0)
    x = h.groupby(key)[cols].sum().join(ret.set_index(key).G0, how="outer")
    require(x, cols + ["G0"], "V13 join")
    check(np.max(np.abs(x.reward - x.G0)) < 1e-7, "V13 ledger mismatch")
    sel = {20000000 + s * 10000 + j for s in params["seeds"] for j in range(100)}
    coll = sel.intersection(ret.trajectory_id)
    check(len(coll) == 100, "V13 seed configuration changed")
    run.audit(
        "V13",
        "cross-stream overlap",
        1000,
        len(coll),
        "selection seed 1010 vs test seed 202; historical only",
    )
    out = []
    for c, f in [("base", 1)] + [(c, f) for c in costs for f in (0, 0.5, 2, 4)]:
        g = (x.G0 if c == "base" else x.G0 + (1 - f) * x[c]).unstack("method")
        vals = {m: float(score(g[m].to_numpy())) for m in g}
        if c == "base":
            for m, v in zip(
                ["Static Zoning", "Mean DQN", "QR Mean", "Tail-QR Zoning"],
                [7381691, 7461521, 7464121, 7359901],
            ):
                check(abs(vals[m] - v) < 1, f"legacy {m}")
        gap = vals["Tail-QR Zoning"] - vals["QR Mean"]
        if c == "price" and f == 0:
            check(abs(gap + 77947.134) < 0.01, "price replay mismatch")
        out.append(dict(term=c, factor=f, delta_J=gap, **vals))
    save(run.metrics / "E00_legacy.csv", pd.DataFrame(out))
    write(
        run.metrics / "E00_overlap.json",
        dict(
            ids=sorted(coll), negative_grid=int((sens.delta_J_tail_minus_qr < 0).sum())
        ),
    )
