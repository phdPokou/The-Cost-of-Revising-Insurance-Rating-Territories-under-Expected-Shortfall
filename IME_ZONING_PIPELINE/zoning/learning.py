"""Fitted policy evaluation with a frozen continuation, batched quantile Huber."""

from time import perf_counter
import numpy as np
import torch
from torch import nn
from .core import check, score, es, stream, sha, write, read


def qloss(pred, target, kappa=0.1):
    # Exact pair sum via sorted prefix sums. No [batch,801,801] allocation.
    x = pred.double()
    y = target.detach().double().sort(1).values
    tau = (torch.arange(x.shape[1], device=x.device, dtype=x.dtype) + 0.5) / x.shape[1]
    zeros = torch.zeros_like(y[:, :1])

    # Explicit scan for CUDA keeps deterministic mode enabled even where CUDA cumsum is unsupported.
    def prefix(a):
        if not a.is_cuda:
            return torch.cat([zeros, a.cumsum(1)], 1)
        gap = 1
        while gap < a.size(1):
            a = torch.cat([a[:, :gap], a[:, gap:] + a[:, :-gap]], 1)
            gap *= 2
        return torch.cat([zeros, a], 1)

    s = prefix(y)
    ss = prefix(y * y)

    def upto(z):
        k = torch.searchsorted(y, z.contiguous())
        a = s.gather(1, k)
        b = ss.gather(1, k)
        return k * x - a, b - 2 * x * a + k * x * x, k.double()

    left, quad, mid = upto(x)
    right = left - x * y.shape[1] + s[:, -1:]
    if kappa == 0:
        return ((1 - tau) * left + tau * right).mean() / y.shape[1]
    l, ql, il = upto(x - kappa)
    r, qr, ir = upto(x + kappa)
    low = l - 0.5 * kappa * il + (quad - ql) / (2 * kappa)
    high = (
        r
        - x * y.shape[1]
        + s[:, -1:]
        - 0.5 * kappa * (y.shape[1] - ir)
        + (qr - quad) / (2 * kappa)
    )
    return ((1 - tau) * low + tau * high).mean() / y.shape[1]


def gradient_test(device):
    gen = torch.Generator().manual_seed(42)
    largest = 0.0
    for n in (7, 31):
        x = (
            torch.randn(6, n, generator=gen, dtype=torch.float64)
            .to(device)
            .requires_grad_(True)
        )
        y = torch.randn(6, n, generator=gen, dtype=torch.float64).to(device)
        tau = (torch.arange(n, dtype=torch.float64, device=device) + 0.5) / n
        for k in (0.0, 0.01, 0.1, 1.0):
            u = y[:, None] - x[:, :, None]
            loss = (
                u.abs()
                if k == 0
                else torch.where(u.abs() <= k, 0.5 * u.square() / k, u.abs() - 0.5 * k)
            )
            dense = ((tau[None, :, None] - (u < 0).double()).abs() * loss).mean()
            fast = qloss(x, y, k)
            gap = max(
                abs(float((dense - fast).detach().cpu())),
                float(
                    (torch.autograd.grad(dense, x)[0] - torch.autograd.grad(fast, x)[0])
                    .abs()
                    .max()
                    .cpu()
                ),
            )
            largest = max(largest, gap)
    check(largest < 1e-9, "quantile objective or gradient discrepancy")
    return largest


def encodings(m):
    # Invariant weighted map summaries, signal moments, previous offer and adjustment costs.
    r = m.r / m.base
    q = m.q / m.d.weights
    maps = m.catalog.maps[m.map]
    zone = np.array([np.bincount(z, m.d.weights) for z in maps], dtype=object)
    tail = (r * m.d.high) @ m.d.weights
    phi = np.column_stack(
        [
            r.min(1),
            r.max(1),
            r.std(1),
            q.min(1),
            q.max(1),
            tail,
            m.volume,
            m.high,
            m.cover,
            [len(v) / 12 for v in zone],
            [min(v) for v in zone],
            m.premium / m.annual,
            ((r - 1) * (m.d.mu - m.d.mu.mean())) @ m.d.weights,
        ]
    )
    scale = np.maximum(1e-6, phi.std(0))
    phi = (phi - phi.mean(0)) / scale
    prior = np.vstack([phi, np.zeros(phi.shape[1])])

    def encode(nodes, prev, a):
        return np.column_stack(
            [
                m.phi[nodes, a],
                phi[a],
                prior[prev],
                m.moves[prev, a],
                m.logmove[prev, a],
                m.cost[prev, a] * 1000 / m.annual,
                np.floor(np.log2(nodes + 1)) / m.s.T,
                (nodes % 2) * 2 - 1,
            ]
        ).astype("float32")

    return encode


def training_set(m, bank, encode, continuation, rng, count):
    # A replay sample of one-step transitions. Episodes are generated with exploratory actions.
    n = bank.n
    prev = np.full(n, m.init)
    idx = np.arange(n)
    X = []
    Y = []
    N = []
    done = []
    for t in range(m.s.T):
        node = bank.nodes[:, t]
        act = continuation[node, prev]
        act = np.where(rng.random(n) < 0.45, rng.integers(m.A, size=n), act)
        X.append(encode(node, prev, act))
        Y.append(
            (m.premium[act] - bank.loss[idx, t, act] - m.cost[prev, act]) / m.annual
        )
        terminal = t == m.s.T - 1
        done.append(np.full(n, terminal))
        nxt = bank.nodes[:, min(t + 1, m.s.T - 1)]
        N.append(encode(nxt, act, continuation[nxt, act]))
        prev = act
    # Shuffle once to mix periods and keep the requested number.
    order = rng.permutation(n * m.s.T)[:count]
    return [
        torch.as_tensor(np.concatenate(a)[order], device=m.device, dtype=torch.float32)
        for a in (X, Y, N, done)
    ]


@torch.inference_mode()
def induced(m, network, encode, rank):
    # Costs of inherited prices are part of the decision, network weights are frozen.
    tab = np.full((len(m.phi), m.A + 1), m.admin, int)
    root_pred = None
    for node in range(len(tab)):
        prevs = np.array([m.init]) if node == 0 else np.arange(m.A)
        for start in range(0, len(prevs), max(1, 2048 // m.A)):
            group = prevs[start : start + max(1, 2048 // m.A)]
            prev = np.repeat(group, m.A)
            actions = np.tile(np.arange(m.A), len(group))
            features = encode(np.full(len(actions), node), prev, actions)
            pred = network(torch.as_tensor(features, device=m.device))
            if not node:
                root_pred = pred.cpu().numpy()
            values = pred.mean(1)
            if rank == "tail":
                s = pred.sort(1).values
                size = s.size(1) * (1 - m.s.alpha)
                i = int(size)
                values = (
                    values + m.s.lam * (s[:, :i].sum(1) + (size - i) * s[:, i]) / size
                )
            tab[node, group] = values.view(len(group), m.A).argmax(1).cpu().numpy()
    return tab, root_pred


def trace_policy(tab, m, first=None):
    a = []
    for node in range(len(tab)):
        a.append(
            int(first)
            if not node and first is not None
            else tab[node, m.init if not node else a[(node - 1) // 2]]
        )
    return np.array(a, int)


def train(run, m, head, rank, kappa, selection, diag, variant=0):
    cfg = run.cfg
    key = f"root{m.root}_n{head}_{rank}_k{kappa}_v{variant}"
    run.event("FIT", model=key)
    start = perf_counter()
    dev = m.device
    # Pair initial weights and environmental samples between rankings of the same head.
    rng = stream(cfg["seed"], m.root, "qrfit", head, variant)
    torch.manual_seed(int(rng.integers(2**31)))
    encode = encodings(m)
    width = encode(np.array([0]), np.array([m.init]), np.array([0])).shape[1]
    net = nn.Sequential(
        nn.Linear(width, 128),
        nn.SiLU(),
        nn.Linear(128, 128),
        nn.SiLU(),
        nn.Linear(128, head),
    ).to(dev)
    import copy

    target = copy.deepcopy(net).eval()
    opt = torch.optim.AdamW(net.parameters(), lr=2e-4)
    continuation = np.full((len(m.phi), m.A + 1), m.admin, int)
    stats = []
    plans = []
    for stage in range(cfg["stages"]):
        checkpoint = run.snap / f"{key}_{stage}.pt"
        receipt = checkpoint.with_suffix(".json")
        if (
            run.resuming
            and checkpoint.is_file()
            and receipt.is_file()
            and read(receipt)["sha256"] == sha(checkpoint)
        ):
            run.event("RESTORE", model=key, stage=stage + 1)
            state = torch.load(checkpoint, map_location=dev, weights_only=True)
            net.load_state_dict(state["model"])
            opt.load_state_dict(state["optimizer"])
            continuation = state["tab"].cpu().numpy()
            rng.bit_generator.state = state["rng"]
            plans.append(trace_policy(continuation, m))
            stats.append(state["stats"])
            continue
        target.load_state_dict(net.state_dict())
        count = cfg["transitions"]
        n = (count + m.s.T - 1) // m.s.T
        bank = m.bank(run, "fit", stage + variant * 100, n)
        x, reward, nxt, done = training_set(m, bank, encode, continuation, rng, count)
        del bank
        batch = 32 if run.quick else 128
        draws = rng.integers(count, size=(cfg["updates"], batch))
        draws = torch.as_tensor(draws, device=dev)
        for step, ix in enumerate(draws):
            pred = net(x[ix])
            with torch.no_grad():
                y = reward[ix, None] + m.s.delta * (1 - done[ix, None]) * target(
                    nxt[ix]
                )
            loss = (pred - y).square().mean() if head == 1 else qloss(pred, y, kappa)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                net.parameters(), 5.0, error_if_nonfinite=True
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(key)
            opt.step()
            if (step + 1) % 250 == 0:
                target.load_state_dict(net.state_dict())
                run.event(
                    "UPDATE",
                    model=key,
                    stage=stage + 1,
                    step=step + 1,
                    loss=float(loss.detach().cpu()),
                    grad=float(norm.cpu()),
                )
        tab, predicted = induced(m, net, encode, rank)
        plan = trace_policy(tab, m)
        plans.append(plan)
        # Evaluate the imposed first action followed by the actual previous continuation.
        ref_plan = trace_policy(continuation, m, plan[0])
        ref = m.cash(ref_plan[None], diag)[0]
        atoms = predicted[plan[0]].astype(float) * m.annual
        check(np.isfinite(atoms).all(), "nonfinite quantile head")
        actual = np.quantile(ref, (np.arange(head) + 0.5) / head, method="inverted_cdf")
        # The root action comparison on DIAGNOSTIC is never used for selection.
        ref_all = m.cash(
            np.array([trace_policy(continuation, m, a) for a in range(m.A)]), diag
        )
        value = score(ref_all, m.s.alpha, m.s.lam if rank == "tail" else 0)
        row = dict(
            root=m.root,
            head=head,
            ranking=rank,
            kappa=kappa,
            variant=variant,
            stage=stage + 1,
            updates=cfg["updates"],
            transitions=count,
            last_loss=float(loss.detach().cpu()),
            gradient=float(norm.cpu()),
            crossing=float((np.diff(atoms) < 0).mean()) if head > 1 else 0.0,
            quantile_mae=float(np.mean(abs(atoms - actual))),
            mean_bias=float(atoms.mean() - ref.mean()),
            es_bias=float(es(-atoms, m.s.alpha) - es(-ref, m.s.alpha)),
            root_regret=float(value.max() - value[plan[0]]),
            seconds=perf_counter() - start,
        )
        stats.append(row)
        continuation = tab
        tmp = checkpoint.with_suffix(".part")
        torch.save(
            dict(
                model=net.state_dict(),
                optimizer=opt.state_dict(),
                tab=torch.from_numpy(tab),
                rng=rng.bit_generator.state,
                stats=row,
            ),
            tmp,
        )
        tmp.replace(checkpoint)
        write(
            receipt,
            dict(
                sha256=sha(checkpoint),
                stage=stage + 1,
                continuation=stage,
                scale=float(m.annual),
            ),
        )
        run.event(
            "FIT_STAGE",
            model=key,
            stage=stage + 1,
            updates=cfg["updates"],
            crossing=row["crossing"],
        )
    return np.array(plans), stats


def learning(run, m):
    cfg = run.cfg
    selection = m.bank(run, "qrselect", 1, cfg["select"])
    diag = m.bank(run, "diag", 77, 256 if run.quick else 2048)
    jobs = [(1, "mean", 0.1, 0)] + [
        (h, r, 0.1, 0) for h in cfg["heads"] for r in ["mean", "tail"]
    ]
    if not run.quick:
        jobs += [(201, "tail", k, 1 + i) for i, k in enumerate([0.0, 0.01, 1.0])]
    rows = []
    policies = {}
    extra = {}
    selection_rows = []
    for head, rank, kappa, v in jobs:
        pool, stats = train(run, m, head, rank, kappa, selection, diag, v)
        rows.extend(stats)
        name = "SCALAR" if head == 1 else f"QR{head}-{rank}-k{kappa}"
        extra[name] = pool
        for sel, lam in [("mean", 0.0), ("J", m.s.lam)]:
            chosen = score(m.cash(pool, selection), m.s.alpha, lam).argmax()
            policies[name + "-" + sel] = pool[chosen]
            values = score(m.cash(pool, diag), m.s.alpha, lam)
            selection_rows.append(
                dict(
                    root=m.root,
                    method=name,
                    selector=sel,
                    stage=int(chosen) + 1,
                    diag_gap=float(values.max() - values[chosen]),
                    diag_n=diag.n,
                    distinct=len(np.unique(pool, axis=0)),
                )
            )
    for head in cfg["heads"]:
        both = np.vstack([extra[f"QR{head}-{rank}-k0.1"] for rank in ["mean", "tail"]])
        policies[f"QR{head}-union-J"] = both[
            score(m.cash(both, selection), m.s.alpha, m.s.lam).argmax()
        ]
    write(run.metrics / f"selection_{m.root}.json", selection_rows)
    return policies, rows
