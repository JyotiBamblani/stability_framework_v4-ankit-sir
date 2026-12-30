"""EA-Guard experiment suite. Keep ea_guard.py in the same folder.
  python ea_guard_q1.py --dataset synthetic --rounds 10 --seeds 2        (code check)
  python ea_guard_q1.py --dataset ciciot  --path CSV_FOLDER --suite full
  python ea_guard_q1.py --dataset edgeiiot --path DNN-EdgeIIoT-dataset.csv --suite full
  python ea_guard_q1.py --dataset fashion --path FOLDER_WITH_4_GZ_FILES --suite full
"""
import argparse, gzip, itertools, os, time
import numpy as np, pandas as pd, torch, torch.nn as nn
from torch.nn.utils import parameters_to_vector as to_vec
import ea_guard as base
from ea_guard import local_update, loss_of

METHODS = ["fedavg", "median", "trimmed", "multikrum", "fltrust", "naive",
           "eaguard", "no_random", "no_history", "no_penalty", "full_check",
           "v2", "v2_no_screen", "v2_no_consist"]
cos = nn.functional.cosine_similarity

# ---------- data: returns X, y, number of pre-split test rows (0 = none) ----------
def load(a):
    if a.dataset == "synthetic": return (*base.synthetic(0), 0)
    if a.dataset == "ciciot": return (*base.load_ciciot(a.path, a.per_file, 0), 0)
    if a.dataset == "edgeiiot":
        d = pd.read_csv(a.path, low_memory=False).drop_duplicates()
        d = d.groupby("Attack_type", group_keys=False).sample(frac=min(1, a.max_rows / len(d)), random_state=0)
        y = d["Attack_type"].astype(str)
        names = ["Normal"] + sorted(set(y) - {"Normal"})
        leak = ["Attack_type", "Attack_label", "frame.time", "ip.src_host", "ip.dst_host",
                "arp.src.proto_ipv4", "arp.dst.proto_ipv4", "tcp.options", "tcp.payload",
                "tcp.srcport", "tcp.dstport", "udp.port", "http.file_data",
                "http.request.full_uri", "icmp.transmit_timestamp", "mqtt.msg"]
        X = d.drop(columns=leak, errors="ignore").apply(pd.to_numeric, errors="coerce")
        X = X.replace([np.inf, -np.inf], np.nan).fillna(0).to_numpy(np.float32)
        return X, y.map({n: i for i, n in enumerate(names)}).to_numpy(), 0
    def idx(name, offset):
        with gzip.open(os.path.join(a.path, name)) as f:
            return np.frombuffer(f.read(), np.uint8, offset=offset)
    X = [idx(s + "-images-idx3-ubyte.gz", 16).reshape(-1, 784) for s in ("train", "t10k")]
    y = [idx(s + "-labels-idx1-ubyte.gz", 8) for s in ("train", "t10k")]
    return np.concatenate(X).astype(np.float32), np.concatenate(y).astype(np.int64), len(y[1])

def prepare(a, raw, seed, alpha):
    X, y, n_test = raw
    r = np.random.default_rng(seed)
    if n_test:  # keep the official test set
        pool, te = r.permutation(len(y) - n_test), np.arange(len(y) - n_test, len(y))
    else:
        idx = r.permutation(len(y)); cut = int(0.8 * len(y)); pool, te = idx[:cut], idx[cut:]
    nv = len(pool) // 10
    root, val, tr = pool[:200], pool[200:200 + nv], pool[200 + nv:]
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
    Z = torch.from_numpy(np.clip((X - mu) / sd, -10, 10).astype(np.float32))
    t = torch.from_numpy(np.asarray(y)).long()
    parts = base.dirichlet_split(y[tr], a.clients, alpha, r)
    return dict(tr=(Z[tr], t[tr]), val=(Z[val], t[val]), te=(Z[te], t[te]),
                root=(Z[root], t[root]), parts=parts, C=int(y.max()) + 1)

# ---------- robust aggregation baselines ----------
def aggregate(method, U, sizes, f, root_u):
    if method == "median": return U.median(0).values
    if method == "trimmed": return U.sort(0).values[f:len(U) - f].mean(0)
    if method == "multikrum":
        near = max(len(U) - f - 2, 1)
        score = (torch.cdist(U, U) ** 2).sort(1).values[:, 1:near + 1].sum(1)
        return U[score.argsort()[:len(U) - f]].mean(0)
    if method == "fltrust":
        trust = cos(U, root_u[None], dim=1).clamp(min=0)
        scaled = U * (root_u.norm() / (U.norm(dim=1) + 1e-9))[:, None]
        return (trust[:, None] * scaled).sum(0) / (trust.sum() + 1e-9)
    wt = torch.tensor(sizes / sizes.sum(), dtype=torch.float32)
    return (wt[:, None] * U).sum(0)

# ---------- attacker that knows the defense ----------
def adaptive(net, w, honest, poisoned, bad_ids, D, a):
    B = torch.stack([honest[k] for k in bad_ids])   # only the colluders' own knowledge
    ref = B.median(0).values
    limit = 1.2 * (1 - cos(B, ref[None], dim=1)).max().item()
    X, y = D["tr"]
    out = {}
    for k in bad_ids:
        i = D["parts"][k][:256]
        ok_loss = loss_of(net, w + ref, X[i], y[i]) + a.threshold
        for lam in [3, 2, 1.5, 1, 0.7, 0.4, 0.2]:   # strongest update that looks safe
            u = honest[k] + lam * (poisoned[k] - honest[k])
            if 1 - cos(u, ref, dim=0).item() <= limit and loss_of(net, w + u, X[i], y[i]) <= ok_loss:
                break
        out[k] = u
    return out

def run(method, a, D, attack, frac, seed, split="te"):
    torch.manual_seed(seed); r = np.random.default_rng(seed)
    X, y = D["tr"]; parts, C, N = D["parts"], D["C"], a.clients
    ids = a.dataset != "fashion"                    # class 0 is benign traffic
    bad = np.zeros(N, bool); bad[r.choice(N, int(frac * N), replace=False)] = True
    bad_ids = np.where(bad)[0]
    battery = r.uniform(0.15, 1.0, N)
    speed = r.choice([1.0, 2.0], N)                 # two device types, different J per check
    history, low_claims = np.zeros(N), np.zeros(N)
    net = nn.Sequential(nn.Linear(X.shape[1], 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, C))
    w = to_vec(net.parameters()).detach().clone()
    sizes = np.array([len(p) for p in parts], float)
    energy, tp, fp, nb, ng = 0.0, 0, 0, 0, 0
    prev, doubt = battery.copy(), np.zeros(N)

    for _ in range(a.rounds):
        honest = [local_update(net, w, X[p], y[p]) for p in parts]
        U = [u.clone() for u in honest]
        if len(bad_ids):
            poisoned = {}
            for k in bad_ids:
                yk = y[parts[k]]
                if attack == "signflip": poisoned[k] = -3.0 * honest[k]; continue
                flip = torch.zeros_like(yk) if ids else (yk + 1) % C
                poisoned[k] = local_update(net, w, X[parts[k]], flip)
            if attack in ("adaptive", "stealth"): poisoned = adaptive(net, w, honest, poisoned, bad_ids, D, a)
            for k in bad_ids: U[k] = poisoned[k]
        U = torch.stack(U)
        claim = battery.copy()
        if attack != "none":                        # adaptive attacker lies only sometimes
            liars = bad & (r.random(N) < (0.5 if attack == "adaptive" else 1.0))
            claim[liars] = 0.15
        low = claim < 0.2; low_claims += low
        # claim consistency: a big battery rise is rare (charging); repeated rises are suspicious
        doubt = 0.8 * doubt + 0.2 * (claim - prev > 0.15); prev = claim.copy()

        if method in ("fedavg", "median", "trimmed", "multikrum", "fltrust"):
            root_u = local_update(net, w, *D["root"]) if method == "fltrust" else None
            w = w + aggregate(method, U, sizes, int(frac * N) or 1, root_u)
        else:
            v2 = method.startswith("v2")
            rejected = np.zeros(N, bool)
            if v2 and method != "v2_no_screen":   # stage 1: free server-side screen
                med = U.median(0).values
                rejected = cos(U, med[None], dim=1).numpy() < 0
                norms = U.norm(dim=1)
                U = U * (norms.median() / (norms + 1e-9)).clamp(max=1)[:, None]
            ref = U[torch.from_numpy(~rejected)].median(0).values if (~rejected).any() else U.median(0).values
            dist = (1 - cos(U, ref[None], dim=1)).numpy()
            hist = 0 if method == "no_history" else history
            score = 0.6 * dist / (dist.max() + 1e-9) + 0.4 * hist
            if v2 and method != "v2_no_consist": score = score + doubt
            cost = 3 * a.check_joules * speed + a.reply_joules
            order = list(np.argsort(-score / cost))  # most suspicion per joule first
            if method == "naive": order = [k for k in order if not low[k]]
            order = [k for k in order if not rejected[k]]
            audit, spent = [], 0.0
            for k in order:
                if method == "full_check" or spent + cost[k] <= a.budget_joules:
                    audit.append(k); spent += cost[k]
            if v2 or method in ("eaguard", "no_history", "no_penalty"):   # random audits
                rest = [k for k in range(N) if k not in audit and not rejected[k]]
                audit += list(r.choice(rest, min(a.random_audits, len(rest)), replace=False))
            flagged = np.zeros(N, bool)
            for k in audit:
                pool = [j for j in range(N) if j != k and not low[j]]
                if len(pool) < 3: pool = [j for j in range(N) if j != k]
                votes = []
                for j in r.choice(pool, 3, replace=False):
                    i = parts[j][:256]
                    g = loss_of(net, w + U[k], X[i], y[i]) - loss_of(net, w + ref, X[i], y[i])
                    if bad[j] and attack != "none": g = -1.0 if bad[k] else 1.0   # lying verifier
                    votes.append(g); energy += a.check_joules * speed[j]
                energy += a.reply_joules
                flagged[k] = np.median(votes) > a.threshold
                history[k] = 0.7 * history[k] + 0.3 * flagged[k]
            weight = sizes.copy(); weight[flagged | rejected] = 0
            if v2 or method in ("eaguard", "no_random", "no_history"):    # low-claim penalty
                weight[low & (history > 0.2) & (low_claims > 2)] *= 0.2
            if weight.sum() > 0: w = w + aggregate("fedavg", U, weight, 0, None)
            caught = flagged | rejected
            tp += (caught & bad).sum(); fp += (caught & ~bad).sum()
            nb += bad.sum(); ng += (~bad).sum()
        battery = np.clip(battery - 0.005, 0.05, 1)
        charged = r.random(N) < 0.03                 # honest devices also recharge
        battery[charged] = np.minimum(battery[charged] + 0.4, 1)

    Xe, ye = D[split]
    base.from_vec(w.clone(), net.parameters())
    with torch.no_grad(): pred = net(Xe).argmax(1)
    f1 = [2 * ((pred == c) & (ye == c)).sum().item() / max((pred == c).sum().item() + (ye == c).sum().item(), 1)
          for c in ye.unique()]
    asr = (pred[ye > 0] == 0).float().mean().item() if ids else np.nan
    return dict(acc=(pred == ye).float().mean().item(), f1=float(np.mean(f1)), attack_as_benign=asr,
                tpr=tp / nb if nb else np.nan, fpr=fp / ng if ng else np.nan, energy_J=energy)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["synthetic", "ciciot", "edgeiiot", "fashion"], required=True)
    p.add_argument("--path"); p.add_argument("--suite", choices=["quick", "full"], default="quick")
    p.add_argument("--tune", action="store_true", help="pick threshold on validation data")
    p.add_argument("--watts", type=float, help="measured device power: time one check and report joules")
    for n, t, v in [("clients", int, 20), ("rounds", int, 30), ("seeds", int, 5), ("per_file", int, 3000),
                    ("max_rows", int, 200000), ("threshold", float, 0.05), ("budget_joules", float, 12.0),
                    ("random_audits", int, 3), ("check_joules", float, 0.5), ("reply_joules", float, 0.2)]:
        p.add_argument("--" + n, type=t, default=v)
    a = p.parse_args()
    if a.dataset != "synthetic" and not a.path: p.error("--path is required")
    raw = load(a)

    if a.watts:  # run this on the Raspberry Pi / Jetson itself
        net = base.model(raw[0].shape[1]); w = to_vec(net.parameters()).detach()
        x, t = torch.randn(256, raw[0].shape[1]), torch.zeros(256).long()
        start = time.perf_counter()
        for _ in range(200): loss_of(net, w, x, t); loss_of(net, w, x, t)
        print("check_joules =", a.watts * (time.perf_counter() - start) / 200); return

    attacks, alphas, fracs = ["signflip", "adaptive", "stealth"], [0.5], [0.2]
    if a.suite == "full":
        attacks, alphas, fracs = ["none", "signflip", "labelflip", "adaptive", "stealth"], [0.1, 0.5, 1.0], [0.2, 0.4]
    if a.tune:
        D = prepare(a, raw, 1000, 0.5)
        def val_f1(th):
            a.threshold = th
            return np.mean([run("eaguard", a, D, k, 0.2, 1000, "val")["f1"] for k in ("signflip", "adaptive")])
        a.threshold = max([0.01, 0.05, 0.1, 0.3], key=val_f1)
        print("threshold =", a.threshold)

    rows = []
    for attack, alpha, frac in itertools.product(attacks, alphas, fracs):
        if attack == "none" and frac != fracs[0]: continue
        for seed in range(a.seeds):
            D = prepare(a, raw, seed, alpha)
            for m in METHODS:
                res = run(m, a, D, attack, 0.0 if attack == "none" else frac, seed)
                rows.append(dict(attack=attack, alpha=alpha, malicious=0 if attack == "none" else frac,
                                 seed=seed, method=m, **res))
            pd.DataFrame(rows).to_csv(f"raw_{a.dataset}.csv", index=False)
            print("done:", attack, alpha, frac, "seed", seed, flush=True)
    df = pd.DataFrame(rows)
    keys = ["attack", "alpha", "malicious", "method"]
    g = df.drop(columns="seed").groupby(keys, sort=False)
    g.agg(["mean", "std"]).round(4).to_csv(f"summary_{a.dataset}.csv")
    print(g[["acc", "f1", "tpr", "fpr", "energy_J"]].mean().round(3).to_string())
    if a.seeds >= 6:
        from scipy.stats import wilcoxon
        for cfg, part in df.groupby(["attack", "alpha", "malicious"]):
            t = part.pivot(index="seed", columns="method", values="f1")
            for m in METHODS:
                d = t["eaguard"] - t[m]
                if d.abs().sum() > 0: print(cfg, "eaguard vs", m, "p =", round(wilcoxon(d).pvalue, 4))

if __name__ == "__main__":
    main()
