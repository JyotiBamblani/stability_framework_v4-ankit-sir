"""EA-Guard v3 - single self-contained file (no other .py file needed).
  python ea_guard_v3.py --dataset synthetic
  python ea_guard_v3.py --dataset ciciot  --path CSV_FOLDER
  python ea_guard_v3.py --dataset edgeiiot --path DNN-EdgeIIoT-dataset.csv
  python ea_guard_v3.py --dataset fashion --path FOLDER_WITH_4_GZ_FILES
Outputs: raw_*.csv (every seed), summary_*.csv (mean, std), plot_*.png
"""
import argparse, glob, gzip, os
import numpy as np, pandas as pd, torch, torch.nn as nn
from torch.nn.utils import parameters_to_vector as to_vec, vector_to_parameters as from_vec

torch.set_num_threads(1)
cos = nn.functional.cosine_similarity
METHODS = ["fedavg", "median", "trimmed", "multikrum", "fltrust", "naive",
           "v3", "v3_no_classwise", "v3_no_evidence", "v3_no_random"]

# ---------------- data ----------------
def category(name):   # CICIoT2023 labels -> 8 groups, Benign = 0
    n = str(name).lower()
    if "benign" in n: return 0
    if n.startswith("ddos"): return 1
    if n.startswith("dos"): return 2
    if n.startswith("mirai"): return 3
    if n.startswith("recon") or "vulnerabilityscan" in n: return 4
    if "spoofing" in n: return 5
    if "bruteforce" in n: return 7
    return 6

def load(a):
    """returns X, y, number of official test rows at the end (0 = none)"""
    if a.dataset == "synthetic":
        r = np.random.default_rng(0); y = r.integers(0, 8, 12000)
        X = r.normal(0, 3, (8, 20))[y] + r.normal(0, 2, (12000, 20))
        return X.astype(np.float32), y, 0
    if not a.path or not os.path.exists(a.path): raise SystemExit("Give a valid --path")
    if a.dataset == "ciciot":
        files = sorted(glob.glob(os.path.join(a.path, "**", "*.csv"), recursive=True))
        if not files: raise SystemExit("No CSV files in " + a.path)
        parts = []
        for f in files:
            d = pd.read_csv(f)
            parts.append(d.sample(min(a.per_file, len(d)), random_state=0))
        d = pd.concat(parts, ignore_index=True)
        label = next((c for c in d.columns if c.strip().lower() == "label"), None)
        if label is None: raise SystemExit("No 'label' column found")
        y = d[label].map(category).to_numpy()
        X = d.drop(columns=[label]).select_dtypes("number")
    elif a.dataset == "edgeiiot":
        d = pd.read_csv(a.path, low_memory=False).drop_duplicates()
        d = d.sample(min(a.max_rows, len(d)), random_state=0)
        s = d["Attack_type"].astype(str)
        names = ["Normal"] + sorted(set(s) - {"Normal"})
        y = s.map({n: i for i, n in enumerate(names)}).to_numpy()
        leak = ["Attack_type", "Attack_label", "frame.time", "ip.src_host", "ip.dst_host",
                "arp.src.proto_ipv4", "arp.dst.proto_ipv4", "tcp.options", "tcp.payload",
                "tcp.srcport", "tcp.dstport", "udp.port", "http.file_data",
                "http.request.full_uri", "icmp.transmit_timestamp", "mqtt.msg"]
        X = d.drop(columns=leak, errors="ignore").apply(pd.to_numeric, errors="coerce")
    else:
        def idx(name, offset):
            with gzip.open(os.path.join(a.path, name)) as f:
                return np.frombuffer(f.read(), np.uint8, offset=offset)
        X = [idx(s + "-images-idx3-ubyte.gz", 16).reshape(-1, 784) for s in ("train", "t10k")]
        y = [idx(s + "-labels-idx1-ubyte.gz", 8) for s in ("train", "t10k")]
        return np.concatenate(X).astype(np.float32), np.concatenate(y).astype(np.int64), len(y[1])
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0).to_numpy(np.float32)
    return X, y, 0

def prepare(raw, seed, alpha, clients):
    X, y, n_test = raw
    r = np.random.default_rng(seed)
    if n_test:
        pool, te = r.permutation(len(y) - n_test), np.arange(len(y) - n_test, len(y))
    else:
        idx = r.permutation(len(y)); cut = int(0.8 * len(y)); pool, te = idx[:cut], idx[cut:]
    root, tr = pool[:200], pool[200:]
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-8
    Z = torch.from_numpy(np.clip((X - mu) / sd, -10, 10).astype(np.float32))
    t = torch.from_numpy(np.asarray(y)).long()
    parts = [[] for _ in range(clients)]                       # Dirichlet non-IID split
    for c in np.unique(y[tr]):
        ids = r.permutation(np.where(y[tr] == c)[0])
        cuts = (np.cumsum(r.dirichlet([alpha] * clients))[:-1] * len(ids)).astype(int)
        for k, chunk in enumerate(np.split(ids, cuts)): parts[k].extend(chunk)
    for p in parts:
        if len(p) < 32: p.extend(r.choice(len(tr), 32 - len(p)))
    parts = [r.permutation(np.array(p)) for p in parts]
    return dict(tr=(Z[tr], t[tr]), te=(Z[te], t[te]), root=(Z[root], t[root]),
                parts=parts, C=int(y.max()) + 1)

# ---------------- model ----------------
def local_update(net, w, X, y):
    from_vec(w.clone(), net.parameters())
    opt = torch.optim.SGD(net.parameters(), lr=0.05)
    for b in torch.randperm(len(y)).split(64):
        opt.zero_grad(); nn.functional.cross_entropy(net(X[b]), y[b]).backward(); opt.step()
    return to_vec(net.parameters()).detach() - w

@torch.no_grad()
def losses(net, w, X, y):
    from_vec(w.clone(), net.parameters())
    return nn.functional.cross_entropy(net(X), y, reduction="none")

def harm(net, w, u, ref, X, y, classwise):
    """how much worse is update u than the reference update on this data"""
    d = losses(net, w + u, X, y) - losses(net, w + ref, X, y)
    if not classwise: return d.mean().item()
    worst = [d[y == c].mean().item() for c in y.unique() if (y == c).sum() >= 10]
    return max(worst) if worst else d.mean().item()

def aggregate(method, U, sizes, f, root_u=None):
    if method == "median": return U.median(0).values
    if method == "trimmed": return U.sort(0).values[f:len(U) - f].mean(0)
    if method == "multikrum":
        near = max(len(U) - f - 2, 1)
        s = (torch.cdist(U, U) ** 2).sort(1).values[:, 1:near + 1].sum(1)
        return U[s.argsort()[:len(U) - f]].mean(0)
    if method == "fltrust":
        trust = cos(U, root_u[None], dim=1).clamp(min=0)
        scaled = U * (root_u.norm() / (U.norm(dim=1) + 1e-9))[:, None]
        return (trust[:, None] * scaled).sum(0) / (trust.sum() + 1e-9)
    wt = torch.tensor(sizes / sizes.sum(), dtype=torch.float32)
    return (wt[:, None] * U).sum(0)

# ---------------- one experiment ----------------
def run(method, a, D, attack, seed):
    torch.manual_seed(seed); r = np.random.default_rng(seed)
    X, y = D["tr"]; parts, C, N = D["parts"], D["C"], a.clients
    ids = a.dataset != "fashion"
    v3 = method.startswith("v3"); classwise = v3 and method != "v3_no_classwise"
    bad = np.zeros(N, bool)
    if attack != "none": bad[r.choice(N, int(a.malicious * N), replace=False)] = True
    bad_ids = np.where(bad)[0]
    battery = r.uniform(0.15, 1.0, N); prev = battery.copy()
    speed = r.choice([1.0, 2.0], N)
    evidence, doubt = np.zeros(N), np.zeros(N)
    net = nn.Sequential(nn.Linear(X.shape[1], 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, C))
    w = to_vec(net.parameters()).detach().clone()
    sizes = np.array([len(p) for p in parts], float)
    energy, tp, fp, nb, ng = 0.0, 0, 0, 0, 0

    for _ in range(a.rounds):
        honest = [local_update(net, w, X[p], y[p]) for p in parts]
        U = [u.clone() for u in honest]
        for k in bad_ids:
            if attack == "signflip": U[k] = -3.0 * honest[k]; continue
            yk = y[parts[k]]
            flip = torch.zeros_like(yk) if ids else (yk + 1) % C
            U[k] = local_update(net, w, X[parts[k]], flip)
        if attack in ("adaptive", "stealth"):   # attacker evades the SAME test the defense uses
            B = torch.stack([honest[k] for k in bad_ids]); ref_a = B.median(0).values
            limit = 1.2 * (1 - cos(B, ref_a[None], dim=1)).max().item()
            for k in bad_ids:
                i = parts[k][:256]; target = U[k]
                for lam in [3, 2, 1.5, 1, 0.7, 0.4, 0.2]:
                    u = honest[k] + lam * (target - honest[k])
                    if (1 - cos(u, ref_a, dim=0).item() <= limit and
                            harm(net, w, u, ref_a, X[i], y[i], classwise) <= a.threshold): break
                U[k] = u
        U = torch.stack(U)

        claim = battery.copy()
        liars = bad & (r.random(N) < (0.5 if attack == "adaptive" else 1.0))
        claim[liars] = 0.15
        low = claim < 0.2
        doubt = 0.8 * doubt + 0.2 * (claim - prev > 0.15); prev = claim.copy()

        if method in ("fedavg", "median", "trimmed", "multikrum", "fltrust"):
            root_u = local_update(net, w, *D["root"]) if method == "fltrust" else None
            w = w + aggregate(method, U, sizes, int(a.malicious * N), root_u)
        else:
            rejected = np.zeros(N, bool)
            if v3:   # free server screen: only clearly opposite or oversized updates
                med = U.median(0).values
                rejected = cos(U, med[None], dim=1).numpy() < -0.2
                norms = U.norm(dim=1)
                U = U * (2 * norms.median() / (norms + 1e-9)).clamp(max=1)[:, None]
            keep = torch.from_numpy(~rejected)
            ref = U[keep].median(0).values if keep.any() else U.median(0).values
            dist = (1 - cos(U, ref[None], dim=1)).numpy()
            score = dist / (dist.max() + 1e-9) + 0.3 * np.maximum(evidence, 0) + doubt
            cost = 3 * a.check_joules * speed + a.reply_joules
            order = [k for k in np.argsort(-score / cost) if not rejected[k]]
            if method == "naive": order = [k for k in order if not low[k]]
            audit, spent = [], 0.0
            for k in order:
                if spent + cost[k] <= a.budget_joules: audit.append(k); spent += cost[k]
            if v3 and method != "v3_no_random":
                rest = [k for k in order if k not in audit]
                audit += list(r.choice(rest, min(a.random_audits, len(rest)), replace=False))
            gains = {}
            for k in audit:
                pool = [j for j in range(N) if j != k and not low[j]]
                if len(pool) < 3: pool = [j for j in range(N) if j != k]
                votes = []
                for j in r.choice(pool, 3, replace=False):
                    i = parts[j][:256]
                    g = harm(net, w, U[k], ref, X[i], y[i], classwise)
                    if bad[j]: g = -1.0 if bad[k] else 1.0       # lying verifier
                    votes.append(g); energy += a.check_joules * speed[j]
                energy += a.reply_joules
                gains[k] = float(np.median(votes))
            weight = sizes.copy(); weight[rejected] = 0
            flagged = rejected.copy()
            if method in ("naive", "v3_no_evidence"):          # one-round hard decision
                for k, g in gains.items():
                    if g > a.threshold: weight[k] = 0; flagged[k] = True
            elif gains:                                        # evidence over many rounds
                vals = np.array(list(gains.values()))
                med_g = np.median(vals); mad = np.median(np.abs(vals - med_g)) + 0.02
                for k, g in gains.items():
                    z = np.clip((g - med_g) / (1.5 * mad), -3, 3)
                    evidence[k] = 0.8 * evidence[k] + 0.2 * z
                soft = np.exp(-3 * np.maximum(evidence - 0.4, 0))   # soft down-weighting
                weight *= soft; flagged |= soft < 0.5
            if weight.sum() > 0: w = w + aggregate("fedavg", U, weight, 0)
            tp += (flagged & bad).sum(); fp += (flagged & ~bad).sum()
            nb += bad.sum(); ng += (~bad).sum()
        battery = np.clip(battery - 0.005, 0.05, 1)
        charged = r.random(N) < 0.03
        battery[charged] = np.minimum(battery[charged] + 0.4, 1)

    Xe, ye = D["te"]; from_vec(w.clone(), net.parameters())
    with torch.no_grad(): pred = net(Xe).argmax(1)
    f1 = [2 * ((pred == c) & (ye == c)).sum().item() / max((pred == c).sum().item() + (ye == c).sum().item(), 1)
          for c in ye.unique()]
    return dict(acc=(pred == ye).float().mean().item(), f1=float(np.mean(f1)),
                attack_as_benign=(pred[ye > 0] == 0).float().mean().item() if ids else np.nan,
                tpr=tp / nb if nb else np.nan, fpr=fp / ng if ng else np.nan, energy_J=energy)

def report(df, name):
    g = df.drop(columns="seed").groupby(["attack", "method"], sort=False)
    g.agg(["mean", "std"]).round(4).to_csv(f"summary_{name}.csv")
    print("\nMEAN over seeds\n" + g.mean().round(3).to_string())
    print("\nSTD of accuracy\n" + g["acc"].std().round(3).to_string())
    import matplotlib; matplotlib.use("Agg")
    ax = g["acc"].mean().unstack(0).reindex(METHODS).plot.bar(figsize=(11, 5))
    ax.set_ylabel("test accuracy"); ax.figure.tight_layout(); ax.figure.savefig(f"plot_{name}.png", dpi=200)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["synthetic", "ciciot", "edgeiiot", "fashion"], default="synthetic")
    p.add_argument("--path")
    p.add_argument("--seed_list", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    p.add_argument("--attacks", nargs="+", default=["none", "signflip", "adaptive", "stealth"])
    for n, t, v in [("clients", int, 20), ("rounds", int, 30), ("alpha", float, 0.5), ("malicious", float, 0.2),
                    ("threshold", float, 0.1), ("budget_joules", float, 12.0), ("random_audits", int, 3),
                    ("check_joules", float, 0.5), ("reply_joules", float, 0.2),
                    ("per_file", int, 3000), ("max_rows", int, 200000)]:
        p.add_argument("--" + n, type=t, default=v)
    a = p.parse_args()
    raw = load(a); name = f"{a.dataset}_alpha{a.alpha}"
    rows = []
    for seed in a.seed_list:
        D = prepare(raw, seed, a.alpha, a.clients)
        for attack in a.attacks:
            for m in METHODS:
                rows.append(dict(attack=attack, method=m, seed=seed, **run(m, a, D, attack, seed)))
            pd.DataFrame(rows).to_csv(f"raw_{name}_s{a.seed_list[0]}.csv", index=False)
            print("done: seed", seed, attack, flush=True)
    report(pd.DataFrame(rows), name)

if __name__ == "__main__":
    main()
