"""XGate-IDS v3: explanation-guided active labeling / pseudo-label gating for drift in IoT IDS.

Covers: ablation (10 methods), published-style baselines (ADWIN retraining, CADE-style query),
FPR calibration, paired statistics with Holm correction, a second dataset (IoT-23 or any CSV),
and an integrity check of the ToN-IoT file.

Install:  pip install numpy pandas scipy scikit-learn lightgbm river
Run:      python xgate_ids_v3.py                          # ToN-IoT, 10 seeds (several hours)
          python xgate_ids_v3.py --seeds 0 1 2            # shorter
          python xgate_ids_v3.py --methods static al_only al_shapq xgate --seeds 0
          python xgate_ids_v3.py --sensitivity            # tau / sim-q / budget sweep
Official ToN-IoT file:   python xgate_ids_v3.py --data /path/to/Train_Test_Network.csv
IoT-23 (Zeek conn.log.labeled files from stratosphereips.org, one or more, comma separated):
          python xgate_ids_v3.py --format iot23 --data "a.labeled,b.labeled" --max-rows 600000
Any other CSV with a time column and a label column:
          python xgate_ids_v3.py --data other.csv --time-col Timestamp --label-col Label \
                 --normal-value Benign --drop "Flow ID,Src IP,Dst IP,Src Port"
Stopped midway? Run the same command again: finished runs are skipped.
"""
import argparse, glob, hashlib, os, time, urllib.request, warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message=".*Maximum iterations.*")

# Third-party GitHub mirror of ToN-IoT. Use --data to point to the official UNSW file instead.
URL = ("https://raw.githubusercontent.com/PatrickYanZihui/TON_IOT_Intrusion_Detection/"
       "2d_detection/rawDataSet/Train_Test_Network.csv")
TON_DROP = ["ts", "src_ip", "dst_ip", "src_port", "label", "type", "dns_query", "ssl_subject",
            "ssl_issuer", "http_uri", "http_user_agent", "weird_addl"]
IOT23_DROP = ["ts", "uid", "id.orig_h", "id.orig_p", "id.resp_h", "tunnel_parents",
              "detailed-label", "label"]

# method: (pseudo-label gate, label-query strategy)
METHODS = {
    "static":      (None,     None),
    "al_only":     ("none",   "unc"),    # active learning, uncertainty query
    "al_shapq":    ("none",   "shap"),   # active learning, SHAP-novelty query
    "conf":        ("conf",   "unc"),    # confidence-gated pseudo-labels
    "shap_gate":   ("shap",   "unc"),    # only the gate differs from conf
    "random_gate": ("random", "unc"),    # control: same pseudo-label count as shap_gate
    "conf_shapq":  ("conf",   "shap"),   # only the query differs from conf
    "xgate":       ("shap",   "shap"),   # full method
    "adwin_al":    ("none",   "unc"),    # baseline: retrain only when ADWIN fires
    "cade_style":  ("none",   "cade"),   # baseline: CADE-style latent-distance query
}


# ----------------------------------------------------------------------------- data
def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_iot23(files):
    frames = []
    for f in files:
        cols, rows = None, []
        with open(f, errors="ignore") as fh:
            for line in fh:
                if line.startswith("#fields"):
                    parts = line.rstrip("\n").split("\t")[1:]
                    cols = parts[:-1] + parts[-1].split()
                elif line.startswith("#") or cols is None:
                    continue
                else:
                    p = line.rstrip("\n").split("\t")
                    rows.append(p[:-1] + p[-1].split())
        d = pd.DataFrame([r[:len(cols)] for r in rows if len(r) >= len(cols)], columns=cols)
        frames.append(d)
        print(f"  read {f}: {len(d)} rows")
    d = pd.concat(frames, ignore_index=True)
    d["ts"] = pd.to_numeric(d["ts"], errors="coerce")
    return d.dropna(subset=["ts"])


def load(a):
    if a.format == "iot23":
        files = [f for pat in a.data.split(",") for f in sorted(glob.glob(pat.strip()))]
        if not files:
            raise SystemExit("No IoT-23 files found for --data")
        d, tcol, lcol = read_iot23(files), "ts", "label"
        normal, drop = a.normal_value or "Benign", IOT23_DROP
    else:
        if not os.path.exists(a.data):
            if os.path.basename(a.data) != "Train_Test_Network.csv":
                raise SystemExit(f"File not found: {a.data}")
            print("Downloading ToN-IoT mirror (~70 MB)...")
            urllib.request.urlretrieve(URL, a.data)
        print(f"file md5 = {md5(a.data)}  (compare with your official copy)")
        d = pd.read_csv(a.data, low_memory=False)
        d.columns = d.columns.str.strip()
        tcol, lcol, normal = a.time_col, a.label_col, a.normal_value
        drop = [c.strip() for c in a.drop.split(",")]
    t = d[tcol]
    if not pd.api.types.is_numeric_dtype(t):
        t = pd.to_datetime(t)
    d = d.iloc[np.argsort(t.to_numpy(), kind="stable")].reset_index(drop=True)
    if a.max_rows and len(d) > a.max_rows:  # uniform thinning keeps time order
        d = d.iloc[np.linspace(0, len(d) - 1, a.max_rows).astype(int)].reset_index(drop=True)
    if normal is None:
        y = d[lcol].astype(int).to_numpy()
    else:
        y = (d[lcol].astype(str).str.strip().str.lower() != normal.lower()).astype(int).to_numpy()
    X = d.drop(columns=[c for c in drop + [tcol, lcol] if c in d.columns])
    for c in X.columns:
        if pd.api.types.is_numeric_dtype(X[c]):
            continue
        num = pd.to_numeric(X[c], errors="coerce")
        if num.notna().mean() > 0.9:                   # numeric column with "-" placeholders
            X[c] = num
        else:                                          # stable hash, nothing fitted on future data
            X[c] = (pd.util.hash_pandas_object(X[c].astype(str), index=False) % 100003).astype(np.int64)
    X = np.nan_to_num(X.replace([np.inf, -np.inf], np.nan).to_numpy(np.float32), nan=-1.0)
    if "type" in d.columns and a.format == "csv":      # ToN-IoT: end of first attack campaign
        kind = d["type"].to_numpy()
        n0 = int(np.flatnonzero(kind == kind[y == 1][0]).max()) + 1
    else:                                              # generic: both classes present, >= init-frac
        enough = np.flatnonzero((np.cumsum(y) >= 500) & (np.cumsum(1 - y) >= 500))
        if len(enough) == 0:
            raise SystemExit("Fewer than 500 samples of a class; check --label-col / --normal-value.")
        n0 = max(int(a.init_frac * len(y)), int(enough[0]) + 1)
    if n0 > 0.7 * len(y):
        raise SystemExit("Initial window covers over 70% of the data; reduce --init-frac.")
    return X, y, n0


# ----------------------------------------------------------------------------- model parts
def train(X, y, w, seed, trees):
    p = dict(objective="binary", num_leaves=31, learning_rate=0.1, feature_fraction=0.8,
             bagging_fraction=0.8, bagging_freq=1, seed=seed, verbosity=-1)
    return lgb.train(p, lgb.Dataset(X, y, weight=w), num_boost_round=trees)


def fit(LX, Ly, LS, PX, Py, seed, a):
    """Train on labelled + pseudo-labelled data. LS marks labels queried from the live stream.
    A share (--cal-frac) of the stream-queried NORMAL labels is held out; the decision threshold is
    raised (never below 0.5) until the FPR on that hold-out is below --fpr-target. Calibrating on
    the initial window would do nothing, because drift is exactly what that window does not show."""
    rng = np.random.default_rng(seed)
    cal = np.zeros(len(Ly), bool)
    ic = rng.permutation(np.flatnonzero(LS & (Ly == 0)))
    if a.cal_frac > 0 and len(ic) >= 100:
        cal[ic[:int(a.cal_frac * len(ic))]] = True
    TX, Ty = np.vstack([LX[~cal], PX]), np.concatenate([Ly[~cal], Py])
    w = np.concatenate([np.ones((~cal).sum()), np.full(len(Py), 0.5)])
    model, thr = train(TX, Ty, w, seed, a.trees), 0.5
    if cal.any():
        thr = max(0.5, float(np.quantile(model.predict(LX[cal]), 1 - a.fpr_target)))
    return model, thr


def shap_unit(model, X):
    """TreeSHAP (built into LightGBM), L2-normalised so a dot product is a cosine."""
    s = model.predict(X, pred_contrib=True)[:, :-1]
    return s / (np.linalg.norm(s, axis=1, keepdims=True) + 1e-12)


def prototypes(model, X, y, seed, sim_q, k=5):
    rng = np.random.default_rng(seed)
    protos, thr = {}, {}
    for c in (0, 1):
        idx = rng.choice(np.flatnonzero(y == c), min((y == c).sum(), 2000), replace=False)
        half = len(idx) // 2                      # fit on one half, calibrate threshold on the other
        S = shap_unit(model, X[idx])
        km = KMeans(min(k, len(np.unique(S[:half], axis=0))), n_init=3, random_state=seed).fit(S[:half])
        P = km.cluster_centers_ / (np.linalg.norm(km.cluster_centers_, axis=1, keepdims=True) + 1e-12)
        protos[c], thr[c] = P, np.quantile((S[half:] @ P.T).max(1), sim_q)
    return protos, thr


class CadeStyle:
    """Simplified CADE-style detector: latent space from a small supervised MLP, distance to the
    nearest class centroid normalised by the class MAD. Not the original contrastive autoencoder;
    for the paper, re-run with the authors' code (Yang et al., USENIX Security 2021)."""

    def __init__(self, X, y, seed):
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(y), min(len(y), 10000), replace=False)
        self.sc = StandardScaler().fit(X[idx])
        self.mlp = MLPClassifier((64, 16), max_iter=25, random_state=seed).fit(self.sc.transform(X[idx]), y[idx])
        Z = self._z(X[idx])
        self.cent, self.med, self.mad = {}, {}, {}
        for c in (0, 1):
            Zc = Z[y[idx] == c]
            self.cent[c] = Zc.mean(0)
            d = np.linalg.norm(Zc - self.cent[c], axis=1)
            self.med[c], self.mad[c] = np.median(d), 1.4826 * np.median(np.abs(d - np.median(d))) + 1e-9

    def _z(self, X):
        h = self.sc.transform(X)
        for W, b in zip(self.mlp.coefs_[:-1], self.mlp.intercepts_[:-1]):
            h = np.maximum(h @ W + b, 0)
        return h

    def drift_score(self, X):
        Z = self._z(X)
        d = np.stack([np.linalg.norm(Z - self.cent[c], axis=1) for c in (0, 1)], 1)
        c = d.argmin(1)
        dm = d[np.arange(len(c)), c]
        return (dm - np.array([self.med[i] for i in c])) / np.array([self.mad[i] for i in c])


class SimpleADWIN:
    """Small ADWIN-style detector (fallback when `river` cannot be installed)."""

    def __init__(self, delta=0.002, max_len=600):
        self.delta, self.max_len, self.buf, self.drift_detected = delta, max_len, [], False

    def update(self, x):
        self.buf.append(x)
        if len(self.buf) > self.max_len:
            self.buf.pop(0)
        self.drift_detected = False
        n = len(self.buf)
        if n < 40 or n % 5:
            return
        c = np.cumsum(self.buf)
        cuts = np.arange(20, n - 20, 5)
        n0, n1 = cuts, n - cuts
        diff = np.abs(c[cuts - 1] / n0 - (c[-1] - c[cuts - 1]) / n1)
        eps = np.sqrt((1 / n0 + 1 / n1) / 2 * np.log(4 * n / self.delta))
        hit = np.flatnonzero(diff > eps)
        if len(hit):
            self.buf = self.buf[cuts[hit[-1]]:]      # drop the older part
            self.drift_detected = True


def metrics(p, t, suffix=""):
    tp, fp = ((p == 1) & (t == 1)).sum(), ((p == 1) & (t == 0)).sum()
    fn, tn = ((p == 0) & (t == 1)).sum(), ((p == 0) & (t == 0)).sum()
    mcc = (float(tp) * tn - float(fp) * fn) / max(np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)), 1)
    return {"F1" + suffix: 2 * tp / max(2 * tp + fp + fn, 1), "MCC" + suffix: mcc,
            "recall" + suffix: tp / max(tp + fn, 1), "FPR" + suffix: fp / max(fp + tn, 1)}


# ----------------------------------------------------------------------------- one run
def run(method, X, y, n0, seed, a, keep_rate=1.0):
    gate, query = METHODS[method]
    need_shap = gate == "shap" or query == "shap"
    rng = np.random.default_rng(seed)
    init = rng.choice(n0, min(n0, 20000), replace=False)
    LX, Ly = X[init], y[init]                         # trusted labels (initial + queried)
    LS = np.zeros(len(Ly), bool)                      # True = queried from the live stream
    PX, Py = X[:0], y[:0]                             # pseudo-labels (sliding window)

    def refit():
        m, th = fit(LX, Ly, LS, PX, Py, seed, a)
        pr = prototypes(m, LX, Ly, seed, a.sim_q) if need_shap else (None, None)
        cd = CadeStyle(LX, Ly, seed) if query == "cade" else None
        return m, th, pr[0], pr[1], cd

    model, thr, protos, pthr, cade = refit()
    adwin = None
    if method == "adwin_al":
        try:
            from river.drift import ADWIN
            adwin = ADWIN(delta=a.adwin_delta)
        except ImportError:                           # river not installed: use built-in ADWIN-lite
            adwin = SimpleADWIN(a.adwin_delta)

    raw, cal, n_acc, ok, queried, shap_t, shap_n, drift, retrains = [], [], 0, 0, 0, 0.0, 0, 0, 0
    for s in range(n0, len(y), a.chunk):
        Xc, yc = X[s:s + a.chunk], y[s:s + a.chunk]
        prob = model.predict(Xc)
        yhat = (prob >= 0.5).astype(int)
        raw.append(yhat)
        cal.append((prob >= thr).astype(int))         # test first, adapt afterwards
        if gate is None:
            continue
        conf = np.maximum(prob, 1 - prob)
        accept = np.zeros(len(yc), bool) if gate == "none" else conf >= a.tau
        score = conf                                  # lowest score gets queried
        if gate == "random":
            accept &= rng.random(len(yc)) < keep_rate
        if need_shap:
            t0 = time.perf_counter()
            S = shap_unit(model, Xc)
            shap_t += time.perf_counter() - t0
            shap_n += len(yc)
            sim = np.where(yhat == 1, (S @ protos[1].T).max(1), (S @ protos[0].T).max(1))
            match = sim >= np.where(yhat == 1, pthr[1], pthr[0])
            drift += int((~match).mean() > 3 * a.sim_q)
            if gate == "shap":
                accept &= match
            if query == "shap":
                score = sim + conf                    # unfamiliar and unsure samples first
        if query == "cade":
            score = -cade.drift_score(Xc)
        fire = True
        if adwin is not None:
            fire = False
            for u in 1 - conf:                        # label-free uncertainty stream
                adwin.update(float(u))
                fire |= bool(adwin.drift_detected)
        n_q = int(a.budget * len(yc))                 # same label budget for every method
        q = np.argsort(score + 1e-9 * rng.random(len(yc)))[:n_q]
        accept[q] = False
        queried += len(q)
        ok += int((yhat[accept] == yc[accept]).sum())
        n_acc += int(accept.sum())
        LX, Ly = np.vstack([LX, Xc[q]]), np.concatenate([Ly, yc[q]])
        LS = np.concatenate([LS, np.ones(len(q), bool)])
        ai = np.flatnonzero(accept)
        ai = rng.choice(ai, min(len(ai), 2000), replace=False)
        PX = np.vstack([PX, Xc[ai]])[-20000:]
        Py = np.concatenate([Py, yhat[ai]])[-20000:]
        if fire and len(np.unique(np.concatenate([Ly, Py]))) == 2:
            model, thr, protos, pthr, cade = refit()
            retrains += 1

    t = y[n0:]
    out = dict(method=method, seed=seed, accepted=n_acc, labels=queried, retrains=retrains,
               pseudo_acc=ok / n_acc if n_acc else np.nan, drift_flags=drift,
               shap_ms_per_1k=1e6 * shap_t / shap_n if shap_n else np.nan,
               model_KB=len(model.model_to_string()) / 1024)
    out.update(metrics(np.concatenate(raw), t))
    out.update(metrics(np.concatenate(cal), t, "_cal"))
    return out


# ----------------------------------------------------------------------------- experiment
METRICS = ["F1", "MCC", "recall", "FPR", "F1_cal", "FPR_cal", "pseudo_acc"]
COMPARE = [
    ("shap_gate", "conf", "pseudo_acc"), ("shap_gate", "random_gate", "pseudo_acc"),
    ("shap_gate", "conf", "F1"), ("conf_shapq", "conf", "F1"),
    ("al_shapq", "al_only", "F1"),
    ("xgate", "al_only", "F1"), ("xgate", "al_shapq", "F1"), ("xgate", "conf_shapq", "F1"),
    ("al_shapq", "adwin_al", "F1"), ("al_shapq", "cade_style", "F1"),
    ("xgate", "adwin_al", "F1"), ("xgate", "cade_style", "F1"),
    ("al_shapq", "al_only", "F1_cal"), ("xgate", "al_only", "F1_cal"),
    ("xgate", "al_shapq", "F1_cal"), ("xgate", "al_only", "FPR_cal"),
    ("al_shapq", "al_only", "FPR_cal"),
]


def experiment(X, y, n0, a, out):
    rows = pd.read_csv(out).to_dict("records") if os.path.exists(out) else []
    have = {(r["method"], int(r["seed"])): r for r in rows}
    methods = [m for m in METHODS if m in a.methods]
    for seed in a.seeds:
        for m in methods:
            if (m, seed) in have:
                continue
            keep = 1.0
            if m == "random_gate":
                if ("shap_gate", seed) not in have or ("conf", seed) not in have:
                    raise SystemExit("random_gate needs shap_gate and conf in --methods")
                keep = min(1.0, have["shap_gate", seed]["accepted"] / max(have["conf", seed]["accepted"], 1))
            r = run(m, X, y, n0, seed, a, keep)
            have[m, seed] = r
            rows.append(r)
            pd.DataFrame(rows).to_csv(out, index=False)
            print(f"seed={seed} {m:12s} F1={r['F1']:.4f} FPR={r['FPR']:.4f} "
                  f"F1_cal={r['F1_cal']:.4f} FPR_cal={r['FPR_cal']:.4f} "
                  f"pseudo_acc={r['pseudo_acc']:.4f}", flush=True)
    d = pd.DataFrame(rows)
    return d[d.seed.isin(a.seeds) & d.method.isin(methods)]


def report(d, tag):
    order = [m for m in METHODS if m in set(d.method)]
    g = d.groupby("method")[METRICS].agg(["mean", "std"]).loc[order]
    print("\n=== Mean / std over seeds ===\n" + g.round(3).to_string())
    extra = d.groupby("method")[["labels", "accepted", "retrains", "shap_ms_per_1k", "model_KB"]].mean()
    print("\n=== Cost ===\n" + extra.loc[order].round(1).to_string())
    tests = []
    for x, z, metric in COMPARE:
        if x not in set(d.method) or z not in set(d.method):
            continue
        p = d.pivot(index="seed", columns="method", values=metric)[[x, z]].dropna()
        diff = p[x] - p[z]
        if len(diff) < 3 or np.allclose(diff, 0):
            continue
        tests.append(dict(comparison=f"{x} - {z}", metric=metric, mean_diff=diff.mean(),
                          wins=f"{(diff > 0).sum()}/{len(diff)}",
                          p_ttest=stats.ttest_rel(p[x], p[z]).pvalue,
                          p_wilcoxon=stats.wilcoxon(diff).pvalue))
    if tests:
        t = pd.DataFrame(tests)
        order_p = np.argsort(t.p_ttest.to_numpy())     # Holm step-down correction
        adj = np.maximum.accumulate(t.p_ttest.to_numpy()[order_p] * (len(t) - np.arange(len(t))))
        t.loc[order_p, "p_holm"] = np.minimum(adj, 1)
        print("\n=== Paired tests (Holm-corrected) ===\n" + t.round(4).to_string(index=False))
        t.to_csv(f"stat_tests_{tag}.csv", index=False)
    g.to_csv(f"summary_{tag}.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="Train_Test_Network.csv")
    ap.add_argument("--format", choices=["csv", "iot23"], default="csv")
    ap.add_argument("--time-col", default="ts")
    ap.add_argument("--label-col", default="label")
    ap.add_argument("--normal-value", default=None, help="label text of normal traffic; omit if label is 0/1")
    ap.add_argument("--drop", default=",".join(TON_DROP))
    ap.add_argument("--init-frac", type=float, default=0.3)
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--methods", nargs="+", default=list(METHODS))
    ap.add_argument("--chunk", type=int, default=10000)
    ap.add_argument("--trees", type=int, default=60)
    ap.add_argument("--tau", type=float, default=0.95)
    ap.add_argument("--sim-q", type=float, default=0.05)
    ap.add_argument("--budget", type=float, default=0.01)
    ap.add_argument("--cal-frac", type=float, default=0.2, help="share of labelled data held out for threshold calibration (0 = off)")
    ap.add_argument("--fpr-target", type=float, default=0.02)
    ap.add_argument("--adwin-delta", type=float, default=0.002)
    ap.add_argument("--sensitivity", action="store_true")
    a = ap.parse_args()
    a.seeds = a.seeds or ([0, 1, 2] if a.sensitivity else list(range(10)))
    X, y, n0 = load(a)
    print(f"rows={len(y)} features={X.shape[1]} initial_window={n0} attack_share={y.mean():.2f}")
    name = os.path.splitext(os.path.basename(a.data.split(",")[0]))[0]

    def outfile():
        return (f"res_{name}_t{a.tau}_q{a.sim_q}_b{a.budget}_c{a.chunk}_n{a.trees}"
                f"_cal{a.cal_frac}_f{a.fpr_target}.csv")

    if not a.sensitivity:
        report(experiment(X, y, n0, a, outfile()), name)
        return
    summary = []
    for key, values in [("tau", [0.90, 0.99]), ("sim_q", [0.01, 0.10]), ("budget", [0.005, 0.02])]:
        default = getattr(a, key)
        for v in values:
            setattr(a, key, v)
            print(f"\n--- {key}={v} ---")
            m = experiment(X, y, n0, a, outfile()).groupby("method")[METRICS].mean()
            summary.append(m.assign(param=key, value=v).reset_index())
        setattr(a, key, default)
    pd.concat(summary).to_csv(f"sensitivity_{name}.csv", index=False)
    print(f"Saved sensitivity_{name}.csv")


if __name__ == "__main__":
    main()
