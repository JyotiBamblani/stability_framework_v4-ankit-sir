"""XGate-IDS FINAL (single file): explanation-guided active labeling for drift in IoT intrusion detection.

ONE command runs everything: IoT-23 (time protocol), IoT-23 (new-family protocol) and ToN-IoT,
each with 10 seeds and 11 methods (baselines + SHAP-guided methods), with statistics.

Install:  pip install numpy pandas scipy scikit-learn lightgbm river
Step 1 (2 minutes, checks your installation, no internet needed):
          python xgate_final.py --selftest
Step 2 (the real experiment; takes many hours, safe to stop and restart, finished runs are skipped):
          python xgate_final.py
Results go to the folder  results_final/  (summary_*.csv, stat_tests_*.csv, bootstrap_*.csv).

Options (optional):  --n-seeds 10   --seeds 0 1 2   --budget 0.002   --methods full   --results-dir NAME
One dataset only:
          python xgate_final.py --format iot23 --data auto --iot23-protocol holdout
          python xgate_final.py --data Train_Test_Network.csv
Your own IoT-23 files:  --format iot23 --data "iot23_data/*.labeled"
Any CSV: --data f.csv --time-col T --label-col L --normal-value Benign --drop "col1,col2"
"""
import argparse, glob, hashlib, os, platform, sys, time, traceback, urllib.request, warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", message=".*Maximum iterations.*")

VERSION = "final-2026-12-17"
RESDIR = "results_final"


def P(name):
    os.makedirs(RESDIR, exist_ok=True)
    return os.path.join(RESDIR, name)


# Third-party GitHub mirror of ToN-IoT. Use --data to point to the official UNSW file instead.
URL = ("https://raw.githubusercontent.com/PatrickYanZihui/TON_IOT_Intrusion_Detection/"
       "2d_detection/rawDataSet/Train_Test_Network.csv")
TON_DROP = ["ts", "src_ip", "dst_ip", "src_port", "label", "type", "dns_query", "ssl_subject",
            "ssl_issuer", "http_uri", "http_user_agent", "weird_addl"]
IOT23_BASE = "https://mcfp.felk.cvut.cz/publicDatasets/IoT-23-Dataset/IndividualScenarios"
# Mixed malware families (Hide and Seek, Muhstik, Mirai, Hakai, Torii, Trojan) + 3 benign devices.
# Sorted by capture time, new families and devices appear over time = natural drift.
IOT23_SCENARIOS = ["CTU-IoT-Malware-Capture-1-1", "CTU-IoT-Malware-Capture-3-1",
                   "CTU-IoT-Malware-Capture-34-1", "CTU-IoT-Malware-Capture-8-1",
                   "CTU-IoT-Malware-Capture-42-1", "CTU-IoT-Malware-Capture-20-1",
                   "CTU-IoT-Malware-Capture-21-1", "CTU-Honeypot-Capture-4-1",
                   "CTU-Honeypot-Capture-5-1", "CTU-Honeypot-Capture-7-1"]
IOT23_DROP = ["_src", "ts", "uid", "id.orig_h", "id.orig_p", "id.resp_h", "tunnel_parents",
              "detailed-label", "label"]

# method: (pseudo-label gate, label-query strategy, options)
#   query: unc = least confident | shap = SHAP-novelty | shapdiv = SHAP-novelty + diversity | cade
#   options: adapt = drift-adaptive label budget, bal = class-balanced pseudo-labels,
#            soft = pseudo-label weight grows with SHAP similarity
METHODS = {
    "static":           (None,     None,      set()),
    "al_only":          ("none",   "unc",     set()),
    "al_shapq":         ("none",   "shap",    set()),
    "conf":             ("conf",   "unc",     set()),
    "shap_gate":        ("shap",   "unc",     set()),
    "random_gate":      ("random", "unc",     set()),
    "conf_shapq":       ("conf",   "shap",    set()),
    "xgate":            ("shap",   "shap",    set()),
    "adwin_al":         ("none",   "unc",     set()),
    "cade_style":       ("none",   "cade",    set()),
    "al_shapdiv":       ("none",   "shapdiv", set()),
    "al_shapdiv_adapt": ("none",   "shapdiv", {"adapt"}),
    "xgate_div":        ("shap",   "shapdiv", set()),
    "xgate_bal":        ("shap",   "shap",    {"bal"}),
    "xgate_v2":         ("shap",   "shapdiv", {"adapt", "bal", "soft"}),
}
MAIN = ["static", "al_only", "al_shapq", "al_shapdiv", "al_shapdiv_adapt", "xgate", "xgate_div",
        "xgate_bal", "xgate_v2", "adwin_al", "cade_style"]


# ----------------------------------------------------------------------------- data
def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fetch(url, dst, insecure=False, tries=3):
    import shutil, ssl
    ctx = ssl._create_unverified_context() if insecure else None
    last = None
    for _ in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=120, context=ctx) as r, open(dst + ".part", "wb") as f:
                shutil.copyfileobj(r, f)
            os.replace(dst + ".part", dst)
            return
        except Exception as e:
            last = e
            time.sleep(2)
    raise last


def download_iot23(folder, base, insecure=False):
    os.makedirs(folder, exist_ok=True)
    files = []
    for name in IOT23_SCENARIOS:
        dst = os.path.join(folder, name + ".conn.log.labeled")
        if not os.path.exists(dst):
            print(f"Downloading {name} ...", flush=True)
            try:
                fetch(f"{base}/{name}/bro/conn.log.labeled", dst, insecure)
            except Exception as e:
                print(f"  SKIPPED {name}: {e}")
                continue
        files.append(dst)
    if len(files) < 3:
        raise SystemExit(
            "\nCould not download enough IoT-23 files.\n"
            "Option 1: add --insecure-download (fixes SSL certificate errors).\n"
            "Option 2: download manually, for each scenario open\n"
            f"  {IOT23_BASE}/<scenario>/bro/conn.log.labeled\n"
            "in a browser and save it into the folder 'iot23_data' (any file name ending in .labeled),\n"
            "then run again: python run_iot23.py")
    return files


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
        d["_src"] = os.path.basename(f).replace(".conn.log.labeled", "")
        frames.append(d)
        print(f"  read {f}: {len(d)} rows")
    d = pd.concat(frames, ignore_index=True)
    d["ts"] = pd.to_numeric(d["ts"], errors="coerce")
    return d.dropna(subset=["ts"])


def load(a):
    if a.format == "iot23":
        if a.data == "auto" and glob.glob("iot23_data/*.labeled") and len(glob.glob("iot23_data/*.labeled")) >= 3:
            files = sorted(glob.glob("iot23_data/*.labeled"))
            a.max_rows = a.max_rows or 400000
        elif a.data == "auto":
            files = download_iot23("iot23_data", a.iot23_base, a.insecure_download)
            a.max_rows = a.max_rows or 400000
        else:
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
    n0_forced = None
    if a.format == "iot23" and a.iot23_protocol == "holdout":
        dl = d["detailed-label"].astype(str).str.strip().to_numpy()
        fam = pd.Series(dl[y == 1]).value_counts()
        fam = fam[~fam.index.isin(["-", "(empty)", "nan"])]
        if len(fam) < 2:
            print("WARNING: fewer than 2 attack families found; using the 'time' protocol instead.")
        else:
            top = list(fam.index[:a.init_families])
            pool = np.flatnonzero((y == 0) | np.isin(dl, top))
            init_idx = pool[:int(a.init_frac * len(pool))]
            order = np.concatenate([init_idx, np.setdiff1d(np.arange(len(y)), init_idx)])
            d, y, n0_forced = d.iloc[order].reset_index(drop=True), y[order], len(init_idx)
            print(f"holdout protocol: initial window = benign + {top}; attack families that first "
                  f"appear in the stream: {list(fam.index[a.init_families:])}")
            if min(y[:n0_forced].sum(), n0_forced - y[:n0_forced].sum()) < 500:
                raise SystemExit("Initial window has fewer than 500 samples of a class; "
                                 "try --init-frac 0.6 or --init-families 2.")
    if a.format == "iot23":
        tab = pd.DataFrame({"src": d["_src"], "attack": y}).groupby("src").attack.agg(["size", "mean"])
        print("\nIoT-23 scenarios in the stream (rows, share of malicious):\n"
              + tab.rename(columns={"size": "rows", "mean": "malicious"}).round(3).to_string())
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
    if n0_forced is not None:
        n0 = n0_forced
    elif "type" in d.columns and a.format == "csv":      # ToN-IoT: end of first attack campaign
        kind = d["type"].to_numpy()
        n0 = int(np.flatnonzero(kind == kind[y == 1][0]).max()) + 1
    else:                                              # generic: both classes present, >= init-frac
        enough = np.flatnonzero((np.cumsum(y) >= 500) & (np.cumsum(1 - y) >= 500))
        if len(enough) == 0:
            raise SystemExit("Fewer than 500 samples of a class; check --label-col / --normal-value.")
        n0 = max(int(a.init_frac * len(y)), int(enough[0]) + 1)
    ts_share = y[n0:].mean()
    print(f"initial window: {n0} rows, malicious share {y[:n0].mean():.2f}; "
          f"test stream: {len(y) - n0} rows, malicious share {ts_share:.2f}")
    if min(ts_share, 1 - ts_share) < 0.05:
        print("WARNING: one class is under 5% of the test stream; F1 will be unreliable. "
              "Use more scenarios or change --init-frac.")
    if n0 > 0.7 * len(y):
        raise SystemExit("Initial window covers over 70% of the data; reduce --init-frac.")
    return X, y, n0


# ----------------------------------------------------------------------------- model parts
def train(X, y, w, seed, trees):
    p = dict(objective="binary", num_leaves=31, learning_rate=0.1, feature_fraction=0.8,
             bagging_fraction=0.8, bagging_freq=1, seed=seed, verbosity=-1)
    return lgb.train(p, lgb.Dataset(X, y, weight=w), num_boost_round=trees)


def fit(LX, Ly, LS, PX, Py, PW, seed, a):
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
    w = np.concatenate([np.ones((~cal).sum()), PW])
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


def diverse_pick(score, S, n_q, pool, seed):
    """Take the pool*n_q most novel samples, cluster their SHAP vectors, label the best of each cluster."""
    if n_q <= 0:
        return np.array([], int)
    cand = np.argsort(score)[:min(len(score), pool * n_q)]
    k = min(n_q, len(np.unique(S[cand], axis=0)))
    lab = KMeans(k, n_init=1, random_state=seed).fit(S[cand]).labels_
    pick = [cand[lab == c][np.argmin(score[cand[lab == c]])] for c in range(k) if (lab == c).any()]
    if len(pick) < n_q:
        rest = [i for i in cand if i not in set(pick)]
        pick += rest[:n_q - len(pick)]
    return np.array(pick[:n_q], int)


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
    gate, query, opts = METHODS[method]
    need_shap = gate == "shap" or query in ("shap", "shapdiv")
    rng = np.random.default_rng(seed)
    init = rng.choice(n0, min(n0, 20000), replace=False)
    LX, Ly = X[init], y[init]                         # trusted labels (initial + queried)
    LS = np.zeros(len(Ly), bool)                      # True = queried from the live stream
    PX, Py, PW = X[:0], y[:0], np.zeros(0)            # pseudo-labels, their classes and weights

    def refit():
        m, th = fit(LX, Ly, LS, PX, Py, PW, seed, a)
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

    n_chunks = int(np.ceil((len(y) - n0) / a.chunk))
    remaining = int(a.budget * (len(y) - n0))         # total label budget of the stream
    um_hist, cc = [], []
    raw, cal, n_acc, ok, queried, shap_t, shap_n, drift, retrains = [], [], 0, 0, 0, 0.0, 0, 0, 0
    for ci, s in enumerate(range(n0, len(y), a.chunk)):
        Xc, yc = X[s:s + a.chunk], y[s:s + a.chunk]
        prob = model.predict(Xc)
        yhat = (prob >= 0.5).astype(int)
        raw.append(yhat)
        cal.append((prob >= thr).astype(int))         # test first, adapt afterwards
        cc.append((int(((yhat == 1) & (yc == 1)).sum()), int(((yhat == 1) & (yc == 0)).sum()),
                   int(((yhat == 0) & (yc == 1)).sum()), int(((yhat == 0) & (yc == 0)).sum())))
        if gate is None:
            continue
        conf = np.maximum(prob, 1 - prob)
        accept = np.zeros(len(yc), bool) if gate == "none" else conf >= a.tau
        score, S, unmatch = conf, None, None          # lowest score gets queried
        if gate == "random":
            accept &= rng.random(len(yc)) < keep_rate
        if need_shap:
            t0 = time.perf_counter()
            S = shap_unit(model, Xc)
            shap_t += time.perf_counter() - t0
            shap_n += len(yc)
            sim = np.where(yhat == 1, (S @ protos[1].T).max(1), (S @ protos[0].T).max(1))
            thr_s = np.where(yhat == 1, pthr[1], pthr[0])
            match = sim >= thr_s
            unmatch = float((~match).mean())
            drift += int(unmatch > 3 * a.sim_q)
            if gate == "shap":
                accept &= match
            if query in ("shap", "shapdiv"):
                score = sim + conf                    # unfamiliar and unsure samples first
        if query == "cade":
            score = -cade.drift_score(Xc)
        fire = True
        if adwin is not None:
            fire = False
            for u in 1 - conf:                        # label-free uncertainty stream
                adwin.update(float(u))
                fire |= bool(adwin.drift_detected)
        if "adapt" in opts:                           # spend more labels while drift is strong
            um_hist.append(unmatch)
            w_t = float(np.clip(unmatch / (np.mean(um_hist) + 1e-9), 0.25, 4.0))
            n_q = int(min(remaining, round(remaining / (n_chunks - ci) * w_t)))
        else:
            n_q = min(remaining, int(a.budget * len(yc)))   # same total budget for every method
        remaining -= n_q
        if query == "shapdiv":
            q = diverse_pick(score, S, n_q, a.div_pool, seed)
        else:
            q = np.argsort(score + 1e-9 * rng.random(len(yc)))[:n_q]
        accept[q] = False
        queried += len(q)
        ok += int((yhat[accept] == yc[accept]).sum())
        n_acc += int(accept.sum())
        LX, Ly = np.vstack([LX, Xc[q]]), np.concatenate([Ly, yc[q]])
        LS = np.concatenate([LS, np.ones(len(q), bool)])
        ai = np.flatnonzero(accept)
        if "bal" in opts:                             # equal cap per predicted class
            ai = np.concatenate([rng.choice(ai[yhat[ai] == c], min((yhat[ai] == c).sum(), 1000),
                                            replace=False) for c in (0, 1)])
        else:
            ai = rng.choice(ai, min(len(ai), 2000), replace=False)
        if "soft" in opts and need_shap and len(ai):
            pw = 0.25 + 0.75 * np.clip((sim[ai] - thr_s[ai]) / (1 - thr_s[ai] + 1e-9), 0, 1)
        else:
            pw = np.full(len(ai), 0.5)
        PX = np.vstack([PX, Xc[ai]])[-20000:]
        Py = np.concatenate([Py, yhat[ai]])[-20000:]
        PW = np.concatenate([PW, pw])[-20000:]
        if fire and len(np.unique(np.concatenate([Ly, Py]))) == 2:
            model, thr, protos, pthr, cade = refit()
            retrains += 1

    t = y[n0:]
    out = dict(method=method, seed=seed, accepted=n_acc, labels=queried, retrains=retrains,
               pseudo_acc=ok / n_acc if n_acc else np.nan, drift_flags=drift,
               shap_ms_per_1k=1e6 * shap_t / shap_n if shap_n else np.nan,
               model_KB=len(model.model_to_string()) / 1024,
               chunks=";".join(",".join(map(str, c)) for c in cc))
    out.update(metrics(np.concatenate(raw), t))
    out.update(metrics(np.concatenate(cal), t, "_cal"))
    return out


# ----------------------------------------------------------------------------- experiment
METRICS = ["F1", "MCC", "recall", "FPR", "F1_cal", "FPR_cal", "pseudo_acc"]
COMPARE = [
    ("shap_gate", "conf", "pseudo_acc"), ("shap_gate", "random_gate", "pseudo_acc"),
    ("xgate_v2", "xgate", "pseudo_acc"),
    ("al_shapq", "al_only", "F1"), ("al_shapdiv", "al_only", "F1"), ("al_shapdiv", "al_shapq", "F1"),
    ("al_shapdiv_adapt", "al_shapdiv", "F1"), ("al_shapdiv_adapt", "al_only", "F1"),
    ("xgate", "al_only", "F1"), ("xgate", "al_shapq", "F1"),
    ("xgate_div", "xgate", "F1"), ("xgate_bal", "xgate", "F1"), ("xgate_v2", "xgate", "F1"),
    ("xgate_v2", "al_only", "F1"), ("xgate_v2", "al_shapq", "F1"), ("xgate_v2", "al_shapdiv", "F1"),
    ("xgate_v2", "adwin_al", "F1"), ("xgate_v2", "cade_style", "F1"),
    ("al_shapdiv", "adwin_al", "F1"), ("al_shapdiv", "cade_style", "F1"),
    ("xgate_v2", "xgate", "FPR"), ("xgate_v2", "al_only", "FPR"), ("xgate_bal", "xgate", "FPR"),
    ("shap_gate", "conf", "F1"), ("conf_shapq", "conf", "F1"),
]


def parse_chunks(txt):
    return np.array([[int(v) for v in c.split(",")] for c in txt.split(";")])


def block_bootstrap(d, x, z, reps=1000, block=3):
    """Paired circular block bootstrap over stream chunks: 95% CI for the F1 difference x - z.
    Resamples WHERE in the stream we look (not only the random seed), so it reflects data variability."""
    seeds = sorted(set(d[d.method == x].seed) & set(d[d.method == z].seed))
    if not seeds or "chunks" not in d:
        return None
    A = [parse_chunks(d[(d.method == x) & (d.seed == s)].chunks.iloc[0]) for s in seeds]
    B = [parse_chunks(d[(d.method == z) & (d.seed == s)].chunks.iloc[0]) for s in seeds]
    n = A[0].shape[0]
    rng = np.random.default_rng(0)
    nb = int(np.ceil(n / block))

    def f1(c, idx):
        tp, fp, fn, _ = c[idx].sum(0)
        return 2 * tp / max(2 * tp + fp + fn, 1)

    diffs = []
    for _ in range(reps):
        idx = ((rng.integers(0, n, nb)[:, None] + np.arange(block)).ravel() % n)[:n]
        diffs.append(np.mean([f1(p, idx) - f1(q, idx) for p, q in zip(A, B)]))
    return np.mean(diffs), *np.percentile(diffs, [2.5, 97.5])


def experiment(X, y, n0, a, out):
    rows = pd.read_csv(out).to_dict("records") if os.path.exists(out) else []
    have = {(r["method"], int(r["seed"])): r for r in rows}
    want = []
    for m in a.methods:
        want += MAIN if m == "main" else list(METHODS) if m == "full" else [m]
    methods = [m for m in METHODS if m in want]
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
    print(f"\n########## DATASET: {tag} ##########")
    st = d[d.method == "static"].F1.mean() if "static" in set(d.method) else np.nan
    if st == st:
        print(f"Drift severity: static model F1 = {st:.3f} "
              f"({'strong drift, room for adaptation' if st < 0.8 else 'mild drift, little room to improve'})")
    if st > 0.97:
        print("WARNING: the static model already reaches F1 > 0.97, so this dataset hardly shows any "
              "drift problem and cannot separate the methods. Use a harder dataset or scenario mix.")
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
        t.to_csv(P(f"stat_tests_{tag}.csv"), index=False)
    boots = []
    for x, z, metric in COMPARE:
        if metric == "F1" and x in set(d.method) and z in set(d.method):
            r = block_bootstrap(d, x, z)
            if r:
                boots.append(dict(comparison=f"{x} - {z}", mean_diff=r[0], ci_low=r[1], ci_high=r[2],
                                  excludes_zero=bool(r[1] > 0 or r[2] < 0)))
    if boots:
        b = pd.DataFrame(boots)
        print("\n=== Block-bootstrap 95% CI of the F1 difference (over stream chunks and seeds) ===\n"
              + b.round(4).to_string(index=False))
        b.to_csv(P(f"bootstrap_{tag}.csv"), index=False)
    g.to_csv(P(f"summary_{tag}.csv"))
    print(f"\nSaved in folder {RESDIR}/ : summary_{tag}.csv, stat_tests_{tag}.csv, bootstrap_{tag}.csv")


def main(argv=None):
    global RESDIR
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="Train_Test_Network.csv")
    ap.add_argument("--format", choices=["csv", "iot23"], default="csv")
    ap.add_argument("--time-col", default="ts")
    ap.add_argument("--label-col", default="label")
    ap.add_argument("--normal-value", default=None, help="label text of normal traffic; omit if label is 0/1")
    ap.add_argument("--drop", default=",".join(TON_DROP))
    ap.add_argument("--iot23-base", default=IOT23_BASE)
    ap.add_argument("--insecure-download", action="store_true")
    ap.add_argument("--init-frac", type=float, default=0.3)
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--n-seeds", type=int, default=10, help="number of seeds 0..n-1 when --seeds is not given")
    ap.add_argument("--iot23-protocol", choices=["time", "holdout"], default="time")
    ap.add_argument("--init-families", type=int, default=1)
    ap.add_argument("--methods", nargs="+", default=["main"],
                    help="method names, or 'main' (11 methods) / 'full' (all)")
    ap.add_argument("--div-pool", type=int, default=5)
    ap.add_argument("--chunk", type=int, default=10000)
    ap.add_argument("--trees", type=int, default=60)
    ap.add_argument("--tau", type=float, default=0.95)
    ap.add_argument("--sim-q", type=float, default=0.05)
    ap.add_argument("--budget", type=float, default=0.01)
    ap.add_argument("--cal-frac", type=float, default=0.2, help="share of labelled data held out for threshold calibration (0 = off)")
    ap.add_argument("--fpr-target", type=float, default=0.02)
    ap.add_argument("--adwin-delta", type=float, default=0.002)
    ap.add_argument("--sensitivity", action="store_true")
    ap.add_argument("--results-dir", default="results_final")
    a = ap.parse_args(argv)
    RESDIR = a.results_dir
    a.seeds = a.seeds or ([0, 1, 2] if a.sensitivity else list(range(a.n_seeds)))
    X, y, n0 = load(a)
    print(f"RUN SETTINGS: seeds={a.seeds} ({len(a.seeds)} seeds), methods={a.methods}, budget={a.budget}")
    print(f"rows={len(y)} features={X.shape[1]} initial_window={n0} attack_share={y.mean():.2f}")
    name = os.path.splitext(os.path.basename(a.data.split(",")[0]))[0]
    if a.format == "iot23":
        name += "_" + a.iot23_protocol

    def outfile():
        return P(f"resF_{name}_t{a.tau}_q{a.sim_q}_b{a.budget}_c{a.chunk}_n{a.trees}"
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
    pd.concat(summary).to_csv(P(f"sensitivity_{name}.csv"), index=False)
    print(f"Saved {P(f'sensitivity_{name}.csv')}")


def versions():
    import scipy, sklearn
    try:
        import river
        rv = river.__version__
    except ImportError:
        rv = "not installed (built-in ADWIN-lite will be used)"
    print(f"xgate_final {VERSION} | python {platform.python_version()} | numpy {np.__version__} | "
          f"pandas {pd.__version__} | lightgbm {lgb.__version__} | sklearn {sklearn.__version__} | river {rv}")


def selftest():
    """Synthetic drifting stream; runs every method for 3 seeds in about two minutes."""
    global RESDIR
    RESDIR = "selftest_out"
    rng = np.random.default_rng(0)
    n = 20000
    t = np.arange(n)
    y = (rng.random(n) < 0.35).astype(int)
    shift = (t / n)[:, None] * np.array([3, -2, 0, 1, 0, 2.0])          # slow drift of attack traffic
    X = rng.normal(size=(n, 6)) + y[:, None] * (np.array([2, 1, 0.5, 0, 1, 0]) + shift)
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(6)])
    df["proto"] = rng.choice(["tcp", "udp", "icmp"], n)
    df.insert(0, "ts", t)
    df["label"] = y
    os.makedirs(RESDIR, exist_ok=True)
    path = os.path.join(RESDIR, "synthetic.csv")
    df.to_csv(path, index=False)
    main(["--data", path, "--n-seeds", "3", "--chunk", "1000", "--trees", "10", "--methods", "main",
          "--results-dir", RESDIR])
    need = ["summary_synthetic.csv", "stat_tests_synthetic.csv", "bootstrap_synthetic.csv"]
    missing = [f for f in need if not os.path.exists(os.path.join(RESDIR, f))]
    if missing:
        raise SystemExit(f"SELFTEST FAILED: missing {missing}")
    print("\nSELFTEST OK: the installation works. Now run:  python xgate_final.py")


RUNS = [("IoT-23 (time protocol)", ["--format", "iot23", "--data", "auto", "--iot23-protocol", "time"]),
        ("IoT-23 (new-family protocol)", ["--format", "iot23", "--data", "auto", "--iot23-protocol", "holdout"]),
        ("ToN-IoT", [])]


def run_all(user):
    versions()
    print(f"Plan: {len(RUNS)} runs, results in the folder 'results_final' (finished runs are skipped on restart).")
    status = {}
    for title, extra in RUNS:
        print("\n" + "=" * 70 + f"\nDATASET RUN: {title}\n" + "=" * 70, flush=True)
        try:
            main(extra + user)
            status[title] = "done"
        except SystemExit as e:
            status[title] = f"stopped: {e}"
        except Exception:
            traceback.print_exc()
            status[title] = "crashed (see traceback above)"
        print(f"--> {title}: {status[title]}", flush=True)
    print("\n" + "=" * 70 + "\nFINAL STATUS")
    for k, v in status.items():
        print(f"  {k}: {v}")
    print("Send the files from results_final/ (summary_*, stat_tests_*, bootstrap_*) for the analysis.")


if __name__ == "__main__":
    argv = sys.argv[1:]
    if "--selftest" in argv:
        versions()
        selftest()
    elif any(t in argv for t in ("--data", "--format", "--iot23-protocol")):
        versions()
        main(argv)
    else:
        run_all(argv)
