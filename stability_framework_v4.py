#!/usr/bin/env python3
"""
Stability-aware evaluation of ML models with SHAP  --  v4  (Scopus-oriented revision)
=====================================================================================

INSTALL (Kaggle / Colab):
    !pip -q install shap xgboost lightgbm catboost imbalanced-learn statsmodels ucimlrepo kagglehub openpyxl joblib

RUN:
    python stability_framework_v4.py --sanity                  # 1 min   : checks the SHAP / rank code path
    python stability_framework_v4.py --demo --quick            # 2 min   : smoke test on synthetic mixed data
    python stability_framework_v4.py --validate                # ~10 min : synthetic construct-validity experiment
    python stability_framework_v4.py --out results_v4          # DEFAULT : 6 datasets, 10 seeds, R=20, 200 SHAP rows (paper-grade)
    python stability_framework_v4.py --full --out results_v4   # HEAVY   : 10 seeds, R=30, 500 SHAP rows, 4 noise levels (~1-1.5 days)
    python stability_framework_v4.py --seeds 5                 # first 5 seeds (42-46) ; later  --seeds 10  adds seeds 47-51 only
    python stability_framework_v4.py --seed-start 47 --seeds 5 # run seeds 47-51 in a SECOND notebook; attach its output later and it is merged
  NOTE: with < 6 seeds a paired Wilcoxon test can never reach p < 0.05 (min p = 2/2^n) -> use >= 10 seeds for the paper
  options: --datasets TELCO CREDIT BANK ADULT GERMAN BREAST   --models RF XGB LR LGBM CAT   --data-dir ./data
           --seeds N --r R --shap-n N --jobs N --max-rows 20000 --skip-extras --fresh (ignore saved partial results)
  RESUME / KAGGLE (no need to repeat a full run):
    * every finished (seed, dataset, model) run is saved at once; the SAME command continues where it stopped
    * --max-hours H (default 10.5 on Kaggle) stops cleanly before the session limit and writes tables / figures for what is done
    * extras are cached per (analysis, dataset) and run only after all main runs are finished
    * new Kaggle session: Save Version, then in the next notebook Add Data -> previous notebook output; it is found and merged
      automatically (or --resume-from <folder>).  Only folders with IDENTICAL settings are merged; different flags -> clear error.
    * --analyze-only builds tables / figures from whatever exists;  STATUS.txt in the output folder says ALL DONE or NOT FINISHED
  AUTO-BACKUP (survives a dead Kaggle session):  --backup-to <kaggle-username>/<dataset-slug>  [--backup-every 10]
    uploads the results as a PRIVATE Kaggle Dataset version every N runs and at the end.  Needs Internet ON and Kaggle Secrets
    KAGGLE_USERNAME + KAGGLE_KEY (or KAGGLE_API_TOKEN) attached to the notebook.  A failed upload never stops the run.
    New session: Add Input -> that dataset, run the same command -> it is merged and the run continues.

v4.1 ADDITIONS (after the first 5-seed run): RFR = regularised RF as 5th model (fairness vs untuned RF); paired-t + Holm next to Wilcoxon;
  Nemenyi / Friedman ACROSS datasets; selection_change table (does stability change the winner?); metric_agreement (Kendall tau between
  stability metrics); Fisher-z pooled AUC-stability correlation; pooled collinearity link; bigger KernelSHAP comparison; synthetic
  validation runs AUTOMATICALLY after the main runs; missing optional packages (openpyxl, catboost, ...) are pip-installed automatically.
  NOTE: SMOTE is applied in the encoded space (one-hot columns become fractional) - mention this when you report the imbalance ablation.

WHAT CHANGED vs v3  (each item answers a weakness a reviewer would raise)
  1. DATASETS      : CHURN2 (AUC = 1.000, leakage-like) removed. Now TELCO, CREDIT (UCI-350), BANK (bank churn), ADULT (UCI-2),
                     GERMAN (UCI-144), BREAST (sklearn, offline).  A leakage diagnostic (max single-feature AUC) is reported.
  2. ENCODING      : nominal columns are ONE-HOT encoded (v3 label-encoded them -> ordinal artefact, bad for LR).  SHAP values of
                     the dummy columns are SUMMED back to the original feature, so every stability metric is on original features.
  3. S_var         : importance-weighted CV (primary) -> no blow-up from near-zero features.  Feature-level CV kept as sensitivity.
  4. S_rank        : mean ALL-PAIRS Spearman (v3: consecutive pairs only) + Kendall's W + rank-biased overlap + top-k Jaccard
                     + Nogueira (2018) stability index of the top-k selection.
  5. S_perturb     : noise sweep sigma in {0.05,0.1,0.2} (--full adds 0.01); noise ONLY on continuous columns; primary sigma = 0.1.
                     Also a relative-sensitivity measure (Quantus / OpenXAI-style).
  6. COMPOSITE     : equal-weight mean (primary).  Dynamic weights (sum s^2/sum s, optimistic), geometric, harmonic, weakest-link are
                     reported as ablation, plus Dirichlet random-weight / random-lambda RANK-ACCEPTABILITY indices.
  7. PROTOCOL      : ONE protocol for every seed (v3 had Tier 1 / Tier 2 with different R and SHAP rows).
  8. BASELINES     : AUC-only, Kendall W, top-k Jaccard, Nogueira, RBO, sensitivity, feature-level S_var, old dynamic composite.
  9. STATISTICS    : Friedman + paired Wilcoxon (Holm) with mean difference and 95% CI; AUC-stability correlation both BETWEEN models
                     and WITHIN models across seeds (no pseudo-replication).
 10. EXTRAS        : R-convergence, imbalance ablation WITH stability, complexity/hyper-parameter sensitivity, variance decomposition
                     (data resampling vs model seed), collinearity-instability link, faithfulness (deletion test), KernelSHAP vs Tree,
                     SHAP-row sensitivity, VIF, and CatBoost as a 5th model.
 11. VALIDATION    : --validate = synthetic data with known ground truth: the score must rise with training size, fall with feature
                     correlation, and be related to agreement with the true importance (construct validity).
"""
import argparse, json, os, sys, time, warnings
from dataclasses import dataclass


def _ensure(pkgs):
    """pip-install optional packages only when they are missing (Kaggle / Colab).  Set STAB_NO_AUTOINSTALL=1 to disable."""
    if os.environ.get("STAB_NO_AUTOINSTALL"):
        return
    import importlib, subprocess
    for mod, pipname in pkgs:
        try:
            importlib.import_module(mod)
        except Exception:
            for extra in ([], ["--break-system-packages"]):
                try:
                    if subprocess.run([sys.executable, "-m", "pip", "install", "-q", pipname] + extra, timeout=900).returncode == 0:
                        break
                except Exception:
                    pass


_ensure([("openpyxl", "openpyxl"), ("catboost", "catboost"), ("imblearn", "imbalanced-learn"), ("statsmodels", "statsmodels"),
         ("ucimlrepo", "ucimlrepo"), ("kagglehub", "kagglehub")])
import numpy as np, pandas as pd
from scipy import stats
from scipy.stats import rankdata
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
import shap
from xgboost import XGBClassifier
import xgboost as xgb
from lightgbm import LGBMClassifier
try:
    from catboost import CatBoostClassifier, Pool
    HAS_CAT = True
except Exception:
    HAS_CAT = False

warnings.filterwarnings("ignore")
import socket
socket.setdefaulttimeout(float(os.environ.get("STAB_NET_TIMEOUT", 45)))        # a stuck download now raises an error (dataset is skipped) instead of hanging
import logging; logging.getLogger("shap").setLevel(logging.ERROR)

MODELS = ["RF", "RFR", "XGB", "LR", "LGBM"] + (["CAT"] if HAS_CAT else [])   # RFR = regularised RF (min_samples_leaf = 5)
DATASETS = ["TELCO", "CREDIT", "BANK", "ADULT", "GERMAN", "BREAST"]

CONFIG = dict(
    BASE_SEED=42, TEST_SIZE=0.20, MAX_ROWS=20000,
    N_SEEDS=10, R=20, SHAP_N=200,                        # DEFAULT = paper-grade seeds (10).  --full = R 30 / 500 rows / 4 noise levels
    NOISE_SIGMAS=[0.05, 0.1, 0.2], PRIMARY_SIGMA=0.1, N_NOISE=8, EPS=1e-8,
    LAMBDA_MAIN=0.5, LAMBDA_GRID=[round(x, 2) for x in np.linspace(0, 1, 21)], TOPK=5, RBO_P=0.9,
    N_DIRICHLET=10000,
    # reduced settings for the extras
    X_R=10, X_ROWS=150, X_NOISE=4,
    RF=dict(n_estimators=100, n_jobs=-1),
    RFR=dict(n_estimators=100, min_samples_leaf=5, n_jobs=-1),          # not part of the resume signature (older results stay valid)
    XGB=dict(n_estimators=100, max_depth=5, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, eval_metric="logloss", n_jobs=-1, verbosity=0),
    LGBM=dict(n_estimators=100, learning_rate=0.05, n_jobs=-1, verbose=-1),
    LR=dict(max_iter=1000),
    CAT=dict(iterations=100, learning_rate=0.05, depth=6, verbose=0, allow_writing_files=False),
    COMPLEXITY=dict(RF=("min_samples_leaf", [1, 5, 20]), XGB=("max_depth", [3, 5, 8]), LGBM=("num_leaves", [7, 31, 63]),
                    LR=("C", [0.01, 1.0, 100.0]), CAT=("depth", [4, 6, 8])),
    JOBS=1,
)


# ====================================================================================================== data
def _find(data_dir, fname, slug):
    if data_dir:
        for root, _, files in os.walk(data_dir):
            if fname in files:
                return os.path.join(root, fname)
    print(f"   [data] {fname} not found in --data-dir -> trying Kaggle download ({slug}); put the file in ./data to skip this", flush=True)
    import kagglehub
    return os.path.join(kagglehub.dataset_download(slug), fname)


def load_telco(d):
    df = pd.read_csv(_find(d, "WA_Fn-UseC_-Telco-Customer-Churn.csv", "blastchar/telco-customer-churn"))
    y = (df["Churn"].astype(str).str.strip() == "Yes").astype(int)
    X = df.drop(columns=["Churn", "customerID"])
    X["TotalCharges"] = pd.to_numeric(X["TotalCharges"], errors="coerce")        # 11 blank values -> imputed (train median) later
    return X, y.reset_index(drop=True)


def load_credit(d):
    """Default of Credit Card Clients (UCI id 350, 30000 rows). Order: local CSV -> UCI -> Kaggle copy."""
    def from_csv(path):
        df = pd.read_csv(path)
        tgt = [c for c in df.columns if "default" in str(c).lower()][0]
        y = df[tgt].astype(int).reset_index(drop=True)
        X = df.drop(columns=[tgt] + [c for c in df.columns if str(c).strip().upper() == "ID"])
        for c in ["SEX", "EDUCATION", "MARRIAGE"]:                                # nominal codes -> categorical (one-hot)
            if c in X.columns:
                X[c] = X[c].astype(int).astype(str)
        return X.reset_index(drop=True), y
    if d:
        for root, _, files in os.walk(d):
            if "UCI_Credit_Card.csv" in files:
                return from_csv(os.path.join(root, "UCI_Credit_Card.csv"))
    try:
        from ucimlrepo import fetch_ucirepo
        r = fetch_ucirepo(id=350)
        X = r.data.features.copy(); y = r.data.targets.iloc[:, 0].astype(int).reset_index(drop=True)
        X.columns = [str(c) for c in X.columns]                                   # UCI names are X1..X23
        ren = {"X1": "LIMIT_BAL", "X2": "SEX", "X3": "EDUCATION", "X4": "MARRIAGE", "X5": "AGE"}
        ren.update({f"X{6 + i}": f"PAY_{i}" for i in range(6)}); ren.update({f"X{12 + i}": f"BILL_AMT{i + 1}" for i in range(6)})
        ren.update({f"X{18 + i}": f"PAY_AMT{i + 1}" for i in range(6)}); X = X.rename(columns=ren)
        for c in ["SEX", "EDUCATION", "MARRIAGE"]:
            if c in X.columns:
                X[c] = X[c].astype(int).astype(str)
        return X.reset_index(drop=True), y
    except Exception as e:
        print(f"   [CREDIT] UCI download failed ({type(e).__name__}); trying Kaggle copy ...", flush=True)
        import kagglehub
        return from_csv(os.path.join(kagglehub.dataset_download("uciml/default-of-credit-card-clients-dataset"), "UCI_Credit_Card.csv"))


def load_bank(d):
    """Bank customer churn (Churn_Modelling.csv, 10000 rows, target Exited)."""
    df = pd.read_csv(_find(d, "Churn_Modelling.csv", "shrutimechlearn/churn-modelling"))
    y = df["Exited"].astype(int).reset_index(drop=True)
    X = df.drop(columns=["Exited", "RowNumber", "CustomerId", "Surname"], errors="ignore")
    return X.reset_index(drop=True), y


def _uci_or_openml(uci_id, openml_name, openml_version=None):
    try:
        from ucimlrepo import fetch_ucirepo
        r = fetch_ucirepo(id=uci_id)
        return r.data.features.copy().reset_index(drop=True), r.data.targets.iloc[:, 0].reset_index(drop=True)
    except Exception as e:
        print(f"   [{openml_name}] UCI failed ({type(e).__name__}); trying OpenML ...", flush=True)
        from sklearn.datasets import fetch_openml
        b = fetch_openml(openml_name, version=openml_version, as_frame=True, parser="auto")
        return b.data.reset_index(drop=True), b.target.reset_index(drop=True)


def load_adult(d):
    if d:
        for root, _, files in os.walk(d):
            if "adult.csv" in files:
                df = pd.read_csv(os.path.join(root, "adult.csv"), na_values="?", skipinitialspace=True)
                tgt = [c for c in df.columns if c.lower() in ("income", "class", "target")][0]
                return df.drop(columns=[tgt]), df[tgt].astype(str).str.strip().str.startswith(">50K").astype(int)
    X, t = _uci_or_openml(2, "adult", 2)
    X = X.replace("?", np.nan)
    return X, t.astype(str).str.strip().str.startswith(">50K").astype(int)


def load_german(d):
    """German credit (1000 rows).  Local files first (UCI raw `german.data`, or a Kaggle csv with a Risk/class column), then UCI / OpenML."""
    if d:
        for root, _, files in os.walk(d):
            for fn in files:
                low, p = fn.lower(), os.path.join(root, fn)
                if low == "german.data":                                       # UCI raw file: space separated, 21 columns, last = 1 good / 2 bad
                    df = pd.read_csv(p, sep=r"\s+", header=None)
                    return df.iloc[:, :-1].copy(), (df.iloc[:, -1] == 2).astype(int).reset_index(drop=True)
                if low in ("german_credit_data.csv", "german.csv", "credit_g.csv", "credit-g.csv"):
                    df = pd.read_csv(p)
                    df = df.drop(columns=[c for c in df.columns if str(c).lower().startswith("unnamed")])
                    tgt = [c for c in df.columns if str(c).lower() in ("risk", "class", "target", "credit_risk")]
                    if tgt:
                        t = df[tgt[0]].astype(str).str.strip().str.lower()
                        return df.drop(columns=tgt[0]).reset_index(drop=True), t.isin(["bad", "2"]).astype(int).reset_index(drop=True)
    X, t = _uci_or_openml(144, "credit-g", 1)
    t = t.astype(str).str.strip().str.lower()
    return X, t.isin(["2", "bad"]).astype(int)                                    # 1 = bad credit risk


def load_breast(d):
    from sklearn.datasets import load_breast_cancer
    X, y = load_breast_cancer(return_X_y=True, as_frame=True)
    return X.reset_index(drop=True), (1 - y).reset_index(drop=True)               # 1 = malignant


def load_demo(name, n=2500):
    """Synthetic MIXED data (numeric + binary + nominal) so that the one-hot / grouping code path is exercised."""
    seed = {"TELCO": 1, "CREDIT": 2, "BANK": 3, "ADULT": 4, "GERMAN": 5, "BREAST": 6}.get(name, 0)
    rng = np.random.default_rng(seed)
    nn = 6; Xn = rng.normal(size=(n, nn)); Xn[:, 1] = 0.7 * Xn[:, 0] + 0.3 * rng.normal(size=n)
    b = (rng.random((n, 2)) < 0.4).astype(int)
    cats = {f"cat{j}": rng.choice(list("abcd")[: 2 + j], size=n) for j in range(3)}
    z = 1.2 * Xn[:, 0] - 0.8 * Xn[:, 2] + 0.6 * Xn[:, 3] + 0.9 * b[:, 0] + 0.7 * (cats["cat0"] == "a") + 0.5 * rng.normal(size=n) - 0.4
    y = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    X = pd.DataFrame(Xn, columns=[f"num{i}" for i in range(nn)])
    X["bin0"], X["bin1"] = b[:, 0], b[:, 1]
    for k, v in cats.items():
        X[k] = v
    X.loc[rng.random(n) < 0.03, "num4"] = np.nan                                   # missing values
    return X, pd.Series(y)


LOADERS = {"TELCO": load_telco, "CREDIT": load_credit, "BANK": load_bank, "ADULT": load_adult, "GERMAN": load_german, "BREAST": load_breast}


def _subsample(X, y, max_rows, seed=0):
    if max_rows and len(y) > max_rows:
        idx, _ = train_test_split(np.arange(len(y)), train_size=max_rows, stratify=y.values, random_state=seed)
        idx = np.sort(idx)
        return X.iloc[idx].reset_index(drop=True), y.iloc[idx].reset_index(drop=True)
    return X.reset_index(drop=True), y.reset_index(drop=True)


@dataclass
class Split:
    Xtr: np.ndarray; ytr: np.ndarray; Xte: np.ndarray; yte: np.ndarray
    groups: list; names: list; cont_idx: np.ndarray


def make_split(X, y, seed, test_size=None):
    """80/20 stratified split.  Imputation, z-scoring and one-hot fitting use the TRAIN part only.
    One-hot dummy columns of one original feature form a GROUP; SHAP values are summed over the group later."""
    idx_tr, idx_te = train_test_split(np.arange(len(y)), test_size=test_size or CONFIG["TEST_SIZE"], stratify=y.values, random_state=seed)
    tr, te = X.iloc[idx_tr], X.iloc[idx_te]
    cat = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    num = [c for c in X.columns if c not in cat]
    parts_tr, parts_te, groups, names, cont = [], [], [], [], []
    if num:
        med = tr[num].astype(float).median()
        Ntr = tr[num].astype(float).fillna(med).values; Nte = te[num].astype(float).fillna(med).values
        sc = StandardScaler().fit(Ntr); parts_tr.append(sc.transform(Ntr)); parts_te.append(sc.transform(Nte))
        for i, c in enumerate(num):
            groups.append([i]); names.append(c)
            if tr[c].nunique() > 10:
                cont.append(i)
    col = len(num)
    if cat:
        Ctr = tr[cat].astype(object).where(tr[cat].notna(), "missing").astype(str)
        Cte = te[cat].astype(object).where(te[cat].notna(), "missing").astype(str)
        try:
            enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(Ctr)
        except TypeError:
            enc = OneHotEncoder(handle_unknown="ignore", sparse=False).fit(Ctr)
        parts_tr.append(enc.transform(Ctr)); parts_te.append(enc.transform(Cte))
        for c, cats in zip(cat, enc.categories_):
            groups.append(list(range(col, col + len(cats)))); names.append(c); col += len(cats)
    return Split(np.hstack(parts_tr), y.values[idx_tr], np.hstack(parts_te), y.values[idx_te], groups, names, np.array(cont, int))


def gsum(sv, groups):
    """Sum SHAP values of the dummy columns of one original feature (rows x original features)."""
    return np.column_stack([sv[:, g].sum(1) for g in groups])


# ====================================================================================================== models / SHAP
def make_model(name, seed, imb="none", inner=None, ov=None, ytr=None):
    ov = ov or {}; cw = "balanced" if imb == "cw" else None
    if name in ("RF", "RFR"):
        kw = {**CONFIG[name], **ov}; kw.update({"n_jobs": inner} if inner else {})
        return RandomForestClassifier(random_state=seed, class_weight=cw, **kw)
    if name == "XGB":
        kw = {**CONFIG["XGB"], **ov}; kw.update({"n_jobs": inner} if inner else {})
        if cw and ytr is not None:
            kw["scale_pos_weight"] = float((ytr == 0).sum() / max((ytr == 1).sum(), 1))
        return XGBClassifier(random_state=seed, **kw)
    if name == "LGBM":
        kw = {**CONFIG["LGBM"], **ov}; kw.update({"n_jobs": inner} if inner else {})
        return LGBMClassifier(random_state=seed, class_weight=cw, **kw)
    if name == "LR":
        return LogisticRegression(random_state=seed, class_weight=cw, **{**CONFIG["LR"], **ov})
    if name == "CAT":
        kw = {**CONFIG["CAT"], **ov}; kw["thread_count"] = inner or -1
        return CatBoostClassifier(random_seed=seed, auto_class_weights="Balanced" if cw else None, **kw)
    raise ValueError(name)


def fit_model(name, seed, X, y, imb="none", inner=None, ov=None):
    if imb == "smote":                                                           # applied to the training sample only
        from imblearn.over_sampling import SMOTE
        X, y = SMOTE(random_state=seed).fit_resample(X, y)
    return make_model(name, seed, imb, inner, ov, y).fit(X, y)


def shap_matrix(model, name, X, bg, explainer="exact", kcfg=None):
    """SHAP values of class 1 on the ENCODED columns, shape (rows, encoded features)."""
    if explainer == "kernel":
        k = kcfg
        ex = shap.KernelExplainer(lambda d: model.predict_proba(d)[:, 1], shap.kmeans(bg, k["background"]))
        sv = ex.shap_values(X, nsamples=k["nsamples"], silent=True)
    elif name == "XGB":
        sv = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)[:, :-1]   # exact TreeSHAP computed by XGBoost
    elif name == "LGBM":
        sv = model.booster_.predict(X, pred_contrib=True)[:, :-1]                      # exact TreeSHAP computed by LightGBM
    elif name == "CAT":
        sv = model.get_feature_importance(Pool(X), type="ShapValues")[:, :-1]
    elif name == "LR":
        sv = shap.LinearExplainer(model, shap.maskers.Independent(bg, max_samples=len(bg))).shap_values(X)
    else:
        sv = shap.TreeExplainer(model).shap_values(X, check_additivity=False)
    if isinstance(sv, list):
        sv = sv[1] if len(sv) == 2 else sv[0]
    sv = np.asarray(sv)
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    assert sv.shape == X.shape, f"unexpected SHAP shape {sv.shape} for input {X.shape}"
    return sv


# ====================================================================================================== stability components
def s_var_weighted(imps, eps):
    """PRIMARY.  CV of each feature's importance, weighted by the feature's share of total importance
    (== total sd / total mean for positive importances) -> insensitive to near-zero-importance features."""
    mu, sd = imps.mean(0), imps.std(0, ddof=1)
    w = mu / (mu.sum() + eps)
    return float(np.exp(-(w * sd / (mu + eps)).sum()))


def s_var_feature(imps, eps):
    """Sensitivity.  Unweighted mean CV over features (v3 definition)."""
    mu, sd = imps.mean(0), imps.std(0, ddof=1)
    return float(np.exp(-(sd / (np.abs(mu) + eps)).mean()))


def rbo(a, b, p):
    """Rank-biased overlap (top-weighted), truncated at full depth and normalised so identical lists give 1."""
    D = len(a); s = 0.0
    for d in range(1, D + 1):
        s += p ** (d - 1) * len(set(a[:d]) & set(b[:d])) / d
    return (1 - p) * s / (1 - p ** D)


def rank_stats(imps, k, rng):
    R, F = imps.shape
    ranks = np.vstack([rankdata(r) for r in imps]); ok = ranks.std(1) > 0; n_ok = int(ok.sum())
    rho = np.array([])
    if n_ok >= 2:
        C = np.corrcoef(ranks[ok]); rho = C[np.triu_indices(n_ok, 1)]
    raw = float(rho.mean()) if len(rho) else 0.0
    nan_frac = float(1 - n_ok * (n_ok - 1) / max(R * (R - 1), 1))
    Rj = ranks.sum(0); W = float(12 * ((Rj - Rj.mean()) ** 2).sum() / (R ** 2 * (F ** 3 - F))) if F > 2 else np.nan
    kk = int(min(k, max(1, F // 2)))
    order = [np.argsort(-v, kind="stable") for v in imps]
    tops = [set(o[:kk]) for o in order]
    pairs = [(a, b) for a in range(R) for b in range(a + 1, R)]
    jac = float(np.mean([len(tops[a] & tops[b]) / len(tops[a] | tops[b]) for a, b in pairs]))
    sub = [pairs[i] for i in rng.choice(len(pairs), min(60, len(pairs)), replace=False)]
    rb = float(np.mean([rbo(list(order[a]), list(order[b]), CONFIG["RBO_P"]) for a, b in sub]))
    Z = np.zeros((R, F)); [Z[r].__setitem__(list(tops[r]), 1) for r in range(R)]
    pf = Z.mean(0); s2 = R / (R - 1) * pf * (1 - pf); q = kk / F
    nog = float(1 - s2.mean() / (q * (1 - q))) if 0 < q < 1 else np.nan             # Nogueira et al. (2018, JMLR)
    return dict(S_rank=max(0.0, raw), Rho_raw=raw, Rho_nan_frac=nan_frac, Kendall_W=W, TopK_Jaccard=jac, RBO=rb, Nogueira=nog)


def perturb_metrics(base_sv, pert_list, eps):
    a, b, c = [], [], []
    bi = np.abs(base_sv).mean(0); bn = np.linalg.norm(base_sv)
    for sv in pert_list:
        im = np.abs(sv).mean(0)
        a.append(min(1.0, max(0.0, 1 - np.abs(bi - im).sum() / (bi.sum() + eps))))               # importance level (primary)
        b.append(min(1.0, max(0.0, 1 - np.abs(base_sv - sv).sum() / (np.abs(base_sv).sum() + eps))))   # instance level
        c.append(np.linalg.norm(base_sv - sv) / (bn + eps))                                       # relative sensitivity (lower = better)
    return float(np.mean(a)), float(np.mean(b)), float(np.mean(c))


def composites(s):
    s = np.asarray(s, float); s = np.clip(s[~np.isnan(s)], 1e-6, 1.0)
    return dict(S_final=float(s.mean()), S_geo=float(np.exp(np.log(s).mean())), S_harm=float(len(s) / (1 / s).sum()),
                S_min=float(s.min()), S_dyn=float((s * s).sum() / s.sum()))


def metrics_from(res, rng):
    eps = CONFIG["EPS"]; imps = res["imps"]
    m = dict(S_var=s_var_weighted(imps, eps), S_var_feature=s_var_feature(imps, eps), **rank_stats(imps, CONFIG["TOPK"], rng))
    sp = np.nan
    if res["pert"]:
        for sg, lst in res["pert"].items():
            a, b, c = perturb_metrics(res["base_sv"], lst, eps)
            m[f"S_perturb_s{sg}"] = a
            if abs(sg - CONFIG["PRIMARY_SIGMA"]) < 1e-12:
                sp, m["S_perturb_instance"], m["Sens_rel"] = a, b, c
        if np.isnan(sp):                                                             # primary sigma not in the sweep -> use the middle one
            sg = sorted(res["pert"])[len(res["pert"]) // 2]; sp = m[f"S_perturb_s{sg}"]
    m["S_perturb"] = sp
    m.update(composites([m["S_var"], m["S_rank"], m["S_perturb"]]))
    return m


# ====================================================================================================== explanation runs
def _boot_task(name, Xtr, ytr, bi, mseed, Xs, bg, groups, imb, ov, inner, explainer, kcfg):
    mb = fit_model(name, mseed, Xtr[bi], ytr[bi], imb, inner, ov)
    return np.abs(gsum(shap_matrix(mb, name, Xs, bg, explainer, kcfg), groups)).mean(0)


def _noise_task(model, name, items, bg, groups, explainer, kcfg):
    return [(sg, gsum(shap_matrix(model, name, Xp, bg, explainer, kcfg), groups)) for sg, Xp in items]


def _run_tasks(fn, arglist, J, label, T0):
    n = len(arglist)
    if J <= 1:
        it = (fn(*a) for a in arglist)
    else:
        from joblib import Parallel, delayed
        try:
            it = Parallel(n_jobs=J, return_as="generator")(delayed(fn)(*a) for a in arglist)
        except TypeError:
            it = iter(Parallel(n_jobs=J)(delayed(fn)(*a) for a in arglist))
    out = []
    for k, r in enumerate(it):
        out.append(r)
        if (k + 1) % 10 == 0 or k + 1 == n:
            print(f"      {label} {k + 1}/{n} ({time.time() - T0:.0f}s)", flush=True)
    return out


def explain(name, sp, seed, R, rows, imb="none", mode="both", ov=None, explainer="exact", n_noise=None, sigmas=None, kcfg=None):
    """R re-trainings (bootstrap data and/or model seed) -> R x F importance matrix on ORIGINAL features, plus
    base-model SHAP and SHAP under Gaussian noise (continuous columns only).
    mode: 'both' (main) | 'data' (bootstrap, fixed model seed) | 'model' (full data, different model seeds)."""
    T0 = time.time(); J = max(1, int(CONFIG.get("JOBS", 1))); inner = 1 if J > 1 else None
    rng = np.random.default_rng(seed); n = len(sp.Xtr)
    Xs = sp.Xtr[rng.choice(n, size=min(rows, n), replace=False)]
    bg = sp.Xtr[rng.choice(n, size=min(1000, n), replace=False)]
    base = fit_model(name, seed, sp.Xtr, sp.ytr, imb, None, ov)
    base_sv = gsum(shap_matrix(base, name, Xs, bg, explainer, kcfg), sp.groups)
    boots = [rng.integers(0, n, n) if mode in ("both", "data") else np.arange(n) for _ in range(R)]
    mseeds = [seed + 1000 + b if mode in ("both", "model") else seed for b in range(R)]
    sigmas = CONFIG["NOISE_SIGMAS"] if sigmas is None else sigmas; nn = n_noise or CONFIG["N_NOISE"]
    items = []
    for sg in sigmas:
        for _ in range(nn):
            Xp = Xs.copy()
            if len(sp.cont_idx):
                Xp[:, sp.cont_idx] += rng.normal(0, sg, (len(Xs), len(sp.cont_idx)))
            items.append((sg, Xp))
    imps = np.vstack(_run_tasks(_boot_task, [(name, sp.Xtr, sp.ytr, boots[b], mseeds[b], Xs, bg, sp.groups, imb, ov, inner, explainer, kcfg)
                                             for b in range(R)], J, f"{name} retrain", T0))
    pert = {}
    if items:
        chunks = [c for c in np.array_split(np.arange(len(items)), min(J, len(items))) if len(c)]
        parts = _run_tasks(_noise_task, [(base, name, [items[i] for i in c], bg, sp.groups, explainer, kcfg) for c in chunks], J, f"{name} noise", T0)
        for p in parts:
            for sg, sv in p:
                pert.setdefault(sg, []).append(sv)
    return dict(imps=imps, base_sv=base_sv, pert=pert, model=base)


def faithfulness(res, sp, rng, K=5, n_rand=5):
    """Deletion test on the TEST set: replace the top-k features (by |SHAP|) by their training mean, measure the AUC drop,
    compare with deleting random features.  Gap > 0  => the explanation points to features the model really uses."""
    imp = np.abs(res["base_sv"]).mean(0); order = np.argsort(-imp); F = len(sp.groups); K = min(K, F - 1)
    mean_tr = sp.Xtr.mean(0); model = res["model"]
    full = roc_auc_score(sp.yte, model.predict_proba(sp.Xte)[:, 1])
    def drop(feats):
        Xm = sp.Xte.copy()
        for f in feats:
            Xm[:, sp.groups[f]] = mean_tr[sp.groups[f]]
        return full - roc_auc_score(sp.yte, model.predict_proba(Xm)[:, 1])
    top = np.mean([drop(order[:k]) for k in range(1, K + 1)])
    rnd = np.mean([np.mean([drop(p[:k]) for k in range(1, K + 1)]) for p in (rng.permutation(F) for _ in range(n_rand))])
    return float(top), float(rnd), float(top - rnd)


def run_one(ds, name, X, y, seed):
    t0 = time.time(); sp = make_split(X, y, seed)
    res = explain(name, sp, seed, CONFIG["R"], CONFIG["SHAP_N"])
    rng = np.random.default_rng(seed)
    auc = roc_auc_score(sp.yte, res["model"].predict_proba(sp.Xte)[:, 1]); t_total = time.time() - t0
    m = metrics_from(res, rng); ft, fr, fg = faithfulness(res, sp, rng)
    lam = CONFIG["LAMBDA_MAIN"]
    row = dict(Dataset=ds, Model=name, Seed=seed, AUC=auc, **m, Faith_top=ft, Faith_random=fr, Faith_gap=fg,
               Tradeoff=auc + lam * m["S_final"], Tradeoff_geo=auc + lam * m["S_geo"], Tradeoff_min=auc + lam * m["S_min"],
               Tradeoff_dyn=auc + lam * m["S_dyn"], Total_Time=t_total)
    return row, res["imps"], sp


# ====================================================================================================== analysis
def ci95(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return np.nan, np.nan
    h = stats.sem(x) * stats.t.ppf(0.975, len(x) - 1)
    return x.mean() - h, x.mean() + h


SUMMARY_COLS = ["AUC", "S_var", "S_rank", "S_perturb", "S_final", "Tradeoff", "TopK_Jaccard", "Kendall_W", "RBO", "Nogueira", "Sens_rel", "Faith_gap", "Total_Time"]


def summarise(df):
    out = []
    for (ds, m), g in df.groupby(["Dataset", "Model"], sort=False):
        r = dict(Dataset=ds, Model=m, n_seeds=len(g))
        for c in SUMMARY_COLS:
            if c in g:
                lo, hi = ci95(g[c]); r.update({c + "_mean": g[c].mean(), c + "_std": g[c].std(ddof=1), c + "_ci_lo": lo, c + "_ci_hi": hi})
        out.append(r)
    return pd.DataFrame(out)


def mean_table(df):
    return df.groupby(["Dataset", "Model"], sort=False).mean(numeric_only=True).reset_index()


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); res = np.empty_like(p); run = 0.0
    for k, i in enumerate(o):
        run = max(run, min(1.0, (len(p) - k) * p[i])); res[i] = run
    return res


def stat_tests(df):
    rows = []
    for ds, g in df.groupby("Dataset", sort=False):
        ms = [m for m in MODELS if m in set(g.Model)]
        if g.Seed.nunique() < 3 or len(ms) < 3:
            continue
        for c in ["AUC", "S_final", "Tradeoff"]:
            P = g.pivot(index="Seed", columns="Model", values=c)[ms]
            s, p = stats.friedmanchisquare(*[P[m].values for m in ms])
            rows.append(dict(Dataset=ds, Test="Friedman (blocks = seeds)", Metric=c, Pair=f"{len(ms)} models", Mean_diff=np.nan, CI_lo=np.nan, CI_hi=np.nan, Statistic=s, p=p, p_holm=np.nan, Cohen_dz=np.nan))
            if c == "AUC":
                continue
            tmp, ps, pts = [], [], []
            for i, a in enumerate(ms):
                for b in ms[i + 1:]:
                    d = (P[a] - P[b]).values; lo, hi = ci95(d)
                    p = 1.0 if np.allclose(d, 0) else stats.wilcoxon(P[a], P[b]).pvalue
                    sd = d.std(ddof=1)
                    pt = 1.0 if (np.allclose(d, 0) or not sd > 0) else stats.ttest_rel(P[a], P[b]).pvalue
                    tmp.append(dict(Dataset=ds, Test="Wilcoxon signed-rank (paired over seeds)", Metric=c, Pair=f"{a} vs {b}", Mean_diff=d.mean(),
                                    CI_lo=lo, CI_hi=hi, Statistic=np.nan, p=p, Cohen_dz=d.mean() / sd if sd > 0 else np.nan, Min_possible_p=2.0 / 2 ** len(d))); ps.append(p); pts.append(pt)
            for r, ph, pth, pt in zip(tmp, holm(ps), holm(pts), pts):
                r["p_holm"] = ph; r["p_ttest"] = pt; r["p_ttest_holm"] = pth; rows.append(r)
    return pd.DataFrame(rows)


NEMENYI_Q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}


def nemenyi_table(mt):
    """Demsar-style comparison ACROSS datasets (blocks = datasets): average rank, Friedman p, Nemenyi critical difference (alpha = .05)."""
    rows = []
    for metric in ["AUC", "S_final", "Tradeoff"]:
        P = mt.pivot(index="Dataset", columns="Model", values=metric).dropna()
        N, k = P.shape
        if N < 3 or k < 3 or k not in NEMENYI_Q05:
            continue
        avg = P.rank(axis=1, ascending=False).mean(); p = stats.friedmanchisquare(*[P[m].values for m in P.columns])[1]
        cd = NEMENYI_Q05[k] * np.sqrt(k * (k + 1) / (6.0 * N))
        for m in P.columns:
            rows.append(dict(Metric=metric, Model=m, Avg_rank_1_is_best=avg[m], Critical_difference=cd, Friedman_p_across_datasets=p, N_datasets=N,
                             Not_significantly_worse_than_best=bool(avg[m] - avg.min() < cd)))
    return pd.DataFrame(rows)


def selection_change_table(mt):
    """Does adding stability change WHICH model you would pick (vs AUC only)?"""
    rows = []
    for ds, g in mt.groupby("Dataset", sort=False):
        a, t = g.loc[g.AUC.idxmax(), "Model"], g.loc[g.Tradeoff.idxmax(), "Model"]
        rows.append(dict(Dataset=ds, Best_by_AUC=a, Best_by_T=t, Best_by_stability=g.loc[g.S_final.idxmax(), "Model"], Winner_changes=bool(a != t),
                         Kendall_tau_AUC_vs_T=stats.kendalltau(g.AUC, g.Tradeoff)[0]))
    d = pd.DataFrame(rows)
    if len(d):
        d = pd.concat([d, pd.DataFrame([dict(Dataset="SUMMARY", Best_by_AUC="", Best_by_T="", Best_by_stability="",
                                             Winner_changes=f"{int(d.Winner_changes.sum())}/{len(d)} datasets", Kendall_tau_AUC_vs_T=d.Kendall_tau_AUC_vs_T.mean())])])
    return d


def metric_agreement(mt):
    """Kendall tau between the model rankings produced by different stability metrics (averaged over datasets)."""
    cols = {"S_final": 1, "S_var_feature": 1, "Kendall_W": 1, "RBO": 1, "TopK_Jaccard": 1, "Nogueira": 1, "Sens_rel": -1}
    mats = []
    for ds, g in mt.groupby("Dataset", sort=False):
        X = pd.DataFrame({k: g.set_index("Model")[k] * v for k, v in cols.items() if k in g and g[k].notna().all()})
        mats.append(X.corr(method="kendall"))
    if not mats:
        return pd.DataFrame()
    m = pd.concat(mats).groupby(level=0).mean(); order = [c for c in cols if c in m.index]
    return m.loc[order, order].reset_index().rename(columns={"index": "Metric"})


def lambda_analysis(mt):
    rows, cross, leaders = [], [], []
    for ds, g in mt.groupby("Dataset", sort=False):
        a = g.set_index("Model")["AUC"]; s = g.set_index("Model")["S_final"]
        for lam in CONFIG["LAMBDA_GRID"]:
            T = (a + lam * s).sort_values(ascending=False)
            rows.append(dict(Dataset=ds, Lambda=lam, Ranking=" > ".join(T.index), Best=T.index[0], **{f"T_{m}": T[m] for m in T.index}))
        ms = list(a.index)
        for i in ms:
            for j in ms:
                if i < j and s[i] != s[j]:
                    x = (a[j] - a[i]) / (s[i] - s[j])
                    if 0 < x < 1:
                        cross.append(dict(Dataset=ds, Pair=f"{i} / {j}", Lambda_crossover=x))
    lt = pd.DataFrame(rows)
    for ds, g in lt.groupby("Dataset", sort=False):
        cur = None
        for _, r in g.sort_values("Lambda").iterrows():
            if r.Best != cur:
                leaders.append(dict(Dataset=ds, Leader=r.Best, From_lambda=r.Lambda)); cur = r.Best
    return lt, pd.DataFrame(cross), pd.DataFrame(leaders)


def pareto_table(df, mt):
    def nd(g):
        return {r.Model: not ((g.AUC >= r.AUC) & (g.S_final >= r.S_final) & ((g.AUC > r.AUC) | (g.S_final > r.S_final))).any() for r in g.itertuples()}
    freq = {}
    for (ds, seed), g in df.groupby(["Dataset", "Seed"]):
        for m, f in nd(g).items():
            freq.setdefault((ds, m), []).append(f)
    rows = []
    for ds, g in mt.groupby("Dataset", sort=False):
        flags = nd(g)
        for r in g.itertuples():
            dom = g[(g.AUC >= r.AUC) & (g.S_final >= r.S_final) & ((g.AUC > r.AUC) | (g.S_final > r.S_final))]
            rows.append(dict(Dataset=ds, Model=r.Model, AUC=r.AUC, S_final=r.S_final, Pareto_optimal_on_mean=flags[r.Model],
                             Pareto_frequency_over_seeds=float(np.mean(freq[(ds, r.Model)])), Dominated_by=",".join(dom.Model)))
    return pd.DataFrame(rows)


def rank_acceptability(mt):
    """Share of random weight vectors (Dirichlet(1,1,1) over S_var, S_rank, S_perturb) -- and random lambda -- for which a model has rank r."""
    rng = np.random.default_rng(0); rows = []; N = CONFIG["N_DIRICHLET"]
    for ds, g in mt.groupby("Dataset", sort=False):
        comp = g[["S_var", "S_rank", "S_perturb"]].values; auc = g.AUC.values; ms = list(g.Model); M = len(ms)
        W = rng.dirichlet(np.ones(3), N); S = W @ comp.T
        for scheme, lam in (("random weights, lambda=%.1f" % CONFIG["LAMBDA_MAIN"], np.full((N, 1), CONFIG["LAMBDA_MAIN"])),
                            ("random weights, random lambda", rng.random((N, 1)))):
            T = auc[None, :] + lam * S; rk = (-T).argsort(1).argsort(1)
            for j, m in enumerate(ms):
                rows.append(dict(Dataset=ds, Scheme=scheme, Model=m, **{f"P_rank{r + 1}": float((rk[:, j] == r).mean()) for r in range(M)}))
    return pd.DataFrame(rows)


def baseline_table(mt):
    defs = [("Proposed T = AUC + lambda*S_final", "Tradeoff", 1), ("AUC only", "AUC", 1), ("Kendall W only", "Kendall_W", 1),
            ("Top-k Jaccard only", "TopK_Jaccard", 1), ("Nogueira index only", "Nogueira", 1), ("RBO only", "RBO", 1),
            ("Sensitivity only (lower = better)", "Sens_rel", -1), ("Feature-level S_var only (v3)", "S_var_feature", 1),
            ("AUC + lambda*S_dyn (v3 composite)", "Tradeoff_dyn", 1)]
    rows = []
    for ds, g in mt.groupby("Dataset", sort=False):
        ref = g.set_index("Model")["Tradeoff"]
        for lab, col, sgn in defs:
            if col not in g or g[col].isna().all():
                continue
            v = g.set_index("Model")[col] * sgn
            tau = stats.kendalltau(ref.loc[v.index], v)[0]
            rows.append(dict(Dataset=ds, Criterion=lab, Ranking=" > ".join(v.sort_values(ascending=False).index), Kendall_tau_vs_proposed=tau))
    return pd.DataFrame(rows)


def correlation_table(df, mt):
    rows = []
    for ds, g in mt.groupby("Dataset", sort=False):
        r, p = stats.pearsonr(g.AUC, g.S_final) if len(g) > 2 else (np.nan, np.nan); rs, ps = stats.spearmanr(g.AUC, g.S_final)
        rows.append(dict(Dataset=ds, Scope=f"BETWEEN models (seed means, n={len(g)})", Pearson_r=r, Pearson_p=p, Spearman_rho=rs, Spearman_p=ps))
        h = df[df.Dataset == ds].copy()
        if h.Seed.nunique() >= 4:
            h["a"] = h.AUC - h.groupby("Model").AUC.transform("mean"); h["s"] = h.S_final - h.groupby("Model").S_final.transform("mean")
            if h.a.std() > 0 and h.s.std() > 0:
                r, p = stats.pearsonr(h.a, h.s); rs, ps = stats.spearmanr(h.a, h.s)
                rows.append(dict(Dataset=ds, Scope=f"WITHIN models across seeds (demeaned, n={len(h)})", Pearson_r=r, Pearson_p=p, Spearman_rho=rs, Spearman_p=ps))
            per = [stats.spearmanr(s_[["AUC"]].values.ravel(), s_["S_final"].values)[0] for _, s_ in h.groupby("Seed") if len(s_) > 2]
            rows.append(dict(Dataset=ds, Scope="per-seed rho across models: mean (fraction < 0 in Pearson_p col)", Pearson_r=np.nan, Pearson_p=float(np.mean(np.array(per) < 0)),
                             Spearman_rho=float(np.nanmean(per)), Spearman_p=np.nan))
    import re
    zs, ws = [], []
    for r in rows:
        if str(r["Scope"]).startswith("WITHIN") and abs(r["Pearson_r"]) < 0.999:
            n = int(re.search(r"n=(\d+)", r["Scope"]).group(1)); nm = df[df.Dataset == r["Dataset"]].Model.nunique()
            zs.append(np.arctanh(r["Pearson_r"])); ws.append(max(n - 3 - (nm - 1), 1))
    if len(zs) >= 2:
        zb = float(np.average(zs, weights=ws)); se = 1 / np.sqrt(sum(ws))
        rows.append(dict(Dataset="ALL", Scope=f"WITHIN models, Fisher-z meta-analysis over {len(zs)} datasets", Pearson_r=float(np.tanh(zb)),
                         Pearson_p=float(2 * (1 - stats.norm.cdf(abs(zb) / se))), Spearman_rho=np.nan, Spearman_p=np.nan))
    return pd.DataFrame(rows)


def composite_ablation(df):
    rows = []
    for (ds, seed), g in df.groupby(["Dataset", "Seed"]):
        g = g.set_index("Model")
        r = dict(Dataset=ds, Seed=seed, Best_equal=g.Tradeoff.idxmax(), Best_geo=g.Tradeoff_geo.idxmax(), Best_min=g.Tradeoff_min.idxmax(),
                 Best_dyn=g.Tradeoff_dyn.idxmax(), Best_AUC=g.AUC.idxmax())
        for k in ["geo", "min", "dyn"]:
            r[f"Tau_equal_vs_{k}"] = stats.kendalltau(g.Tradeoff, g[f"Tradeoff_{k}"])[0]
        rows.append(r)
    return pd.DataFrame(rows)


def convergence_table(store):
    eps = CONFIG["EPS"]; rng = np.random.default_rng(0); rows = []
    for (ds, m), imps in store.items():
        R = len(imps)
        for r in sorted({x for x in (5, 8, 10, 15, 20, 30, 40, 50) if x <= R} | {R}):
            rs = rank_stats(imps[:r], CONFIG["TOPK"], rng)
            rows.append(dict(Dataset=ds, Model=m, R=r, S_var=s_var_weighted(imps[:r], eps), S_rank=rs["S_rank"], Kendall_W=rs["Kendall_W"]))
    return pd.DataFrame(rows)


# ====================================================================================================== extras
def vif_table(datasets, splits):
    try:
        from statsmodels.stats.outliers_influence import variance_inflation_factor as vif
        from statsmodels.tools.tools import add_constant
    except Exception:
        return pd.DataFrame(), pd.DataFrame()
    out = []
    for ds, sp in splits.items():
        ci = sp.cont_idx
        if len(ci) < 2:
            continue
        Z = add_constant(sp.Xtr[:, ci][:20000])
        out += [dict(Dataset=ds, Feature=sp.names[ci[i]], VIF=vif(Z, i + 1)) for i in range(len(ci))]
    t = pd.DataFrame(out)
    return t, t.groupby("Dataset").agg(Max_VIF=("VIF", "max"), n_VIF_gt_10=("VIF", lambda s: int((s > 10).sum()))).reset_index()


def feature_instability(store, splits):
    """Per-feature CV of importance (seed-42 retrainings) vs the feature's max |Spearman correlation| with any other feature."""
    rows = []
    for (ds, m), imps in store.items():
        sp = splits[ds]; F = len(sp.groups)
        C = np.nan_to_num(np.abs(pd.DataFrame(sp.Xtr).corr(method="spearman").values))
        mc = np.zeros(F)
        for i in range(F):
            oth = [j for j in range(F) if j != i]
            mc[i] = max(C[np.ix_(sp.groups[i], sp.groups[j])].max() for j in oth)
        mu, sd = imps.mean(0), imps.std(0, ddof=1)
        for i in range(F):
            rows.append(dict(Dataset=ds, Model=m, Feature=sp.names[i], Mean_importance=mu[i], CV=sd[i] / (mu[i] + CONFIG["EPS"]), Max_abs_corr=mc[i],
                             Rank_sd=float(np.std([rankdata(v)[i] for v in imps]))))
    t = pd.DataFrame(rows); summ = []
    for (ds, m), g in t.groupby(["Dataset", "Model"], sort=False):
        r, p = stats.spearmanr(g.Max_abs_corr, g.Rank_sd)
        summ.append(dict(Dataset=ds, Model=m, Spearman_maxcorr_vs_ranksd=r, p=p, n_features=len(g)))
    sm = pd.DataFrame(summ)
    if len(sm) >= 4:
        v = sm.Spearman_maxcorr_vs_ranksd.dropna()
        sm = pd.concat([sm, pd.DataFrame([dict(Dataset="ALL", Model=f"mean over {len(v)} dataset x model pairs", Spearman_maxcorr_vs_ranksd=float(v.mean()),
                                               p=float(stats.wilcoxon(v).pvalue) if (v != 0).any() else np.nan, n_features=int(sm.n_features.sum()))])])
    return t, sm


def _small_run(name, sp, seed, mode="both", imb="none", ov=None, rows=None, R=None, noise=True, explainer="exact", kcfg=None):
    sg = [CONFIG["PRIMARY_SIGMA"]] if noise else []
    res = explain(name, sp, seed, R or CONFIG["X_R"], rows or CONFIG["X_ROWS"], imb=imb, mode=mode, ov=ov, explainer=explainer,
                  n_noise=CONFIG["X_NOISE"], sigmas=sg, kcfg=kcfg)
    m = metrics_from(res, np.random.default_rng(seed))
    return res, m


def variance_decomposition(splits, models):
    rows = []
    for ds, sp in splits.items():
        for m in models:
            for mode, lab in (("data", "data resampling only (bootstrap, fixed model seed)"), ("model", "model seed only (full data)"), ("both", "both (main protocol)")):
                _, mt_ = _small_run(m, sp, CONFIG["BASE_SEED"], mode=mode, noise=False)
                rows.append(dict(Dataset=ds, Model=m, Source=lab, S_var=mt_["S_var"], S_rank=mt_["S_rank"], Kendall_W=mt_["Kendall_W"]))
    return pd.DataFrame(rows)


def imbalance_stability(splits, models):
    rows = []
    for ds, sp in splits.items():
        for m in models:
            for imb in ("none", "cw", "smote"):
                res, mt_ = _small_run(m, sp, CONFIG["BASE_SEED"], imb=imb)
                rows.append(dict(Dataset=ds, Model=m, Imbalance=imb, AUC=roc_auc_score(sp.yte, res["model"].predict_proba(sp.Xte)[:, 1]),
                                 S_var=mt_["S_var"], S_rank=mt_["S_rank"], S_perturb=mt_["S_perturb"], S_final=mt_["S_final"]))
    return pd.DataFrame(rows)


def complexity_sensitivity(splits, models):
    ds, sp = next(iter(splits.items())); rows = []
    for m in models:
        if m not in CONFIG["COMPLEXITY"]:
            continue
        par, vals = CONFIG["COMPLEXITY"][m]
        for v in vals:
            res, mt_ = _small_run(m, sp, CONFIG["BASE_SEED"], ov={par: v})
            rows.append(dict(Dataset=ds, Model=m, Parameter=par, Value=v, AUC=roc_auc_score(sp.yte, res["model"].predict_proba(sp.Xte)[:, 1]),
                             S_var=mt_["S_var"], S_rank=mt_["S_rank"], S_perturb=mt_["S_perturb"], S_final=mt_["S_final"]))
    return pd.DataFrame(rows)


def rows_sensitivity(splits):
    ds, sp = next(iter(splits.items())); rows = []
    for n in (100, 200, 500, 1000):
        _, mt_ = _small_run("LGBM", sp, CONFIG["BASE_SEED"], rows=n)
        rows.append(dict(Dataset=ds, Model="LGBM", Shap_rows=min(n, len(sp.Xtr)), S_var=mt_["S_var"], S_rank=mt_["S_rank"], S_perturb=mt_["S_perturb"]))
    return pd.DataFrame(rows)


def kernel_vs_tree(splits):
    ds = "BREAST" if "BREAST" in splits else next(iter(splits)); sp = splits[ds]; rows, imp = [], {}
    kc = dict(nsamples=200, background=30)
    for ex in ("exact", "kernel"):
        t = time.time()
        res = explain("LGBM", sp, CONFIG["BASE_SEED"], 8, 40, explainer=ex, n_noise=4, sigmas=[CONFIG["PRIMARY_SIGMA"]], kcfg=kc)
        m = metrics_from(res, np.random.default_rng(0)); imp[ex] = np.abs(res["base_sv"]).mean(0)
        rows.append(dict(Dataset=ds, Explainer="TreeSHAP (exact)" if ex == "exact" else "KernelSHAP (approx.)", S_var=m["S_var"], S_rank=m["S_rank"], S_perturb=m["S_perturb"], Seconds=time.time() - t))
    cos = float(imp["exact"] @ imp["kernel"] / (np.linalg.norm(imp["exact"]) * np.linalg.norm(imp["kernel"]) + 1e-12))
    for r in rows:
        r["Cosine_vs_Tree"] = 1.0 if r["Explainer"].startswith("Tree") else cos
        r["Spearman_vs_Tree"] = 1.0 if r["Explainer"].startswith("Tree") else float(stats.spearmanr(imp["exact"], imp["kernel"])[0])
    return pd.DataFrame(rows)


def sanity_check():
    X, y = load_breast(None); sp = make_split(X, y, 42); out = []
    for m in MODELS:
        res = explain(m, sp, 42, 10, 100, n_noise=3, sigmas=[0.1]); st = metrics_from(res, np.random.default_rng(0))
        out.append(dict(Model=m, S_var=st["S_var"], S_rank=st["S_rank"], Rho_raw=st["Rho_raw"], Kendall_W=st["Kendall_W"], S_perturb=st["S_perturb"]))
    t = pd.DataFrame(out); print("\n=== SANITY (breast cancer, R=10) ===\n", t.round(3).to_string(index=False))
    if (t.S_rank < 0.3).any():
        print("WARNING: very low rank stability on an easy dataset -> check the SHAP output handling / ranking code")
    return t


# ====================================================================================================== synthetic validation
def _sim(n_train, rho, seed, d=12, k=6):
    rng = np.random.default_rng(seed); n = int(n_train / 0.8)
    S = np.eye(d); S[:k, :k] = rho + (1 - rho) * np.eye(k)
    X = rng.multivariate_normal(np.zeros(d), S, size=n)
    beta = np.zeros(d); beta[:k] = np.linspace(2.0, 0.6, k) * rng.choice([-1, 1], k)
    y = (rng.random(n) < 1 / (1 + np.exp(-(X @ beta)))).astype(int)
    tr, te = train_test_split(np.arange(n), test_size=0.2, stratify=y, random_state=seed)
    sc = StandardScaler().fit(X[tr])
    return Split(sc.transform(X[tr]), y[tr], sc.transform(X[te]), y[te], [[i] for i in range(d)], [f"x{i}" for i in range(d)], np.arange(d)), np.abs(beta)


def validate(out, quick=False):
    """Construct validity on synthetic data with KNOWN structure.  Expected: S rises with training size, falls with
    feature correlation, and rises together with agreement with the true importance (when features are independent)."""
    sizes = [200, 600, 2000] if quick else [200, 600, 2000, 6000]; rhos = [0.0, 0.5, 0.9]; reps = 2 if quick else 3; rows = []
    for m in [x for x in MODELS if x in ("LR", "RF", "XGB", "LGBM")]:
        for n in sizes:
            for rho in rhos:
                for rep in range(reps):
                    sp, truth = _sim(n, rho, 100 + rep)
                    res = explain(m, sp, 100 + rep, 10, 150, n_noise=3, sigmas=[0.1]); st = metrics_from(res, np.random.default_rng(rep))
                    mean_imp = res["imps"].mean(0)
                    rows.append(dict(Model=m, n_train=n, rho=rho, rep=rep, S_final=st["S_final"], S_var=st["S_var"], S_rank=st["S_rank"], S_perturb=st["S_perturb"],
                                     Truth_spearman=stats.spearmanr(mean_imp, truth)[0]))
                print(f"   [validate] {m} n={n} rho={rho} done", flush=True)
    d = pd.DataFrame(rows); d.to_csv(f"{out}/validation_conditions.csv", index=False)
    tr = []
    for m, g in d.groupby("Model"):
        a = g.groupby("n_train").S_final.mean(); b = g.groupby("rho").S_final.mean(); i = g[g.rho == 0.0]
        r_n = stats.spearmanr(a.index, a.values)[0]; r_rho = stats.spearmanr(b.index, b.values)[0]
        r_truth = stats.spearmanr(i.S_final, i.Truth_spearman)[0] if i.S_final.std() > 0 and i.Truth_spearman.std() > 0 else np.nan
        tr += [dict(Model=m, Check="S_final vs training size", Expected="positive", Spearman=r_n, Pass=bool(r_n > 0.5)),
               dict(Model=m, Check="S_final vs feature correlation rho", Expected="negative", Spearman=r_rho, Pass=bool(r_rho < -0.5)),
               dict(Model=m, Check="S_final vs agreement with true importance (rho=0)", Expected="positive", Spearman=r_truth, Pass=bool(r_truth > 0.3) if not np.isnan(r_truth) else False)]
    t = pd.DataFrame(tr); t.to_csv(f"{out}/validation_trends.csv", index=False)
    print("\n=== CONSTRUCT VALIDITY (synthetic, known ground truth) ===\n", t.round(3).to_string(index=False))
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(7, 2.8))
        for m, g in d.groupby("Model"):
            ax[0].plot(*zip(*g[g.rho == 0].groupby("n_train").S_final.mean().items()), marker="o", label=m)
            ax[1].plot(*zip(*g[g.n_train == max(sizes)].groupby("rho").S_final.mean().items()), marker="o", label=m)
        ax[0].set(xscale="log", xlabel="training size", ylabel="S_final", title="more data -> more stable"); ax[1].set(xlabel="feature correlation rho", title="correlation -> less stable")
        ax[0].legend(fontsize=6); fig.tight_layout(); os.makedirs(f"{out}/figs", exist_ok=True); fig.savefig(f"{out}/figs/validation.png", dpi=300); plt.close(fig)
    except Exception as e:
        print("validation figure skipped:", e)
    return t


# ====================================================================================================== figures
def framework_diagram(out):
    """Methodology figure for the paper (no data needed)."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    fig, ax = plt.subplots(figsize=(10.5, 4.6)); ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 46)
    def box(x, y, w, h, title, body, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=fc, ec="#333", lw=1))
        ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="center", fontsize=8, fontweight="bold")
        ax.text(x + w / 2, y + h / 2 - 2.0, body, ha="center", va="center", fontsize=6.6, linespacing=1.35)
    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=10, lw=1.1, color="#333"))
    W, H, y1, y2 = 29, 17, 26, 5
    box(1, y1, W, H, "1  Data & protocol", "6 tabular datasets\ntrain-only imputation / scaling\none-hot nominals (grouped)\nseeds 42..51, 80/20 stratified split", "#e8f1fb")
    box(35.5, y1, W, H, "2  Re-training", "R bootstrap re-trainings\n(data resampling + model seed)\nRF, XGB, LGBM, CatBoost, LR", "#e8f1fb")
    box(70, y1, W, H, "3  Explanation", "exact TreeSHAP / Linear SHAP\nsummed back to ORIGINAL features\nR x F importance matrix\n+ SHAP under Gaussian noise", "#e8f1fb")
    box(70, y2, W, H, "4  Stability components", "S_var : importance-weighted CV\nS_rank : all-pairs Spearman\n(+ Kendall W, RBO, top-k, Nogueira)\nS_perturb : sigma sweep, continuous cols", "#fdf0d9")
    box(35.5, y2, W, H, "5  Composite & trade-off", "S_final = mean(S_var, S_rank, S_perturb)\nT = AUC + lambda * S_final\nablation: geo / harm / min / dynamic", "#fdf0d9")
    box(1, y2, W, H, "6  Decision & evidence", "lambda sweep, Pareto, rank acceptability\nFriedman, Wilcoxon-Holm, CI\nbaselines, R-convergence, faithfulness\nsynthetic validation, extras", "#e6f4e6")
    arrow(30.6, y1 + H / 2, 34.9, y1 + H / 2); arrow(65.1, y1 + H / 2, 69.4, y1 + H / 2)
    arrow(84.5, y1 - 0.4, 84.5, y2 + H + 0.4); arrow(69.4, y2 + H / 2, 65.1, y2 + H / 2); arrow(34.9, y2 + H / 2, 30.6, y2 + H / 2)
    ax.text(50, 1.2, "Same protocol for every dataset, model and seed; every run is saved and resumable", ha="center", fontsize=6.5, style="italic", color="#555")
    fig.tight_layout(); os.makedirs(f"{out}/figs", exist_ok=True); fig.savefig(f"{out}/figs/framework_diagram.png", dpi=300, bbox_inches="tight"); plt.close(fig)


def figures(out, df, mt, s2):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.grid": True, "grid.alpha": .25}); os.makedirs(f"{out}/figs", exist_ok=True)
    cols = plt.cm.tab10(np.arange(10)); COL = {m: cols[i] for i, m in enumerate(MODELS)}
    def save(fig, name):
        fig.tight_layout(); fig.savefig(f"{out}/figs/{name}.png", dpi=300, bbox_inches="tight"); plt.close(fig)
    dss = list(mt.Dataset.unique())
    try:
        framework_diagram(out)
    except Exception as e:
        print("fig framework skipped:", e)
    try:                                                                            # heatmap of components
        fig, axes = plt.subplots(1, len(dss), figsize=(3.0 * len(dss), 2.6), squeeze=False)
        cc = ["AUC", "S_var", "S_rank", "S_perturb", "S_final"]
        for ax, ds in zip(axes[0], dss):
            g = mt[mt.Dataset == ds].set_index("Model").loc[[m for m in MODELS if m in set(mt[mt.Dataset == ds].Model)], cc]
            ax.imshow(g.values, cmap="viridis", aspect="auto", vmin=g.values.min() - .02, vmax=1); ax.grid(False); ax.set_title(ds)
            ax.set_xticks(range(len(cc))); ax.set_xticklabels([c.replace("_", "\n") for c in cc], fontsize=6); ax.set_yticks(range(len(g))); ax.set_yticklabels(g.index)
            for i in range(g.shape[0]):
                for j in range(g.shape[1]):
                    ax.text(j, i, f"{g.values[i, j]:.2f}", ha="center", va="center", color="w", fontsize=6)
        save(fig, "heatmap_components")
    except Exception as e:
        print("fig heatmap skipped:", e)
    try:                                                                            # Pareto cloud (seed spread)
        fig, axes = plt.subplots(1, len(dss), figsize=(3.0 * len(dss), 2.8), squeeze=False)
        for ax, ds in zip(axes[0], dss):
            for m in MODELS:
                h = df[(df.Dataset == ds) & (df.Model == m)]
                if len(h):
                    ax.scatter(h.AUC, h.S_final, s=8, alpha=.35, color=COL[m])
                    ax.errorbar(h.AUC.mean(), h.S_final.mean(), xerr=h.AUC.std(ddof=1), yerr=h.S_final.std(ddof=1), fmt="o", color=COL[m], ms=5, capsize=2, label=m)
            ax.set(title=ds, xlabel="AUC", ylabel="S_final")
        axes[0][0].legend(fontsize=6); save(fig, "pareto_cloud")
    except Exception as e:
        print("fig pareto skipped:", e)
    try:                                                                            # trade-off with CI
        fig, ax = plt.subplots(figsize=(1.2 * len(dss) + 2, 2.8)); x = np.arange(len(dss)); ms = [m for m in MODELS if m in set(s2.Model)]; w = .8 / len(ms)
        for i, m in enumerate(ms):
            g = s2[s2.Model == m].set_index("Dataset").reindex(dss)
            ax.bar(x + i * w - .4 + w / 2, g.Tradeoff_mean, w, yerr=[g.Tradeoff_mean - g.Tradeoff_ci_lo, g.Tradeoff_ci_hi - g.Tradeoff_mean], capsize=2, color=COL[m], label=m)
        ax.set_xticks(x); ax.set_xticklabels(dss); ax.set_ylim(max(0, s2.Tradeoff_ci_lo.min() - .05), None); ax.set_ylabel("Trade-off T (mean, 95% CI)"); ax.legend(fontsize=6)
        save(fig, "tradeoff_ci")
    except Exception as e:
        print("fig tradeoff skipped:", e)
    try:                                                                            # noise sweep
        sc = [c for c in df.columns if c.startswith("S_perturb_s")]
        if len(sc) > 1:
            fig, axes = plt.subplots(1, len(dss), figsize=(2.8 * len(dss), 2.6), squeeze=False)
            for ax, ds in zip(axes[0], dss):
                for m in MODELS:
                    g = mt[(mt.Dataset == ds) & (mt.Model == m)]
                    if len(g):
                        ax.plot([float(c[11:]) for c in sc], g[sc].values[0], marker="o", ms=3, color=COL[m], label=m)
                ax.set(title=ds, xlabel="noise sigma", ylabel="S_perturb")
            axes[0][0].legend(fontsize=6); save(fig, "noise_sweep")
    except Exception as e:
        print("fig noise skipped:", e)
    try:                                                                            # rank acceptability
        ra = pd.read_csv(f"{out}/rank_acceptability.csv"); ra = ra[ra.Scheme.str.contains("random lambda")]
        fig, ax = plt.subplots(figsize=(1.2 * len(dss) + 2, 2.8)); x = np.arange(len(dss)); ms = [m for m in MODELS if m in set(ra.Model)]; w = .8 / len(ms)
        for i, m in enumerate(ms):
            g = ra[ra.Model == m].set_index("Dataset").reindex(dss)
            ax.bar(x + i * w - .4 + w / 2, g.P_rank1, w, color=COL[m], label=m)
        ax.set_xticks(x); ax.set_xticklabels(dss); ax.set_ylabel("P(rank 1)  [random weights & lambda]"); ax.legend(fontsize=6)
        save(fig, "rank_acceptability")
    except Exception as e:
        print("fig acceptability skipped:", e)
    try:                                                                            # agreement between stability metrics
        ma = pd.read_csv(f"{out}/metric_agreement.csv").set_index("Metric")
        if len(ma) > 1:
            fig, ax = plt.subplots(figsize=(4.2, 3.6)); im = ax.imshow(ma.values, cmap="RdBu_r", vmin=-1, vmax=1); ax.grid(False)
            ax.set_xticks(range(len(ma))); ax.set_xticklabels(ma.columns, rotation=45, ha="right", fontsize=6); ax.set_yticks(range(len(ma))); ax.set_yticklabels(ma.index, fontsize=6)
            for i_ in range(len(ma)):
                for j_ in range(len(ma)):
                    ax.text(j_, i_, f"{ma.values[i_, j_]:.2f}", ha="center", va="center", fontsize=6)
            ax.set_title("Kendall tau between metric rankings (mean over datasets)", fontsize=7); fig.colorbar(im, fraction=.046); save(fig, "metric_agreement")
    except Exception as e:
        print("fig metric agreement skipped:", e)
    try:                                                                            # lambda leaders
        lt = pd.read_csv(f"{out}/lambda_rankings.csv")
        for ds, g in lt.groupby("Dataset", sort=False):
            g = g.sort_values("Lambda"); fig, ax = plt.subplots(figsize=(3.4, 2.5))
            for m in MODELS:
                if f"T_{m}" in g:
                    ax.plot(g.Lambda, g[f"T_{m}"], color=COL[m], label=m, lw=1.3)
            ax.set(xlabel="lambda", ylabel="T", title=f"Lambda sensitivity - {ds}"); ax.legend(fontsize=6); save(fig, f"lambda_{ds}")
    except Exception as e:
        print("fig lambda skipped:", e)
    try:                                                                            # convergence
        cv = pd.read_csv(f"{out}/convergence_R.csv"); fig, ax = plt.subplots(figsize=(3.6, 2.6))
        for (ds, m), g in cv.groupby(["Dataset", "Model"]):
            ax.plot(g.R, g.S_rank, color=COL[m], alpha=.5, lw=1)
        ax.set(xlabel="number of re-trainings R", ylabel="S_rank", title="Convergence in R"); save(fig, "convergence_R")
    except Exception as e:
        print("fig convergence skipped:", e)
    try:                                                                            # importance variability, seed 42, real feature names
        for f in sorted(os.listdir(out)):
            if f.startswith("imps_") and f.endswith(f"_s{CONFIG['BASE_SEED']}.npy"):
                ds, m = f[5:-len(f"_s{CONFIG['BASE_SEED']}.npy")].rsplit("_", 1)
                nm = json.load(open(f"{out}/feature_names.json")).get(ds)
                if not nm:
                    continue
                imps = np.load(f"{out}/{f}"); order = np.argsort(-imps.mean(0))[:10][::-1]
                fig, ax = plt.subplots(figsize=(3.8, 3.0))
                ax.boxplot([imps[:, j] for j in order], vert=False, patch_artist=True, boxprops=dict(facecolor=COL.get(m, "grey"), alpha=.6), medianprops=dict(color="k"))
                ax.set_yticklabels([nm[j] for j in order]); ax.set(xlabel="mean |SHAP| over re-trainings", title=f"{ds} / {m}"); save(fig, f"imp_box_{ds}_{m}")
    except Exception as e:
        print("fig importance skipped:", e)


# ====================================================================================================== resume / time-budget helpers
ON_KAGGLE = os.path.isdir("/kaggle/working")
DEADLINE = None
SIG_KEYS = ["BASE_SEED", "TEST_SIZE", "MAX_ROWS", "R", "SHAP_N", "NOISE_SIGMAS", "PRIMARY_SIGMA", "N_NOISE", "TOPK", "RBO_P", "LAMBDA_MAIN",
            "X_R", "X_ROWS", "X_NOISE", "RF", "XGB", "LGBM", "LR", "CAT"]


def out_of_time(est=0.0):
    return DEADLINE is not None and time.time() + est > DEADLINE


def signature(demo):
    """Settings that must be identical for results of different sessions to be combined (seed count / model list may differ)."""
    d = {k: CONFIG[k] for k in SIG_KEYS}; d["demo"] = bool(demo)
    return json.loads(json.dumps(d, default=str))


def backup_results(out, slug, note):
    """Upload the results folder as a PRIVATE Kaggle Dataset version (create it the first time).  Never raises."""
    try:
        import shutil, subprocess, tempfile
        stage = os.path.join(tempfile.gettempdir(), "stab_backup_stage")
        shutil.rmtree(stage, ignore_errors=True); os.makedirs(stage)
        keep = ("main_runs.csv", "signature.json", "config.json", "STATUS.txt", "feature_names.json", "validation_trends.csv", "validation_conditions.csv")
        for f in os.listdir(out):
            if os.path.isfile(f"{out}/{f}") and (f.endswith(".npy") or f in keep):
                shutil.copy2(f"{out}/{f}", f"{stage}/{f}")
        if os.path.isdir(f"{out}/extras"):                                            # flat names: Kaggle datasets keep flat files safest
            for f in os.listdir(f"{out}/extras"):
                shutil.copy2(f"{out}/extras/{f}", f"{stage}/extras__{f}")
        name = slug.split("/", 1)[1]
        json.dump({"title": f"stability results {name}"[:50], "id": slug, "licenses": [{"name": "CC0-1.0"}]}, open(f"{stage}/dataset-metadata.json", "w"))
        env = dict(os.environ)
        try:
            from kaggle_secrets import UserSecretsClient
            sc = UserSecretsClient()
            for k in ("KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_API_TOKEN"):
                try:
                    env.setdefault(k, sc.get_secret(k))
                except Exception:
                    pass
        except Exception:
            pass
        tok = env.get("KAGGLE_API_TOKEN")                                              # new-style token: also place it where the Kaggle CLI looks
        if tok:
            af = os.path.expanduser("~/.kaggle/access_token")
            if not os.path.exists(af):
                os.makedirs(os.path.dirname(af), exist_ok=True); open(af, "w").write(tok.strip() + "\n"); os.chmod(af, 0o600)
        r = subprocess.run(["kaggle", "datasets", "version", "-p", stage, "-m", note], env=env, capture_output=True, text=True, timeout=900)
        if r.returncode != 0:                                                          # first time: the dataset does not exist yet
            r = subprocess.run(["kaggle", "datasets", "create", "-p", stage], env=env, capture_output=True, text=True, timeout=900)
        if r.returncode == 0:
            print(f"[backup] saved to Kaggle dataset {slug} ({note})", flush=True)
        else:
            print(f"[backup] FAILED (the run continues): {(r.stdout + r.stderr).strip()[-300:]}\n"
                  "         check: Internet ON, Kaggle Secrets KAGGLE_USERNAME / KAGGLE_KEY attached to this notebook", flush=True)
    except Exception as e:
        print(f"[backup] skipped -> {type(e).__name__}: {str(e)[:200]}", flush=True)


def restore_previous(out, sig, extra_dirs):
    """Merge results of earlier sessions: folders given with --resume-from, plus (on Kaggle) every attached input folder that
    contains signature.json + main_runs.csv.  Only folders with IDENTICAL settings are merged; nothing is overwritten."""
    import shutil
    out_abs = os.path.abspath(out); cands = [os.path.abspath(p) for p in extra_dirs]
    root = "/kaggle/input"
    if os.path.isdir(root):
        for dp, dn, fn in os.walk(root):
            if dp[len(root):].count(os.sep) > 6:
                dn[:] = []; continue
            if "signature.json" in fn and "main_runs.csv" in fn:
                cands.append(dp); dn[:] = []
    frames, copied = [], 0
    for c in dict.fromkeys(cands):
        if c == out_abs or not os.path.isdir(c):
            continue
        try:
            s = json.load(open(f"{c}/signature.json"))
        except Exception:
            print(f"[resume] {c}: no signature.json -> skipped", flush=True); continue
        if s != sig:
            print(f"[resume] {c}: settings differ from this run -> skipped", flush=True); continue
        for f in os.listdir(c):
            if f.startswith("imps_") and f.endswith(".npy") and not os.path.exists(f"{out}/{f}"):
                shutil.copy2(f"{c}/{f}", f"{out}/{f}"); copied += 1
            if f.startswith("validation_") and f.endswith(".csv") and not os.path.exists(f"{out}/{f}"):
                shutil.copy2(f"{c}/{f}", f"{out}/{f}"); copied += 1
            if f.startswith("extras__") and f.endswith(".csv"):                       # files written by backup_results()
                os.makedirs(f"{out}/extras", exist_ok=True)
                if not os.path.exists(f"{out}/extras/{f[8:]}"):
                    shutil.copy2(f"{c}/{f}", f"{out}/extras/{f[8:]}"); copied += 1
        if os.path.isdir(f"{c}/extras"):
            os.makedirs(f"{out}/extras", exist_ok=True)
            for f in os.listdir(f"{c}/extras"):
                if not os.path.exists(f"{out}/extras/{f}"):
                    shutil.copy2(f"{c}/extras/{f}", f"{out}/extras/{f}"); copied += 1
        if os.path.exists(f"{c}/main_runs.csv"):
            frames.append(pd.read_csv(f"{c}/main_runs.csv"))
        print(f"[resume] merged previous results from {c}", flush=True)
    if frames:
        cur = [pd.read_csv(f"{out}/main_runs.csv")] if os.path.exists(f"{out}/main_runs.csv") else []
        pd.concat(cur + frames).drop_duplicates(["Dataset", "Model", "Seed"], keep="first").to_csv(f"{out}/main_runs.csv", index=False)
        print(f"[resume] {copied} files restored", flush=True)


# ====================================================================================================== main
def main(argv=None):
    global MODELS, DEADLINE
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir"); ap.add_argument("--out", default=None, help="default: /kaggle/working/results_v4 on Kaggle, else ./results_v4")
    ap.add_argument("--demo", action="store_true"); ap.add_argument("--quick", action="store_true"); ap.add_argument("--full", action="store_true")
    ap.add_argument("--sanity", action="store_true"); ap.add_argument("--validate", action="store_true"); ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--skip-extras", action="store_true")
    ap.add_argument("--max-hours", type=float, help="stop cleanly after this many hours and save (default 10.5 on Kaggle); re-run the same command to continue")
    ap.add_argument("--backup-to", help="<kaggle-username>/<dataset-slug>: auto-upload results as a private Kaggle Dataset (also env BACKUP_DATASET)")
    ap.add_argument("--backup-every", type=int, default=10, help="backup after every N finished runs (default 10)")
    ap.add_argument("--analyze-only", action="store_true", help="do not run anything new; build tables/figures from the results found so far")
    ap.add_argument("--resume-from", nargs="*", default=[], help="folders of earlier sessions to merge (Kaggle attached inputs are found automatically)")
    ap.add_argument("--seeds", type=int, help="number of seeds (default 10)"); ap.add_argument("--seed-start", type=int, help="first seed (default 42); e.g. --seed-start 47 --seeds 5 runs seeds 47-51")
    ap.add_argument("--r", type=int); ap.add_argument("--shap-n", type=int); ap.add_argument("--max-rows", type=int)
    ap.add_argument("--datasets", nargs="*", default=DATASETS); ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--jobs", type=int, help="parallel CPU workers (default: all cores, max 8)")
    a, _ = ap.parse_known_args(argv)
    a.out = a.out or ("/kaggle/working/results_v4" if ON_KAGGLE else "results_v4")
    a.data_dir = a.data_dir or ("/kaggle/input" if ON_KAGGLE else ("data" if os.path.isdir("data") else None))         # local files of attached Kaggle datasets are used first (no internet needed)
    if a.full:
        CONFIG.update(N_SEEDS=10, R=30, SHAP_N=500, NOISE_SIGMAS=[0.01, 0.05, 0.1, 0.2], N_NOISE=10)
    if a.quick:
        CONFIG.update(N_SEEDS=3, R=6, SHAP_N=60, N_NOISE=3, X_R=4, X_ROWS=40, X_NOISE=2, N_DIRICHLET=2000, MAX_ROWS=1500)
    for k, v in (("N_SEEDS", a.seeds), ("R", a.r), ("SHAP_N", a.shap_n), ("MAX_ROWS", a.max_rows)):
        if v:
            CONFIG[k] = v
    try:
        from joblib import cpu_count
        CONFIG["JOBS"] = a.jobs or max(1, min(int(cpu_count()), 8))
    except Exception:
        CONFIG["JOBS"] = a.jobs or 1
    if a.models:
        MODELS = a.models
    hours = a.max_hours if a.max_hours else (10.5 if ON_KAGGLE else None)
    DEADLINE = (time.time() + hours * 3600 - 600) if hours else None                  # 10 min reserved for tables / figures
    os.makedirs(a.out, exist_ok=True)
    print(f"[setup] out={a.out} models={MODELS} workers={CONFIG['JOBS']} seeds={CONFIG['N_SEEDS']} R={CONFIG['R']} SHAP rows={CONFIG['SHAP_N']} "
          f"sigmas={CONFIG['NOISE_SIGMAS']} time budget={'%.1f h' % hours if hours else 'none'}", flush=True)
    if a.sanity:
        sanity_check(); return
    if a.validate:
        validate(a.out, quick=a.quick); return

    # ---------------------------------------------------------------- resume safety: same settings only
    sig = signature(a.demo); sig_path = f"{a.out}/signature.json"
    if not a.fresh and os.path.exists(sig_path):
        old = json.load(open(sig_path))
        if old != sig:
            diff = {k: (old.get(k), sig.get(k)) for k in set(old) | set(sig) if old.get(k) != sig.get(k)}
            raise SystemExit(f"[resume] the settings differ from the results already saved in {a.out}:\n   {diff}\n"
                             "   -> use the SAME flags as before, a new --out folder, or --fresh to start over")
    json.dump(sig, open(sig_path, "w"), indent=2)
    if not a.fresh:
        restore_previous(a.out, sig, a.resume_from)

    import sklearn, platform
    CONFIG["versions"] = dict(python=sys.version.split()[0], numpy=np.__version__, pandas=pd.__version__, shap=shap.__version__, sklearn=sklearn.__version__,
                              xgboost=xgb.__version__, platform=platform.platform(), cpu_count=os.cpu_count())
    json.dump(CONFIG, open(f"{a.out}/config.json", "w"), indent=2, default=str)

    # ---------------------------------------------------------------- data
    datasets, det = {}, []
    for ds in a.datasets:
        try:
            X, y = load_demo(ds) if a.demo else LOADERS[ds](a.data_dir)
            X, y = _subsample(X, y, CONFIG["MAX_ROWS"])
        except (Exception, KeyboardInterrupt) as e:
            print(f"[data] {ds}: SKIPPED -> {type(e).__name__}: {str(e)[:200]}", flush=True); continue
        datasets[ds] = (X, y); pos = int(y.sum())
        leak = 0.5
        for c in X.columns:
            v = X[c] if pd.api.types.is_numeric_dtype(X[c]) else X[c].astype("category").cat.codes
            try:
                au = roc_auc_score(y, v.fillna(v.median()) if v.isna().any() else v); leak = max(leak, au, 1 - au)
            except Exception:
                pass
        det.append(dict(Dataset=ds, Samples=len(y), Positives=pos, Features=X.shape[1], Imbalance=f"1:{(len(y) - pos) / max(pos, 1):.1f}", Max_single_feature_AUC=round(leak, 3),
                        Leakage_flag="CHECK" if leak > 0.98 else "ok"))
        print("[data]", det[-1], flush=True)
    if not datasets:
        raise SystemExit("No dataset could be loaded. Put the CSV files in --data-dir or check the internet / Kaggle access.")
    backup_slug = a.backup_to or os.environ.get("BACKUP_DATASET")
    if backup_slug and "/" not in backup_slug:
        print("[backup] --backup-to must look like <kaggle-username>/<dataset-slug>; backup disabled"); backup_slug = None
    s0 = a.seed_start if a.seed_start is not None else CONFIG["BASE_SEED"]
    seeds = [s0 + i for i in range(CONFIG["N_SEEDS"])]

    # ---------------------------------------------------------------- main protocol: every (seed, dataset, model); seed-major so that partial runs are usable
    path = f"{a.out}/main_runs.csv"
    done = pd.read_csv(path) if (not a.fresh and os.path.exists(path)) else pd.DataFrame()
    if len(done):                                                                    # a row only counts if its importance file exists
        ok = [os.path.exists(f"{a.out}/imps_{r.Dataset}_{r.Model}_s{int(r.Seed)}.npy") for r in done.itertuples()]
        done = done[ok]
    rows = done.to_dict("records"); splits, store, names = {}, {}, {}
    est = {m: float(g.Total_Time.max()) for m, g in done.groupby("Model")} if len(done) else {}
    for ds, (X, y) in datasets.items():
        splits[ds] = make_split(X, y, CONFIG["BASE_SEED"]); names[ds] = splits[ds].names
    isdone = lambda ds, m, s: len(done) > 0 and bool(((done.Dataset == ds) & (done.Model == m) & (done.Seed == s)).any())
    combos = [(s, ds, m) for s in seeds for ds in datasets for m in MODELS]; finished = 0; stopped = False
    for s, ds, m in combos:
        f = f"{a.out}/imps_{ds}_{m}_s{s}.npy"
        if isdone(ds, m, s):
            finished += 1
            if s == CONFIG["BASE_SEED"]:
                store[(ds, m)] = np.load(f)
            continue
        if a.analyze_only:
            continue
        if out_of_time(est.get(m, 0.0) * 1.15):
            stopped = True; print(f"[time] budget reached -> stopping after {finished}/{len(combos)} runs (everything is saved)", flush=True); break
        print(f"[run {finished + 1}/{len(combos)}] {ds} / {m} / seed {s}", flush=True)
        X, y = datasets[ds]; row, imps, _ = run_one(ds, m, X, y, s)
        rows.append(row); np.save(f, imps); finished += 1; est[m] = max(est.get(m, 0.0), row["Total_Time"])
        if s == CONFIG["BASE_SEED"]:
            store[(ds, m)] = imps
        pd.DataFrame(rows).to_csv(path, index=False)
        if backup_slug and finished % max(1, a.backup_every) == 0:
            backup_results(a.out, backup_slug, f"{finished}/{len(combos)} runs")
    main_done = finished == len(combos)
    json.dump(names, open(f"{a.out}/feature_names.json", "w"))

    # ---------------------------------------------------------------- analysis on COMPLETE seeds only (all models present)
    df = pd.DataFrame(rows)
    if len(df):
        df = df[df.Dataset.isin(datasets) & df.Model.isin(MODELS)]
        cnt = df.groupby(["Dataset", "Seed"]).Model.nunique(); good = set(cnt[cnt == len(MODELS)].index)
        df = df[[(d, s) in good for d, s in zip(df.Dataset, df.Seed)]]
    if df.empty:
        if backup_slug and not a.analyze_only:
            backup_results(a.out, backup_slug, f"{finished}/{len(combos)} runs (partial)")
        print(f"\n[status] no complete (dataset, seed) block yet ({finished}/{len(combos)} runs done). Re-run the same command to continue.")
        return
    ds_ok = [d for d in datasets if d in set(df.Dataset)]
    store = {k: v for k, v in store.items() if k[0] in ds_ok}
    mt = mean_table(df); s2 = summarise(df)

    tabs = {"datasets": pd.DataFrame(det), "main_runs": df, "main_table_mean": mt, "summary_ci": s2, "stat_tests": stat_tests(df)}
    lt, cross, leaders = lambda_analysis(mt)
    tabs.update(lambda_rankings=lt, lambda_crossovers=cross, lambda_leaders=leaders, pareto=pareto_table(df, mt), rank_acceptability=rank_acceptability(mt),
                criteria_comparison=baseline_table(mt), correlation=correlation_table(df, mt), composite_ablation=composite_ablation(df),
                convergence_R=convergence_table(store), nemenyi=nemenyi_table(mt), selection_change=selection_change_table(mt), metric_agreement=metric_agreement(mt))

    # ---------------------------------------------------------------- extras: one cached file per (analysis, dataset); only after the main runs are complete
    pending = []
    if not a.skip_extras:
        t, v = vif_table({d: datasets[d] for d in ds_ok}, {d: splits[d] for d in ds_ok}); tabs.update(vif_all=t, vif_summary=v)
        try:
            fi, fs = feature_instability(store, splits); tabs.update(feature_instability=fi, collinearity_link=fs)
        except Exception as e:
            print("[extra] feature_instability skipped ->", type(e).__name__, str(e)[:150])
        XD = f"{a.out}/extras"; os.makedirs(XD, exist_ok=True); last = [60.0]

        def unit(name, ds, fn):
            p = f"{XD}/{name}__{ds}.csv"
            if not a.fresh and os.path.exists(p):
                return pd.read_csv(p)
            if a.analyze_only or not main_done or out_of_time(last[0] * 1.2):
                return None
            t0 = time.time(); print(f"[extra] {name} / {ds}", flush=True)
            try:
                t = fn(); t.to_csv(p, index=False); last[0] = max(last[0], time.time() - t0); return t
            except Exception as e:
                print(f"[extra] {name}/{ds} failed -> {type(e).__name__}: {str(e)[:200]}", flush=True); return pd.DataFrame()

        def collect(name, ds_list, fn):
            parts = []
            for ds in ds_list:
                t = unit(name, ds, lambda ds=ds: fn(ds))
                if t is None:
                    pending.append(f"{name}:{ds}")
                elif len(t):
                    parts.append(t)
            return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        kds = "BREAST" if "BREAST" in ds_ok else ds_ok[0]
        tabs["variance_decomposition"] = collect("variance_decomposition", ds_ok[:2], lambda d: variance_decomposition({d: splits[d]}, MODELS))
        tabs["imbalance_stability"] = collect("imbalance_stability", ds_ok[:3], lambda d: imbalance_stability({d: splits[d]}, MODELS))
        tabs["complexity_sensitivity"] = collect("complexity_sensitivity", ds_ok[:1], lambda d: complexity_sensitivity({d: splits[d]}, MODELS))
        tabs["shap_rows_sensitivity"] = collect("shap_rows_sensitivity", ds_ok[:1], lambda d: rows_sensitivity({d: splits[d]}))
        tabs["kernel_vs_tree"] = collect("kernel_vs_tree", [kds], lambda d: kernel_vs_tree({d: splits[d]}))
    vp = f"{a.out}/validation_trends.csv"
    if not a.skip_extras and main_done and not a.analyze_only and not stopped and (a.fresh or not os.path.exists(vp)):
        if out_of_time(2400):
            pending.append("validation (synthetic ground-truth experiment)")
        else:
            print("[extra] synthetic validation (construct validity)", flush=True)
            try:
                validate(a.out, quick=a.quick)
            except Exception as e:
                print(f"[extra] validation failed -> {type(e).__name__}: {str(e)[:200]}", flush=True); pending.append("validation")
    if os.path.exists(vp):
        tabs["validation_trends"] = pd.read_csv(vp)
        if os.path.exists(f"{a.out}/validation_conditions.csv"):
            tabs["validation_conditions"] = pd.read_csv(f"{a.out}/validation_conditions.csv")
    try:
        with pd.ExcelWriter(f"{a.out}/Final_Research_Results_v4.xlsx") as xw:
            for n, t in tabs.items():
                if t is not None and len(t):
                    t.to_excel(xw, sheet_name=n[:31], index=False)
    except Exception as e:
        print("Excel export skipped:", e)
    for n, t in tabs.items():
        if t is not None and len(t):
            t.to_csv(f"{a.out}/{n}.csv", index=False)
    figures(a.out, df, mt, s2)

    # ---------------------------------------------------------------- console report
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 60); P = lambda t: print(t.round(4).to_string(index=False))
    print("\n=== DATASETS (check Leakage_flag) ==="); P(tabs["datasets"])
    print(f"\n=== MAIN TABLE: mean over {df.groupby('Dataset').Seed.nunique().to_dict()} complete seeds (R={CONFIG['R']}, {CONFIG['SHAP_N']} SHAP rows) ===")
    P(mt[["Dataset", "Model", "AUC", "S_var", "S_rank", "S_perturb", "S_final", "Tradeoff", "Kendall_W", "TopK_Jaccard", "Nogueira", "Faith_gap"]])
    for k in ["selection_change", "nemenyi", "criteria_comparison", "metric_agreement", "correlation", "pareto", "lambda_leaders", "composite_ablation"]:
        if len(tabs[k]):
            print(f"\n=== {k.upper()} ==="); P(tabs[k] if k != "composite_ablation" else tabs[k].drop(columns=["Seed"]).groupby("Dataset").mean(numeric_only=True).reset_index())
    if len(tabs["stat_tests"]):
        print("\n=== STAT TESTS (Holm-adjusted) ==="); P(tabs["stat_tests"][tabs["stat_tests"].Metric == "S_final"])
    for k in ["validation_trends", "collinearity_link", "variance_decomposition", "imbalance_stability", "complexity_sensitivity", "kernel_vs_tree", "vif_summary"]:
        if k in tabs and tabs[k] is not None and len(tabs[k]):
            print(f"\n=== {k.upper()} ==="); P(tabs[k])
    bad = tabs["datasets"][tabs["datasets"].Leakage_flag == "CHECK"]
    if len(bad):
        print("\nWARNING: possible leakage / over-separable target in", list(bad.Dataset), "-> inspect these datasets before using them in the paper")

    nseed = df.groupby("Dataset").Seed.nunique(); few, some = nseed[nseed < 6], nseed[(nseed >= 6) & (nseed < 10)]
    if len(few):
        print("\nWARNING: fewer than 6 complete seeds for", few.to_dict(), "-> paired Wilcoxon cannot reach p < 0.05 there; run more seeds (--seeds 10) before quoting p-values")
    if len(some):
        print("\nNOTE: only", some.to_dict(), "seeds -> with Holm correction over many pairs, Wilcoxon may stay non-significant; 10 seeds are recommended for the paper")
    # ---------------------------------------------------------------- status
    complete = main_done and not pending and not stopped
    msg = (f"main runs {finished}/{len(combos)}" + (f"; extras still to do: {len(pending)}" if pending else "") +
           (" -> ALL DONE" if complete else " -> NOT FINISHED: run the SAME command again (after Save Version + re-attaching this output on Kaggle) to continue"))
    open(f"{a.out}/STATUS.txt", "w").write(msg + "\n")
    if backup_slug and not a.analyze_only:
        backup_results(a.out, backup_slug, "final: " + msg[:60])
    print(f"\n[status] {msg}\nSaved to {a.out}")


if __name__ == "__main__":
    main()
