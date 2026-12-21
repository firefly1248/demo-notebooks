#!/usr/bin/env python3
"""Shared 24-hour outage test, part 3 of notebooks/imputation/tensor_double_decomposition.ipynb,
re-run with three added methods and nothing else changed.

Why: a LinkedIn commenter reports that (1) a weekly profile that falls back to the hour-of-day mean
(not the global mean) on day-of-week x hour slots it has not seen matches ridge at 20% history, and
(2) a blend of the own profile and ridge beats ridge and the 4-D tensor at both history levels.
This script checks (1) and runs the control that (2) needs: a fixed 50/50 blend.

What it does, unattended, in one go
  * loads the functions and the CONFIG of the notebook (no copy of its code, so splits, masks, ridge
    penalty, bootstrap, seed and the 5% band are the notebook's own),
  * re-runs part 3 with the notebook's own draws and masks,
  * methods: profile_level (the notebook's, global-mean fallback), ridge, tensor_4d at the declared
    ranks, and three added ones: profile_hod, blend50 and blend_oof (see below),
  * prints the baseline check first (ridge vs profile_level must give -21.7 / +18.6 and tensor_4d vs
    ridge +15.5 / +13.2, as in the article), then every contrast with the notebook's own verdict rule.

Added methods
  profile_hod  profile_level, except that a slot never seen takes the hour-of-day mean of the visible
               values (then the overall mean) instead of the overall mean.
  blend50      0.5 * profile_hod + 0.5 * ridge. The control: a fixed equal blend with no tuned weight.
  blend_oof    weight of profile_hod = (1/mse_p) / (1/mse_p + 1/mse_r), where the two mse come from
               leave-one-visible-day-out predictions of the same channel. This is MY stand-in for a
               weighted blend, not the commenter's CIV (its definition is unknown to me).

Run (from anywhere; the zip is read from the notebook's folder, nothing is downloaded if it is there):
    python3 channel_fallback_check.py                 # full grid, with tensor_4d
    python3 channel_fallback_check.py --no-tensor     # skips the 4-D fits (much faster)
    python3 channel_fallback_check.py --synthetic --quick   # smoke test on made-up data, NOT a result

Outputs go to <out-dir> (default: channel_fallback_check_out/ next to this script):
    units.csv, contrasts.csv, medians.csv, run_info.txt
"""
import argparse
import ast
import hashlib
import json
import os
import platform
import sys
import time
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--notebook", default=os.path.join(
    HERE, "..", "notebooks", "imputation", "tensor_double_decomposition.ipynb"))
ap.add_argument("--zip-dir", default=None, help="folder with electricityloaddiagrams20112014.zip "
                "(default: the notebook's folder)")
ap.add_argument("--out-dir", default=os.path.join(HERE, "channel_fallback_check_out"))
ap.add_argument("--no-tensor", action="store_true")
ap.add_argument("--synthetic", action="store_true", help="smoke test on made-up data; not a result")
ap.add_argument("--quick", action="store_true", help="2 windows, 1 draw, 300 bootstrap reps")
args = ap.parse_args()

NB_PATH = os.path.abspath(args.notebook)
nb = json.load(open(NB_PATH, encoding="utf-8"))
cells = [("".join(c["source"])) for c in nb["cells"] if c["cell_type"] == "code"]
NB_SHA = hashlib.sha256(open(NB_PATH, "rb").read()).hexdigest()[:12]
os.makedirs(args.out_dir, exist_ok=True)
t_start = time.time()


def find(marker, nth=0):
    hits = [s for s in cells if marker in s]
    assert len(hits) > nth, f"notebook cell with {marker!r} not found: wrong notebook version?"
    return hits[nth]


def run_defs(src, ns, keep_assign=()):
    """Execute only the imports, function definitions and the named assignments of a cell."""
    for node in ast.parse(src).body:
        ok = isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef))
        if isinstance(node, ast.Assign):
            names = {t.id for t in node.targets if isinstance(t, ast.Name)}
            ok = bool(names & set(keep_assign))
        if ok:
            exec(compile(ast.Module([node], []), NB_PATH, "exec"), ns)


ns = {"__name__": "nb"}
warnings.filterwarnings("ignore")

# imports and CONFIG
exec(find("from tensorly.decomposition import tucker"), ns)
exec(find("CONFIG = dict("), ns)
CONFIG = ns["CONFIG"]
if args.quick:
    CONFIG.update(b2_windows=2, b2_draws=1, n_boot=300)

# data
if args.synthetic:
    print("SYNTHETIC DATA: smoke test only, none of the numbers below is a result")
    rng = np.random.default_rng(1)
    idx = pd.date_range("2012-01-01", "2014-12-31 23:00", freq="h")
    h, dow = idx.hour.to_numpy(), idx.day_of_week.to_numpy()
    shared = rng.normal(size=(len(idx), 3)).cumsum(0) * 0.02
    cols = {}
    for c in range(40):
        daily = 1 + 0.5 * np.sin(2 * np.pi * (h - rng.uniform(0, 6)) / 24)
        weekly = np.where(dow >= 5, rng.uniform(0.5, 0.9), 1.0)
        cols[f"MT_{c:03d}"] = (rng.uniform(5, 50) * daily * weekly * np.exp(shared @ rng.normal(size=3) * 0.3)
                               * np.exp(rng.normal(0, 0.08, len(idx))))
    ns["wide"] = pd.DataFrame(cols, index=idx)
else:
    zip_dir = os.path.abspath(args.zip_dir or os.path.dirname(NB_PATH))
    os.chdir(zip_dir)
    exec(find("ZIP_URL ="), ns)
    assert "wide" in ns

# functions and the part 3 set-up, taken from the notebook
exec(find("def usable(v)"), ns)
run_defs(find("def effective_ranks("), ns)
run_defs(find("def to_tensor("), ns)
run_defs(find("def ramp(rec, z, a, b)"), ns)
run_defs(find("def cluster_ci("), ns)
src27 = find("def pick_windows(")
body = ast.parse(src27).body
cut = next(i for i, n in enumerate(body) if isinstance(n, ast.Assign)
           and isinstance(n.targets[0], ast.Name) and n.targets[0].id == "rows")
exec(compile(ast.Module(body[:cut], []), NB_PATH, "exec"), ns)

wide, B2_WIN, b2_channels = ns["wide"], ns["B2_WIN"], ns["b2_channels"]
H_DAY, H_WEEK = ns["H_DAY"], ns["H_WEEK"]
profile_level, weekly_profile_fill = ns["profile_level"], ns["weekly_profile_fill"]
b2_draw, fit_4d, contrast = ns["b2_draw"], ns["fit_4d"], ns["contrast"]
Ridge = ns["Ridge"]
ALPHA = CONFIG["b2_ridge_alpha"]
USE_TENSOR = not args.no_tensor


# ---- added methods ------------------------------------------------------------------------------
def profile_hod(s, level_days=7):
    """profile_level with the hour-of-day mean as the fallback for a slot never seen."""
    v = s.to_numpy(float)
    df = pd.DataFrame({"v": v, "dow": s.index.day_of_week, "h": s.index.hour})
    prof = df.groupby(["dow", "h"])["v"].transform("mean")
    hod = df.groupby("h")["v"].transform("mean")
    prof = prof.fillna(hod).fillna(np.nanmean(v)).to_numpy()
    resid = pd.Series(v - prof, index=s.index)
    level = (resid.rolling(level_days * H_DAY, center=True, min_periods=H_DAY).mean()
             .ffill().bfill().to_numpy())
    return np.where(np.isnan(v), prof + level, v)


def oof_weight(Y_k, m, Zs, idx):
    """Weight of profile_hod from leave-one-visible-day-out errors of profile_hod and ridge."""
    day = np.arange(len(Y_k)) // H_DAY
    ep, er = [], []
    for d in np.unique(day[m]):
        hide = day == d
        fit = m & ~hide
        if fit.sum() < 2 * H_DAY:
            continue
        s = pd.Series(np.where(fit, Y_k, np.nan), index=idx)
        pp = profile_hod(s)[hide & m]
        pr = Ridge(alpha=ALPHA).fit(Zs[fit], Y_k[fit]).predict(Zs[hide & m])
        y = Y_k[hide & m]
        ep.append(np.abs(pp - y).mean() ** 2)           # squared MAE per day, a plain error scale
        er.append(np.abs(pr - y).mean() ** 2)
    if not ep:
        return 0.5
    ip, ir = 1 / max(np.mean(ep), 1e-12), 1 / max(np.mean(er), 1e-12)
    return float(ip / (ip + ir))


def predict_all(Y, M, drop, idx):
    keep = np.setdiff1d(np.arange(Y.shape[1]), drop)
    Z = Y[:, keep]
    Zs = (Z - Z.mean(0)) / Z.std(0)
    P = {k: np.zeros((len(Y), len(drop))) for k in
         ("profile_level", "profile_hod", "ridge", "blend50", "blend_oof")}
    W = np.zeros(len(drop))
    for j, k in enumerate(drop):
        m = M[:, k]
        s = pd.Series(np.where(m, Y[:, k], np.nan), index=idx)
        P["profile_level"][:, j] = profile_level(s)
        P["profile_hod"][:, j] = profile_hod(s)
        P["ridge"][:, j] = Ridge(alpha=ALPHA).fit(Zs[m], Y[m, k]).predict(Zs)
        P["blend50"][:, j] = 0.5 * P["profile_hod"][:, j] + 0.5 * P["ridge"][:, j]
        W[j] = oof_weight(Y[:, k], m, Zs, idx)
        P["blend_oof"][:, j] = W[j] * P["profile_hod"][:, j] + (1 - W[j]) * P["ridge"][:, j]
    if USE_TENSOR:
        T = fit_4d(weekly_profile_fill(Y, M), M, CONFIG["b2_ranks"])
        P["tensor_4d"] = T[:, drop]
    return P, W


def mae_on_block(Pj, Y, drop, block):
    return np.abs(Pj[block] - Y[block][:, drop]).mean(0)


# ---- run --------------------------------------------------------------------------------------
print("windows:", [str(a.date()) for a, _ in B2_WIN], "| channels:", len(b2_channels),
      "| draws:", CONFIG["b2_draws"], "| tensor:", USE_TENSOR)
rows = []
n_total = len(B2_WIN) * CONFIG["b2_draws"] * len(CONFIG["b2_history"])
done = 0
for wi in range(len(B2_WIN)):
    for draw in range(CONFIG["b2_draws"]):
        for hist in CONFIG["b2_history"]:
            Y, M, drop, block, idx = b2_draw(wi, draw, hist)
            P, W = predict_all(Y, M, drop, idx)
            res = {m_: mae_on_block(Pm, Y, drop, block) for m_, Pm in P.items()}
            for j, k in enumerate(drop):
                rows.append(dict(window=wi, draw=draw, history=hist, channel=b2_channels[k],
                                 w_profile=W[j], **{m_: float(v[j]) for m_, v in res.items()}))
            done += 1
            print(f"  {done}/{n_total} cells done, {time.time() - t_start:.0f} s", flush=True)
units = pd.DataFrame(rows)
units.to_csv(os.path.join(args.out_dir, "units.csv"), index=False)

methods = [m_ for m_ in ("profile_level", "profile_hod", "ridge", "blend50", "blend_oof", "tensor_4d")
           if m_ in units]
med = units.groupby("history")[methods].median().round(4)
med.to_csv(os.path.join(args.out_dir, "medians.csv"))
print("\nmedian MAE on the 24 h outage (visible-mean scale), rows: share of own history visible")
print(med.to_string())
mean_tab = units.groupby("history")[methods].mean().round(4)
mean_tab.to_csv(os.path.join(args.out_dir, "means.csv"))
print("\nmean MAE (the median hides the units where the fallback matters):")
print(mean_tab.to_string())
units["fallback_hit"] = units.profile_hod != units.profile_level
print("\nshare of units where the hour-of-day fallback changes the prediction "
      "(a block hour in a day-of-week x hour slot the channel never shows):")
print(units.groupby("history")["fallback_hit"].mean().round(2).to_string())
print("\nmean weight of profile_hod in blend_oof:\n", units.groupby("history")["w_profile"].mean().round(2).to_string())

pairs = [("ridge", "profile_level"),                       # baseline check: -21.7 at 0.2, +18.6 at 0.9
         ("profile_hod", "profile_level"), ("profile_hod", "ridge"),
         ("blend50", "ridge"), ("blend50", "profile_hod"),
         ("blend_oof", "blend50"), ("blend_oof", "ridge"), ("blend_oof", "profile_hod")]
if USE_TENSOR:
    pairs = [("tensor_4d", "ridge")] + pairs + [("blend50", "tensor_4d"), ("blend_oof", "tensor_4d"),
                                                ("profile_hod", "tensor_4d")]
out = []
for hist in CONFIG["b2_history"]:
    d = units[units.history == hist]
    for a, b in pairs:
        out.append(dict(history=hist, **contrast(d, a, b, CONFIG["b2_band"])))
cdf = pd.DataFrame(out)
cdf.to_csv(os.path.join(args.out_dir, "contrasts.csv"), index=False)
# the paired median gap of profile_hod vs profile_level is 0 whenever fewer than half of the units
# are touched, so the same pair is also shown on the touched units alone (exploratory, not a verdict)
sub = []
for hist in CONFIG["b2_history"]:
    d = units[(units.history == hist) & units.fallback_hit]
    if d.channel.nunique() >= 5:
        for a, b in [("profile_hod", "profile_level"), ("profile_hod", "ridge"), ("blend50", "ridge")]:
            sub.append(dict(history=hist, n_units=len(d), **contrast(d, a, b, CONFIG["b2_band"])))
if sub:
    print("\nexploratory: the same contrasts on the units where the fallback is used")
    print(pd.DataFrame(sub).round(1).to_string(index=False))
    pd.DataFrame(sub).to_csv(os.path.join(args.out_dir, "contrasts_fallback_units.csv"), index=False)
print(f"\ncontrasts: per-unit gap 100*(MAE_a/MAE_b - 1), median, 95% CI over channels "
      f"({CONFIG['n_boot']} reps), band {CONFIG['b2_band']}%; negative = a better than b")
print(cdf.round(1).to_string(index=False))

# baseline check against the article's numbers
exp = {("ridge", "profile_level", 0.2): -21.7, ("ridge", "profile_level", 0.9): 18.6,
       ("tensor_4d", "ridge", 0.2): 15.5, ("tensor_4d", "ridge", 0.9): 13.2}
print("\nbaseline check against the article (tolerance 0.15 points):")
for (a, b, h_), v in exp.items():
    r = cdf[(cdf.a == a) & (cdf.b == b) & (cdf.history == h_)]
    if len(r):
        g = float(r.median_gap.iloc[0])
        print(f"  {a} vs {b} at {h_}: article {v:+.1f}, here {g:+.1f} ->", "OK" if abs(g - v) <= 0.15 else "DIFFERS")
if args.synthetic:
    print("(synthetic data: a DIFFERS line is expected)")

with open(os.path.join(args.out_dir, "run_info.txt"), "w") as f:
    f.write(f"notebook sha256[:12] {NB_SHA}\nsynthetic {args.synthetic} quick {args.quick} tensor {USE_TENSOR}\n"
            f"python {sys.version.split()[0]} numpy {np.__version__} pandas {pd.__version__} "
            f"platform {platform.platform()}\nwall time {time.time() - t_start:.0f} s\n"
            f"CONFIG {CONFIG}\n")
print(f"\nDONE in {time.time() - t_start:.0f} s; files in {args.out_dir}")
