#!/usr/bin/env python3
"""Replication of the shared 24-hour outage test (part 3 of tensor_double_decomposition) on channels the
notebook does not use, for profile_level, profile_hod, ridge and tensor_4d. Rules: results/imputation/
channel_fallback/replication/PREREG.md, written before the run.

Reuses channel_fallback_check.py up to its added methods (data, notebook helpers, profile_hod, predict_all), so
nothing is copied. Group 0 is the notebook's own 24 channels (check against the first run's units.csv).
Run: python -I channel_fallback_replication.py --zip-dir <dir with the zip> --out-dir <absolute dir> [--groups 0,1,2,3,4,5]
"""
import argparse, os, sys, time
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--zip-dir", required=True)
ap.add_argument("--out-dir", required=True)
ap.add_argument("--groups", default="0,1,2,3,4,5")
ap.add_argument("--first-units", default=None, help="units.csv of the first run, to check group 0")
mine = ap.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "channel_fallback_check.py")
os.makedirs(mine.out_dir, exist_ok=True)
sys.argv = ["x", "--zip-dir", mine.zip_dir, "--out-dir", mine.out_dir]
text = open(SRC).read()
g = {"__name__": "main", "__file__": SRC}
exec(compile(text[:text.index("# ---- run ---")], SRC, "exec"), g)       # everything before the run loop
ns, CONFIG, wide = g["ns"], g["CONFIG"], g["wide"]
usable, B2_WIN = ns["usable"], g["B2_WIN"]
elig = [c for c in wide.columns
        if all(usable(wide.loc[a:b, c].to_numpy(float)) and not wide.loc[a:b, c].isna().any() for a, b in B2_WIN)]
assert elig[:24] == list(g["b2_channels"])
size = CONFIG["b2_channels"]
groups = {0: elig[:size]} | {k: elig[size * k: size * (k + 1)] for k in range(1, 6)}
print({k: (v[0], v[-1], len(v)) for k, v in groups.items()})

rows, t0 = [], time.time()
for gi in [int(x) for x in mine.groups.split(",")]:
    ns["b2_channels"] = groups[gi]
    for wi in range(len(B2_WIN)):
        for draw in range(CONFIG["b2_draws"]):
            for hist in CONFIG["b2_history"]:
                CONFIG["seed"] = gi                      # window draws and masks; restored below
                Y, M, drop, block, idx = ns["b2_draw"](wi, draw, hist)
                CONFIG["seed"] = 0
                P, W = g["predict_all"](Y, M, drop, idx)
                res = {m_: g["mae_on_block"](P[m_], Y, drop, block) for m_ in
                       ("profile_level", "profile_hod", "ridge", "tensor_4d")}
                for j, k in enumerate(drop):
                    rows.append(dict(group=gi, window=wi, draw=draw, history=hist, channel=groups[gi][k],
                                     **{m_: float(v[j]) for m_, v in res.items()}))
    print(f"group {gi} done, {time.time() - t0:.0f} s", flush=True)
units = pd.DataFrame(rows)
units["fallback_hit"] = units.profile_hod != units.profile_level
units.to_csv(os.path.join(mine.out_dir, "units_replication.csv"), index=False)

if mine.first_units and 0 in units.group.values:
    ref = pd.read_csv(mine.first_units)
    m = units[units.group == 0].merge(ref, on=["window", "draw", "history", "channel"], suffixes=("", "_ref"))
    d = max(np.abs(m[c] - m[c + "_ref"]).max() for c in ("profile_level", "profile_hod", "ridge", "tensor_4d"))
    print(f"group 0 against the first run: {len(m)} of {(units.group == 0).sum()} units matched, max abs diff {d:.2e}")

contrast, band = ns["contrast"], CONFIG["b2_band"]
def boot_ratio(d, a, b, reps=4000, seed=0):
    rng = np.random.default_rng(seed)
    ch = d.channel.unique(); by = {c: d[d.channel == c] for c in ch}
    r = []
    for _ in range(reps):
        s = pd.concat([by[c] for c in rng.choice(ch, len(ch))])
        r.append(100 * (s[a].mean() / s[b].mean() - 1))
    return np.percentile(r, [2.5, 97.5])

pairs = [("profile_hod", "ridge"), ("ridge", "profile_level"), ("tensor_4d", "ridge"), ("profile_hod", "tensor_4d"),
         ("profile_hod", "profile_level")]
out = []
for label, sel in (("new 1-5", units.group >= 1), ("all 0-5", units.group >= 0)):
    for hist in CONFIG["b2_history"]:
        d = units[sel & (units.history == hist)]
        for a, b in pairs:
            r = contrast(d, a, b, band)
            lo, hi = boot_ratio(d, a, b)
            out.append(dict(set=label, history=hist, n_units=len(d), n_channels=d.channel.nunique(), **r,
                            ratio_means=100 * (d[a].mean() / d[b].mean() - 1), ratio_lo=lo, ratio_hi=hi,
                            share_a_better=float((d[a] < d[b]).mean())))
cdf = pd.DataFrame(out); cdf.to_csv(os.path.join(mine.out_dir, "contrasts_replication.csv"), index=False)
print(cdf.round(1).to_string(index=False))

pg = []
for gi in sorted(units.group.unique()):
    d = units[(units.group == gi) & (units.history == 0.2)]
    r = contrast(d, "profile_hod", "ridge", band)
    pg.append(dict(group=gi, n_channels=d.channel.nunique(), median_gap=r["median_gap"], lo=r["lo"], hi=r["hi"],
                   verdict=r["verdict"], hit_share=d.fallback_hit.mean()))
pgd = pd.DataFrame(pg); pgd.to_csv(os.path.join(mine.out_dir, "primary_by_group.csv"), index=False)
print("\nprimary contrast (profile_hod vs ridge, 20%) per group:\n", pgd.round(1).to_string(index=False))

sub = []
for label, sel in (("new 1-5", units.group >= 1), ("all 0-5", units.group >= 0)):
    for hit in (True, False):
        d = units[sel & (units.history == 0.2) & (units.fallback_hit == hit)]
        if d.channel.nunique() >= 5:
            for a, b in (("profile_hod", "ridge"), ("ridge", "profile_level")):
                sub.append(dict(set=label, fallback_hit=hit, n_units=len(d), **contrast(d, a, b, band)))
pd.DataFrame(sub).to_csv(os.path.join(mine.out_dir, "contrasts_by_hit.csv"), index=False)
print("\nby fallback_hit (20%):\n", pd.DataFrame(sub).round(1).to_string(index=False))
means = units.groupby(["group", "history"])[["profile_level", "profile_hod", "ridge", "tensor_4d"]].mean().round(4)
means.to_csv(os.path.join(mine.out_dir, "means_replication.csv"))
meds = units.groupby("history")[["profile_level", "profile_hod", "ridge", "tensor_4d"]].median().round(4)
print("\nmedians (new + original):\n", meds.to_string())
print(f"\nDONE in {time.time() - t0:.0f} s")
