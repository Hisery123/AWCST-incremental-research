"""Summarise results_v2/all_metrics.csv with the pre-registered comparisons.

  python summarize.py --ref P0_legacy            # P0
  python summarize.py --ref M0_fixedw --prefix M0 A1 A2 B_ C_   # P1

Primary metric (fixed in EXPERIMENT_PLAN_V2): rec_pca20 + mclust_EEE + no refinement.
Prints tables only; it never edits or deletes results. Paste the full output back.
"""
import argparse
import os
from pathlib import Path

import pandas as pd

DONOR = {**{s: "D1" for s in ("151507", "151508", "151509", "151510")},
         **{s: "D2" for s in ("151669", "151670", "151671", "151672")},
         **{s: "D3" for s in ("151673", "151674", "151675", "151676")}}

ap = argparse.ArgumentParser()
ap.add_argument("--csv")
ap.add_argument("--ref", required=True, help="reference tag for paired differences")
ap.add_argument("--prefix", nargs="*", help="keep tags starting with any of these")
ap.add_argument("--input", default="rec_pca20")
ap.add_argument("--cluster", default="mclust_EEE")
ap.add_argument("--post", default="none")
a = ap.parse_args()

csv = a.csv or str(Path(os.environ.get("AWCST_OUT_DIR", "results_v2")) / "all_metrics.csv")
d = pd.read_csv(csv, dtype={"slice": str})
if a.prefix:
    d = d[d.tag.apply(lambda t: any(t.startswith(p) for p in a.prefix)) | (d.tag == a.ref)]
pd.set_option("display.width", 250, "display.max_rows", 500, "display.max_columns", 50)

print(f"== file: {csv}  rows: {len(d)}")
print("== run status (all inputs):")
print(d.groupby(["tag", "status"]).size().unstack(fill_value=0).to_string())
dup = d.groupby(["tag", "slice", "seed", "input", "cluster", "post"]).size()
if (dup > 1).any():
    print(f"!! {int((dup > 1).sum())} duplicated (tag,slice,seed,...) cells: later reruns exist; "
          "the summary below uses the FIRST run of each cell and ignores later ones.")
d = d.drop_duplicates(["tag", "slice", "seed", "input", "cluster", "post"], keep="first")

print("\n== mean ARI over slices x seeds, every evaluation setting (context, not for selection):")
ctx = d.pivot_table(index="tag", columns=["input", "cluster", "post"], values="ARI", aggfunc="mean")
print(ctx.round(3).to_string())

p = d[(d.input == a.input) & (d.cluster == a.cluster) & (d.post == a.post)]
print(f"\n== PRIMARY: {a.input} / {a.cluster} / {a.post}")
print("-- per run ARI:")
print(p.pivot_table(index=["slice", "seed"], columns="tag", values="ARI").round(4).to_string())
g = p.groupby("tag")
print("\n-- per tag (n runs, n non-missing, mean/sd of ARI, NMI, HS, spot-weight sd):")
print(pd.DataFrame({
    "n": g.size(), "n_ok": g.ARI.count(),
    "ARI_mean": g.ARI.mean(), "ARI_sd": g.ARI.std(),
    "NMI_mean": g.NMI.mean(), "HS_mean": g.HS.mean(),
    "w_s_std": g.w_s_std.mean(), "train_sec": g.train_sec.mean()}).round(4).to_string())

ref = p[p.tag == a.ref].set_index(["slice", "seed"])
if ref.empty:
    raise SystemExit(f"reference tag {a.ref} has no rows for the primary setting")
rows = []
for tag, t in p[p.tag != a.ref].groupby("tag"):
    t = t.set_index(["slice", "seed"])
    j = t.join(ref, rsuffix="_ref", how="inner").dropna(subset=["ARI", "ARI_ref"])
    if j.empty:
        rows.append(dict(tag=tag, pairs=0))
        continue
    dari, dnmi = j.ARI - j.ARI_ref, j.NMI - j.NMI_ref
    donors = dari.groupby(j.index.get_level_values("slice").map(lambda s: DONOR.get(s, s))).mean()
    rows.append(dict(tag=tag, pairs=len(j), dARI_mean=dari.mean(), dARI_sd=dari.std(),
                     wins=int((dari > 0).sum()), dNMI_mean=dnmi.mean(),
                     donors_pos=f"{int((donors > 0).sum())}/{len(donors)}",
                     by_donor=" ".join(f"{k}:{v:+.3f}" for k, v in donors.items())))
print(f"\n-- paired difference vs {a.ref} (same slice and seed):")
print(pd.DataFrame(rows).round(4).to_string(index=False))
print("\nNote: seeds are technical repeats; donors (D1-D3) are the independent units. No test is run here.")
