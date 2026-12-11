"""Zero-training checks (no model is trained, nothing existing is modified).

Check 1  smoothed-PCA baseline: does the network add value over spatial smoothing?
         X (same preprocessing as M0) -> S^t X -> PCA20/50 -> kmeans / mclust EEE
         -> with and without refine50.  S is the same normalised spatial adjacency
         the model uses.  t = 0,1,2,3 are all reported; t = 2 is the comparator
         fixed in advance (the model aggregates twice: encoder + decoder).
Check 2  multi-seed consensus on EXISTING predictions (pred_*.txt in results_v2):
         pairwise ARI between seeds (stability), single-run ARI, and ARI of a
         label-aligned majority vote over seeds.

  python zero_train_check.py --slices 151507 151508 151669 151673

Environment: AWCST_DATA_DIR (folder with <slice>.h5ad), AWCST_OUT_DIR (results_v2),
RSCRIPT (optional). Output goes to a new folder <AWCST_OUT_DIR>/zero_train_check_<time>/.
"""
import argparse
import itertools
import os
import shutil
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, homogeneity_score,
                             normalized_mutual_info_score)

import awcst2

ap = argparse.ArgumentParser()
ap.add_argument("--slices", nargs="+", required=True)
ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
ap.add_argument("--norm_scope", default="all")       # M0 protocol
ap.add_argument("--zero_center", type=int, default=1)
ap.add_argument("--sym", type=int, default=0)
ap.add_argument("--ref_tag", default="M0_fixedw")
ap.add_argument("--cluster", default="mclust_EEE", help="clusterer of the predictions used in check 2")
ap.add_argument("--skip", choices=["none", "check1", "check2"], default="none")
a = ap.parse_args()

data_dir = Path(os.environ["AWCST_DATA_DIR"])
root = Path(os.environ.get("AWCST_OUT_DIR", "results_v2"))
out = root / f"zero_train_check_{datetime.now():%Y%m%d_%H%M%S}"
out.mkdir(parents=True, exist_ok=False)
rscript = os.environ.get("RSCRIPT") or shutil.which("Rscript")
SEED = 42
pd.set_option("display.width", 250, "display.max_rows", 500, "display.max_columns", 50)


def scores(truth, valid, pred):
    return dict(ARI=adjusted_rand_score(truth[valid], pred[valid]),
                NMI=normalized_mutual_info_score(truth[valid], pred[valid]),
                HS=homogeneity_score(truth[valid], pred[valid]))


def spatial_operator(edges, n, symmetric):
    adj = awcst2.binary_adj(edges, n, symmetric) + sp.eye(n, format="csr")
    d = np.asarray(adj.sum(1)).ravel()
    dinv = sp.diags(np.power(np.maximum(d, 1.0), -0.5))
    return (dinv @ adj @ dinv).tocsr()


prepared = {}
for sl in a.slices:
    prepared[sl] = awcst2.prepare(str(data_dir / f"{sl}.h5ad"), a.norm_scope, bool(a.zero_center))

# ------------------------------------------------------------------ check 1
rows1 = []
if a.skip != "check1":
    for sl, data in prepared.items():
        truth, coords = data["truth"], data["coords"]
        valid = ~np.isin(truth, list(awcst2.INVALID))
        k = len(np.unique(truth[valid]))
        n = len(truth)
        S = spatial_operator(data["e_s"], n, bool(a.sym))
        x = data["X"].astype(np.float64)
        for t in range(4):
            if t > 0:
                x = S @ x
            for dim in (20, 50):
                z = PCA(n_components=dim, svd_solver="randomized", random_state=SEED).fit_transform(x)
                preds = {"kmeans": KMeans(k, n_init=20, random_state=SEED).fit_predict(z)}
                status = {"kmeans": "ok"}
                if rscript is None:
                    preds["mclust_EEE"], status["mclust_EEE"] = None, "no_Rscript"
                else:
                    try:
                        preds["mclust_EEE"] = awcst2.mclust(z, k, SEED, out / "_mclust", rscript)
                        status["mclust_EEE"] = "ok"
                    except Exception as e:
                        preds["mclust_EEE"], status["mclust_EEE"] = None, f"failed:{type(e).__name__}"
                for cl, p in preds.items():
                    for post in ("none", "refine50"):
                        row = dict(slice=sl, smooth_steps=t, input=f"pca{dim}", cluster=cl, post=post,
                                   k=k, n_valid=int(valid.sum()), status=status[cl],
                                   ARI=np.nan, NMI=np.nan, HS=np.nan)
                        if p is not None:
                            q = p if post == "none" else awcst2.refine(p, coords)
                            row.update(scores(truth, valid, q))
                            np.savetxt(out / f"pred_smooth{t}_{sl}_pca{dim}_{cl}_{post}.txt", q, fmt="%d")
                        rows1.append(row)
            print(f"[check1 {sl}] smooth_steps={t} done", flush=True)
    c1 = pd.DataFrame(rows1)
    c1.to_csv(out / "check1_smoothed_pca.csv", index=False)
    print("\n================ CHECK 1: smoothed-PCA baseline (no network) ================")
    print("status:", c1.status.value_counts().to_dict())
    for metric in ("ARI", "NMI"):
        print(f"\n-- mean {metric} over slices")
        print(c1.pivot_table(index="smooth_steps", columns=["input", "cluster", "post"],
                             values=metric).round(3).to_string())
    print("\n-- per slice ARI, pca20 / mclust_EEE / none (primary setting)")
    pr = c1[(c1.input == "pca20") & (c1.cluster == "mclust_EEE") & (c1.post == "none")]
    print(pr.pivot_table(index="smooth_steps", columns="slice", values="ARI").round(3).to_string())

# reference numbers from the trained runs
ref = None
allf = root / "all_metrics.csv"
if allf.exists():
    m = pd.read_csv(allf, dtype={"slice": str})
    m = m[m.slice.isin(a.slices) & m.seed.isin(a.seeds)]
    m = m.drop_duplicates(["tag", "slice", "seed", "input", "cluster", "post"], keep="first")
    ref = m[m.tag == a.ref_tag]
    if not ref.empty:
        print(f"\n-- trained reference {a.ref_tag}: mean ARI over slices x seeds")
        print(ref.pivot_table(index="tag", columns=["input", "cluster", "post"], values="ARI").round(3).to_string())
        print(f"-- trained reference {a.ref_tag}: per slice ARI, rec_pca20 / mclust_EEE / none")
        rp = ref[(ref.input == "rec_pca20") & (ref.cluster == "mclust_EEE") & (ref.post == "none")]
        print(rp.pivot_table(index="tag", columns="slice", values="ARI").round(3).to_string())
else:
    print(f"\n(no {allf}; trained reference not printed)")


# ------------------------------------------------------------------ check 2
def align(pred, base, k):
    """Relabel pred to best match base (Hungarian on the contingency table)."""
    lp, lb = np.unique(pred), np.unique(base)
    cont = np.array([[np.sum((pred == i) & (base == j)) for j in lb] for i in lp])
    r, c = linear_sum_assignment(-cont)
    mapping = {lp[i]: lb[j] for i, j in zip(r, c)}
    nxt = max(lb.max(), lp.max()) + 1
    return np.array([mapping.get(v, nxt + int(v)) for v in pred])


def majority(preds):
    base = preds[0]
    al = np.stack([base] + [align(p, base, None) for p in preds[1:]])
    outp = np.empty_like(base)
    for i in range(al.shape[1]):
        vals, cnt = np.unique(al[:, i], return_counts=True)
        outp[i] = base[i] if cnt.max() == 1 else vals[cnt.argmax()]   # full tie -> first seed
    return outp


rows2, missing = [], []
if a.skip != "check2" and allf.exists():
    tags = sorted(t for t in m.tag.unique() if not t.startswith(("P0", "SMOKE")))
    runs = m.drop_duplicates(["tag", "slice", "seed"])[["tag", "slice", "seed", "run_dir"]]
    for tag in tags:
        for sl in a.slices:
            truth = prepared[sl]["truth"]
            coords = prepared[sl]["coords"]
            valid = ~np.isin(truth, list(awcst2.INVALID))
            for inp in ("rec_pca20", "rec_pca50", "emb"):
                preds = []
                for seed in a.seeds:
                    r = runs[(runs.tag == tag) & (runs.slice == sl) & (runs.seed == seed)]
                    f = (root / r.run_dir.iloc[0] / f"pred_{inp}_{a.cluster}_none.txt") if len(r) else None
                    if f is None or not f.exists():
                        missing.append((tag, sl, seed, inp))
                        continue
                    p = np.loadtxt(f, dtype=int)
                    if len(p) != len(truth):
                        missing.append((tag, sl, seed, inp + ":length_mismatch"))
                        continue
                    preds.append(p)
                if len(preds) < 2:
                    continue
                single = [adjusted_rand_score(truth[valid], p[valid]) for p in preds]
                pair = [adjusted_rand_score(x_, y_) for x_, y_ in itertools.combinations(preds, 2)]
                cons = majority(preds)
                rows2.append(dict(tag=tag, slice=sl, input=inp, n_seeds=len(preds),
                                  single_mean=np.mean(single), single_min=np.min(single),
                                  single_max=np.max(single), between_seed_ARI=np.mean(pair),
                                  consensus_ARI=adjusted_rand_score(truth[valid], cons[valid]),
                                  consensus_refine_ARI=adjusted_rand_score(
                                      truth[valid], awcst2.refine(cons, coords)[valid])))
    print("\n================ CHECK 2: multi-seed consensus on existing predictions ================")
    if missing:
        print(f"missing prediction files: {len(missing)} (first 10: {missing[:10]})")
        print("-> these are local files named pred_<input>_<cluster>_none.txt inside each run folder; "
              "absence is NOT an experiment failure.")
    if rows2:
        c2 = pd.DataFrame(rows2)
        c2["gain"] = c2.consensus_ARI - c2.single_mean
        c2.to_csv(out / "check2_seed_consensus.csv", index=False)
        for inp in ("rec_pca20", "rec_pca50", "emb"):
            s = c2[c2.input == inp]
            if s.empty:
                continue
            print(f"\n-- input = {inp}, clusterer = {a.cluster}: mean over slices")
            g = s.groupby("tag")
            print(pd.DataFrame({
                "slices": g.size(), "single_mean": g.single_mean.mean(),
                "between_seed_ARI": g.between_seed_ARI.mean(),
                "consensus_ARI": g.consensus_ARI.mean(), "gain": g.gain.mean(),
                "slices_gain>=0.02": g.gain.apply(lambda v: int((v >= 0.02).sum())),
                "consensus_refine": g.consensus_refine_ARI.mean()}).round(3).to_string())
        print(f"\n-- per slice, input = rec_pca20, tag = {a.ref_tag}")
        print(c2[(c2.input == "rec_pca20") & (c2.tag == a.ref_tag)].round(3).to_string(index=False))
    else:
        print("no usable prediction files found; check 2 produced no table.")

print(f"\nSaved to: {out}")
print("Reading guide (fixed before running):")
print(" C1: compare smooth_steps=2, pca20/mclust_EEE/none with the trained reference in the same setting.")
print("     baseline >= reference - 0.02  -> the network adds no attributable value on these slices.")
print("     reference - baseline > 0.05   -> the network contributes beyond smoothing.")
print(" C2: between_seed_ARI high (>0.8) with low ARI to annotation -> errors are systematic, not seed noise.")
print("     consensus gain >= 0.02 on >= 3 of 4 slices -> seed instability is a material bottleneck.")
