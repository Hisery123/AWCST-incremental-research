"""GO-PILOT, zero training: multi-scale / multi-seed consensus on EXISTING CellCharter predictions.

Reads only:
  * predictions already archived in st-clustering-research
      experiments/cellcharter_dlpfc/E3B_E1E2_1200_PREDICTIONS_20261122/predictions/<slice>/<condition>/seed_*/predictions.csv
  * <slice>.h5ad (labels in obs, coordinates in obsm['spatial']) for evaluation only.
Writes only to a NEW output folder. Nothing is trained, nothing existing is modified.

Questions (exploratory, no significance claims):
  A  Does consensus over seeds / scales beat single runs (ARI, NMI, boundary F1)?
  B  Does a label-free spot reliability score localise errors and boundaries?
  C  Boundary-aware fusion v0: coarse-scale consensus in the interior, fine-scale consensus
     on the least reliable 20% of spots (fixed in advance).
  D  Does between-seed stability (label-free) predict which scale is most accurate?

  python ms_consensus_pilot_v1.py --pred_root <...>/predictions --data_dir D:/paper/data/DLPFC \
         --out D:/paper/ms_consensus_pilot --slices 151507 151508 151669 151673
"""
import argparse
import itertools
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import squareform
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.neighbors import NearestNeighbors

CUM = ["cum_L0", "cum_L0_L1", "cum_L0_L1_L2", "cum_L0_L1_L2_L3", "cum_L0_L1_L2_L3_L4"]
FINE, COARSE = "cum_L0_L1", "cum_L0_L1_L2_L3_L4"
LABEL_KEYS = ["cluster", "ground_truth", "layer_guess", "Region", "annotation"]
INVALID = {"nan", "NA", "NaN", "None", "", "unknown", "Unknown"}
LOW_Q = 0.20          # share of spots treated as "unreliable" (fixed before running)

ap = argparse.ArgumentParser()
ap.add_argument("--pred_root", required=True)
ap.add_argument("--data_dir", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--slices", nargs="+", required=True)
ap.add_argument("--label_key")
ap.add_argument("--radius", type=float, default=150.0)
a = ap.parse_args()
out = Path(a.out) / f"ms_consensus_pilot_{datetime.now():%Y%m%d_%H%M%S}"
out.mkdir(parents=True, exist_ok=False)
pd.set_option("display.width", 250, "display.max_rows", 500, "display.max_columns", 60)


def load_slice(sl):
    import scanpy as sc
    ad = sc.read_h5ad(Path(a.data_dir) / f"{sl}.h5ad")
    key = a.label_key or next(c for c in LABEL_KEYS if c in ad.obs)
    return (pd.Index(ad.obs_names.astype(str)), ad.obs[key].astype(str).to_numpy(),
            np.asarray(ad.obsm["spatial"], dtype=float))


def load_preds(sl, barcodes):
    preds = {}
    for cdir in sorted((Path(a.pred_root) / sl).iterdir()):
        for sdir in sorted(cdir.iterdir()):
            p = pd.read_csv(sdir / "predictions.csv", dtype={"barcode": str}).set_index("barcode").cluster
            if not barcodes.isin(p.index).all():
                raise SystemExit(f"BARCODE_MISMATCH {sl} {cdir.name} {sdir.name}: "
                                 f"{int((~barcodes.isin(p.index)).sum())} h5ad barcodes missing in prediction")
            preds[(cdir.name, int(sdir.name.split("_")[1]))] = p.reindex(barcodes).to_numpy().astype(int)
    return preds


def coassoc(parts):
    n = len(parts[0])
    c = np.zeros((n, n), dtype=np.float32)
    for p in parts:
        h = sp.csr_matrix((np.ones(n, dtype=np.float32), (np.arange(n), np.unique(p, return_inverse=True)[1])))
        c += (h @ h.T).toarray()
    return c / len(parts)


def consensus(parts, k):
    """Evidence accumulation (Fred & Jain 2005): average linkage on 1 - co-association."""
    c = coassoc(parts)
    d = 1.0 - c
    np.fill_diagonal(d, 0.0)
    lab = fcluster(linkage(squareform(d, checks=False), method="average"), k, criterion="maxclust")
    # label-free reliability: mean co-association with the spot's own consensus cluster
    rel = np.zeros(len(lab))
    for g in np.unique(lab):
        m = lab == g
        rel[m] = c[np.ix_(m, m)].mean(1)
    return lab, rel


def align_to(pred, base):
    lp, lb = np.unique(pred), np.unique(base)
    cont = np.array([[np.sum((pred == i) & (base == j)) for j in lb] for i in lp])
    r, c = linear_sum_assignment(-cont)
    m = {lp[i]: lb[j] for i, j in zip(r, c)}
    return np.array([m.get(v, -1 - int(v)) for v in pred])


def spatial_edges(coords):
    dist, idx = NearestNeighbors(n_neighbors=6).fit(coords).kneighbors()
    i = np.repeat(np.arange(len(coords)), 6)[dist.ravel() <= a.radius]
    j = idx.ravel()[dist.ravel() <= a.radius]
    e = np.unique(np.sort(np.stack([i, j], 1), 1), axis=0)
    return e[:, 0], e[:, 1]


def boundary_f1(pred, truth, valid, ei, ej):
    ok = valid[ei] & valid[ej]
    ref = (truth[ei] != truth[ej]) & ok
    prd = (pred[ei] != pred[ej]) & ok
    tp = int((ref & prd).sum())
    return 2 * tp / max(int(ref.sum()) + int(prd.sum()), 1)


def score(pred, truth, valid, ei, ej):
    return dict(ARI=adjusted_rand_score(truth[valid], pred[valid]),
                NMI=normalized_mutual_info_score(truth[valid], pred[valid]),
                bF1=boundary_f1(pred, truth, valid, ei, ej))


rowsA, rowsB, rowsD = [], [], []
for sl in a.slices:
    barcodes, truth, coords = load_slice(sl)
    valid = ~np.isin(truth, list(INVALID))
    k = len(np.unique(truth[valid]))
    preds = load_preds(sl, barcodes)
    conds = sorted({c for c, _ in preds})
    seeds = sorted({s for _, s in preds})
    ei, ej = spatial_edges(coords)
    print(f"[{sl}] spots={len(truth)} labelled={int(valid.sum())} K={k} conditions={len(conds)} "
          f"seeds={len(seeds)} predictions={len(preds)} edges={len(ei)}", flush=True)

    single = {}
    for c in conds:
        sc_ = [score(preds[(c, s)], truth, valid, ei, ej) for s in seeds]
        pair = [adjusted_rand_score(preds[(c, s1)], preds[(c, s2)]) for s1, s2 in itertools.combinations(seeds, 2)]
        single[c] = {m: float(np.mean([x[m] for x in sc_])) for m in ("ARI", "NMI", "bF1")}
        rowsA.append(dict(slice=sl, config=f"single_mean:{c}", **single[c]))
        rowsD.append(dict(slice=sl, condition=c, stability=float(np.mean(pair)), **single[c]))

    cons = {}
    for c in CUM:                                            # consensus over 10 seeds, one scale
        cons[c] = consensus([preds[(c, s)] for s in seeds], k)
        rowsA.append(dict(slice=sl, config=f"seed_consensus:{c}", **score(cons[c][0], truth, valid, ei, ej)))
    for name, cs in (("scale_consensus:5cum_x_seeds", CUM), ("all_consensus:10cond_x_seeds", conds)):
        lab, rel = consensus([preds[(c, s)] for c in cs for s in seeds], k)
        cons[name] = (lab, rel)
        rowsA.append(dict(slice=sl, config=name, **score(lab, truth, valid, ei, ej)))

    # B: reliability diagnostics on the coarse-scale consensus
    lab, rel = cons[COARSE]
    low = rel <= np.quantile(rel, LOW_Q)
    al = align_to(lab, pd.factorize(truth)[0])
    correct = (al == pd.factorize(truth)[0]) & valid
    on_ref_boundary = np.zeros(len(truth), dtype=bool)
    refb = (truth[ei] != truth[ej]) & valid[ei] & valid[ej]
    on_ref_boundary[ei[refb]] = True
    on_ref_boundary[ej[refb]] = True
    rowsB.append(dict(slice=sl, acc_low_rel=correct[low & valid].mean(), acc_high_rel=correct[~low & valid].mean(),
                      boundary_share_low_rel=on_ref_boundary[low & valid].mean(),
                      boundary_share_high_rel=on_ref_boundary[~low & valid].mean(),
                      boundary_share_all=on_ref_boundary[valid].mean()))

    # C: boundary-aware fusion v0
    fine = align_to(cons[FINE][0], lab)
    fused = np.where(low, fine, lab)
    rowsA.append(dict(slice=sl, config="fusion_v0:coarse_interior+fine_on_low20%", **score(fused, truth, valid, ei, ej)))
    rnd = np.random.default_rng(0).permutation(low)          # control: same share, random spots
    rowsA.append(dict(slice=sl, config="control:fine_on_random20%", **score(np.where(rnd, fine, lab), truth, valid, ei, ej)))
    np.savetxt(out / f"{sl}_coarse_consensus.txt", lab, fmt="%d")
    np.savetxt(out / f"{sl}_reliability.txt", rel, fmt="%.5f")
    np.savetxt(out / f"{sl}_fusion_v0.txt", fused, fmt="%d")

A = pd.DataFrame(rowsA)
B = pd.DataFrame(rowsB)
D = pd.DataFrame(rowsD)
A.to_csv(out / "A_C_scores.csv", index=False)
B.to_csv(out / "B_reliability.csv", index=False)
D.to_csv(out / "D_stability.csv", index=False)

print("\n=========== A / C: per slice ===========")
for m in ("ARI", "NMI", "bF1"):
    t = A.pivot_table(index="config", columns="slice", values=m, sort=False)
    t["mean"] = t.mean(1)
    print(f"\n-- {m}")
    print(t.round(4).to_string())
ref = A[A.config == f"single_mean:{COARSE}"].set_index("slice")
print(f"\n-- difference vs single_mean:{COARSE} (slices with ARI gain >= 0.02 / total)")
for cfg, g in A.groupby("config", sort=False):
    g = g.set_index("slice")
    d = g[["ARI", "NMI", "bF1"]] - ref[["ARI", "NMI", "bF1"]]
    print(f"{cfg:45s} dARI={d.ARI.mean():+.4f} dNMI={d.NMI.mean():+.4f} dbF1={d.bF1.mean():+.4f} "
          f"ARI>=+0.02: {int((d.ARI >= 0.02).sum())}/{len(d)}  bF1>0: {int((d.bF1 > 0).sum())}/{len(d)}")

print("\n=========== B: reliability (coarse-scale consensus, lowest 20% vs rest) ===========")
print(B.round(4).to_string(index=False))

print("\n=========== D: does label-free stability pick the accurate scale? ===========")
rows = []
for sl, g in D.groupby("slice"):
    rho = spearmanr(g.stability, g.ARI).correlation
    pick = g.loc[g.stability.idxmax()]
    rows.append(dict(slice=sl, spearman_stability_vs_ARI=rho, picked=pick.condition, ARI_picked=pick.ARI,
                     ARI_default_coarse=float(g[g.condition == COARSE].ARI.iloc[0]), ARI_oracle_best=g.ARI.max(),
                     ARI_mean_over_conditions=g.ARI.mean()))
print(pd.DataFrame(rows).round(4).to_string(index=False))
print(f"\nSaved to {out}")
print("Note: bF1 here is a strict edge-level F1 on a 6-nearest-neighbour graph; it is a pilot metric and is "
      "not the frozen E3b line-graph metric. Single-slice numbers are exploratory.")
