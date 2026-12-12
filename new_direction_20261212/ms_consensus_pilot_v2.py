"""GO-PILOT round 2, zero training: reliability-guided spatial refinement of a consensus partition.

Mechanism under test (one mechanism, fixed before running):
  co-association-weighted Potts refinement ("CoPotts").
  * soft membership  q[i,k] = mean co-association of spot i with the members of consensus cluster k
  * edge weight      w[i,j] = co-association of spatial neighbours i and j (low across unstable borders)
  * ICM on           log q[i,k] + beta * sum_j w[i,j] * [label_j == k]          (beta = 1.0 primary)
  No ground-truth label, no expression feature and no training is used; only archived predictions
  and spot coordinates. Background: contrast-sensitive Potts / MRF regularisation (Besag 1986 ICM;
  Boykov & Jolly 2001), evidence-accumulation consensus (Fred & Jain 2005).

Reads the same inputs as v1 and writes only to a NEW folder. v1 results stay untouched.

  python ms_consensus_pilot_v2.py --pred_root <...>/predictions --data_dir D:/paper/data/DLPFC \
         --out D:/paper/ms_consensus_pilot --slices 151507 151508 151669 151673 --label_key cluster
"""
import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import squareform
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.neighbors import NearestNeighbors

COARSE = "cum_L0_L1_L2_L3_L4"
LABEL_KEYS = ["cluster", "ground_truth", "layer_guess", "Region", "annotation"]
INVALID = {"nan", "NA", "NaN", "None", "", "unknown", "Unknown"}
BETAS = (0.5, 1.0, 2.0)      # 1.0 is the primary setting; the others are sensitivity rows
N_ITER = 10

ap = argparse.ArgumentParser()
ap.add_argument("--pred_root", required=True)
ap.add_argument("--data_dir", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--slices", nargs="+", required=True)
ap.add_argument("--label_key")
ap.add_argument("--radius", type=float, default=150.0)
a = ap.parse_args()
out = Path(a.out) / f"ms_consensus_pilot_v2_{datetime.now():%Y%m%d_%H%M%S}"
out.mkdir(parents=True, exist_ok=False)
pd.set_option("display.width", 250, "display.max_rows", 500, "display.max_columns", 60)


# ----------------------------------------------------------------- io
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
                raise SystemExit(f"BARCODE_MISMATCH {sl} {cdir.name} {sdir.name}")
            preds[(cdir.name, int(sdir.name.split("_")[1]))] = p.reindex(barcodes).to_numpy().astype(int)
    return preds


# ----------------------------------------------------------------- consensus
def onehot(lab):
    u, inv = np.unique(lab, return_inverse=True)
    return sp.csr_matrix((np.ones(len(lab), dtype=np.float32), (np.arange(len(lab)), inv)),
                         shape=(len(lab), len(u))), u


def coassoc(parts):
    n = len(parts[0])
    c = np.zeros((n, n), dtype=np.float32)
    for p in parts:
        h, _ = onehot(p)
        c += (h @ h.T).toarray()
    return c / len(parts)


def eac(c, k):
    d = 1.0 - c
    np.fill_diagonal(d, 0.0)
    return fcluster(linkage(squareform(d, checks=False), method="average"), k, criterion="maxclust")


def soft_membership(c, lab):
    """q[i,k]: mean co-association of spot i with the other members of cluster k (rows sum to 1)."""
    h, u = onehot(lab)
    hd = h.toarray()
    size = hd.sum(0)
    tot = c @ hd - hd * np.diag(c)[:, None]            # exclude the spot itself
    q = tot / np.maximum(size[None, :] - hd, 1.0)
    q = np.maximum(q, 1e-6)
    return q / q.sum(1, keepdims=True), u


# ----------------------------------------------------------------- spatial
def spatial_graph(coords):
    dist, idx = NearestNeighbors(n_neighbors=6).fit(coords).kneighbors()
    i = np.repeat(np.arange(len(coords)), 6)[dist.ravel() <= a.radius]
    j = idx.ravel()[dist.ravel() <= a.radius]
    e = np.unique(np.sort(np.stack([i, j], 1), 1), axis=0)
    return e[:, 0], e[:, 1]


def sym_matrix(ei, ej, w, n):
    m = sp.coo_matrix((np.r_[w, w], (np.r_[ei, ej], np.r_[ej, ei])), shape=(n, n))
    return m.tocsr()


def potts_icm(q, w, beta, seed=0):
    """Half of the spots (random, seeded) are updated per iteration to avoid oscillation."""
    rng = np.random.default_rng(seed)
    lab = q.argmax(1)
    unary = np.log(q)
    k = q.shape[1]
    for _ in range(N_ITER):
        h = sp.csr_matrix((np.ones(len(lab), dtype=np.float32), (np.arange(len(lab)), lab)),
                          shape=(len(lab), k))
        new = (unary + beta * (w @ h).toarray()).argmax(1)
        upd = rng.random(len(lab)) < 0.5
        if not (new[upd] != lab[upd]).any() and not (new != lab).any():
            break
        lab = np.where(upd, new, lab)
    return lab


def majority_refine(lab, w_bin):
    """Standard control: one pass of majority vote over the spot and its spatial neighbours."""
    h, u = onehot(lab)
    return u[np.asarray((w_bin @ h + h).toarray()).argmax(1)]


# ----------------------------------------------------------------- evaluation
def boundary_f1(pred, truth, valid, ei, ej):
    ok = valid[ei] & valid[ej]
    ref = (truth[ei] != truth[ej]) & ok
    prd = (pred[ei] != pred[ej]) & ok
    tp = int((ref & prd).sum())
    return 2 * tp / max(int(ref.sum()) + int(prd.sum()), 1)


def matched_correct(pred, truth, valid):
    """Hungarian matching on VALID spots only; returns a boolean 'correct' vector (False if invalid)."""
    t = pd.factorize(truth[valid])[0]
    p = pd.factorize(pred[valid])[0]
    cont = np.zeros((p.max() + 1, t.max() + 1), dtype=np.int64)
    np.add.at(cont, (p, t), 1)
    r, c = linear_sum_assignment(-cont)
    m = dict(zip(r, c))
    ok = np.zeros(len(pred), dtype=bool)
    ok[np.flatnonzero(valid)] = np.array([m.get(x, -1) for x in p]) == t
    return ok


def score(pred, truth, valid, ei, ej):
    return dict(ARI=adjusted_rand_score(truth[valid], pred[valid]),
                NMI=normalized_mutual_info_score(truth[valid], pred[valid]),
                bF1=boundary_f1(pred, truth, valid, ei, ej),
                acc=matched_correct(pred, truth, valid)[valid].mean(),
                K_actual=int(len(np.unique(pred))))


def auroc(score_, positive):
    r = rankdata(score_)
    n1, n0 = positive.sum(), (~positive).sum()
    return float((r[positive].sum() - n1 * (n1 + 1) / 2) / max(n1 * n0, 1))


rows, rel_rows, chg_rows, coh_rows = [], [], [], []
for sl in a.slices:
    barcodes, truth, coords = load_slice(sl)
    valid = ~np.isin(truth, list(INVALID))
    k = len(np.unique(truth[valid]))
    n = len(truth)
    preds = load_preds(sl, barcodes)
    conds = sorted({c for c, _ in preds})
    seeds = sorted({s for _, s in preds})
    ei, ej = spatial_graph(coords)
    w_bin = sym_matrix(ei, ej, np.ones(len(ei), dtype=np.float32), n)
    print(f"[{sl}] spots={n} labelled={int(valid.sum())} oracle_K={k} conditions={len(conds)} "
          f"seeds={len(seeds)} edges={len(ei)}", flush=True)

    def add(cfg, pred):
        rows.append(dict(slice=sl, config=cfg, **score(pred, truth, valid, ei, ej)))

    # baselines on single runs (largest scale), averaged over seeds
    sing = [score(preds[(COARSE, s)], truth, valid, ei, ej) for s in seeds]
    rows.append(dict(slice=sl, config="single_mean:coarse", **{m: float(np.mean([x[m] for x in sing])) for m in sing[0]}))
    sref = [score(majority_refine(preds[(COARSE, s)], w_bin), truth, valid, ei, ej) for s in seeds]
    rows.append(dict(slice=sl, config="single_mean:coarse+majority", **{m: float(np.mean([x[m] for x in sref])) for m in sref[0]}))

    # label-free spatial coherence of every archived run vs its accuracy (diagnostic only)
    for (c_, s_), p in preds.items():
        coh_rows.append(dict(slice=sl, condition=c_, seed=s_, coherence=float((p[ei] == p[ej]).mean()),
                             ARI=adjusted_rand_score(truth[valid], p[valid])))

    pools = {"seeds10_coarse": [preds[(COARSE, s)] for s in seeds],
             "all100": [preds[(c, s)] for c in conds for s in seeds]}
    for pname, parts in pools.items():
        c = coassoc(parts)
        base = eac(c, k)
        q, u = soft_membership(c, base)
        base0 = u[q.argmax(1)]                       # argmax of soft membership (no spatial term)
        w_co = sym_matrix(ei, ej, c[ei, ej], n)
        add(f"{pname}|consensus(v1)", base)
        add(f"{pname}|consensus+softargmax", base0)
        add(f"{pname}|consensus+majority", majority_refine(base, w_bin))
        for beta in BETAS:
            add(f"{pname}|consensus+Potts_uniform_b{beta}", u[potts_icm(q, w_bin, beta)])
            cop = u[potts_icm(q, w_co, beta)]
            add(f"{pname}|consensus+CoPotts_b{beta}", cop)
            if beta == 1.0:
                np.savetxt(out / f"{sl}_{pname}_CoPotts_b1.txt", cop, fmt="%d")
                ok0, ok1 = matched_correct(base, truth, valid), matched_correct(cop, truth, valid)
                ch = (base != cop) & valid
                chg_rows.append(dict(slice=sl, pool=pname, changed_share=ch[valid].mean(),
                                     wrong_to_right=int((~ok0 & ok1 & ch).sum()),
                                     right_to_wrong=int((ok0 & ~ok1 & ch).sum()),
                                     wrong_to_wrong=int((~ok0 & ~ok1 & ch).sum())))
        # reliability diagnostics (label-free score, evaluated post hoc on valid spots)
        rel = q.max(1)
        ok = matched_correct(base, truth, valid)
        order = np.argsort(rel[valid], kind="stable")
        low = np.zeros(int(valid.sum()), dtype=bool)
        low[order[: int(round(0.2 * valid.sum()))]] = True          # exact 20% by rank, ties broken by order
        onb = np.zeros(n, dtype=bool)
        refb = (truth[ei] != truth[ej]) & valid[ei] & valid[ej]
        onb[ei[refb]] = True
        onb[ej[refb]] = True
        rel_rows.append(dict(slice=sl, pool=pname, low_share=low.mean(),
                             acc_low=ok[valid][low].mean(), acc_high=ok[valid][~low].mean(),
                             auroc_rel_correct=auroc(rel[valid], ok[valid]),
                             boundary_low=onb[valid][low].mean(), boundary_high=onb[valid][~low].mean(),
                             auroc_unrel_boundary=auroc(-rel[valid], onb[valid])))
        np.savetxt(out / f"{sl}_{pname}_reliability.txt", rel, fmt="%.5f")
    print(f"[{sl}] done", flush=True)

R = pd.DataFrame(rows)
R.to_csv(out / "scores.csv", index=False)
pd.DataFrame(rel_rows).to_csv(out / "reliability.csv", index=False)
pd.DataFrame(chg_rows).to_csv(out / "copotts_changes.csv", index=False)
C = pd.DataFrame(coh_rows)
C.to_csv(out / "coherence_vs_ari.csv", index=False)

print("\n=========== scores per slice ===========")
for m in ("ARI", "NMI", "bF1", "acc", "K_actual"):
    t = R.pivot_table(index="config", columns="slice", values=m, sort=False)
    t["mean"] = t.mean(1)
    print(f"\n-- {m}")
    print(t.round(4).to_string())

print("\n=========== paired differences (mean over slices; slices with dARI>0 / dARI>=0.02 / dbF1>0) ===========")
def paired(ref_cfg, cfgs):
    ref = R[R.config == ref_cfg].set_index("slice")
    print(f"-- reference: {ref_cfg}")
    for cfg in cfgs:
        g = R[R.config == cfg].set_index("slice")
        d = g[["ARI", "NMI", "bF1"]] - ref[["ARI", "NMI", "bF1"]]
        print(f"   {cfg:44s} dARI={d.ARI.mean():+.4f} dNMI={d.NMI.mean():+.4f} dbF1={d.bF1.mean():+.4f}  "
              f"{int((d.ARI > 0).sum())}/{int((d.ARI >= 0.02).sum())}/{int((d.bF1 > 0).sum())} of {len(d)}")
allc = [c for c in R.config.unique() if c != "single_mean:coarse"]
paired("single_mean:coarse", allc)
for pname in ("seeds10_coarse", "all100"):
    paired(f"{pname}|consensus(v1)", [c for c in allc if c.startswith(pname) and "consensus(v1)" not in c])
    paired(f"{pname}|consensus+majority", [f"{pname}|consensus+CoPotts_b1.0", f"{pname}|consensus+Potts_uniform_b1.0"])

print("\n=========== reliability (label-free max soft membership) ===========")
print(pd.DataFrame(rel_rows).round(4).to_string(index=False))
print("\n=========== what CoPotts (beta=1) changed, valid spots ===========")
print(pd.DataFrame(chg_rows).round(4).to_string(index=False))
print("\n=========== diagnostic: label-free spatial coherence vs ARI across archived runs ===========")
dr = []
for sl, g in C.groupby("slice"):
    gc = g[g.condition == COARSE]
    dr.append(dict(slice=sl, spearman_all100=spearmanr(g.coherence, g.ARI).correlation,
                   spearman_coarse_10seeds=spearmanr(gc.coherence, gc.ARI).correlation,
                   ARI_most_coherent_coarse_seed=float(gc.loc[gc.coherence.idxmax()].ARI),
                   ARI_mean_coarse=float(gc.ARI.mean()), ARI_best_coarse_seed=float(gc.ARI.max())))
print(pd.DataFrame(dr).round(4).to_string(index=False))

print(f"\nSaved to {out}")
print("Decision rule fixed before running (primary = seeds10_coarse|consensus+CoPotts_b1.0):")
print("  continue if dARI vs single_mean:coarse >= +0.02 with >= 3/4 slices positive, bF1 not lower,")
print("  AND it is not worse than consensus+majority on mean ARI and bF1. Otherwise stop this line.")
print("Oracle-K, development slices, exploratory. bF1 is the pilot 6-NN edge metric, not the frozen E3b metric.")
