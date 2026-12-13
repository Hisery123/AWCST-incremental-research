"""Shared evaluation helpers for N4 (labels are used ONLY here, after clustering)."""
import itertools

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

INVALID = {"nan", "NA", "NaN", "None", "", "unknown", "Unknown"}
LABEL_KEYS = ["cluster", "ground_truth", "layer_guess", "Region", "annotation"]


def hex_adjacency(rows, cols):
    idx = {(int(r), int(c)): i for i, (r, c) in enumerate(zip(rows, cols))}
    ii, jj = [], []
    for (r, c), i in idx.items():
        for dr, dc in ((0, 2), (0, -2), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            j = idx.get((r + dr, c + dc))
            if j is not None:
                ii.append(i)
                jj.append(j)
    n = len(rows)
    return sp.csr_matrix((np.ones(len(ii), dtype=bool), (ii, jj)), shape=(n, n))


def upper_edges(adj):
    up = sp.triu(adj, 1).tocoo()
    return up.row, up.col


def load_truth(h5ad_path, barcodes, label_key=None):
    import scanpy as sc
    ad = sc.read_h5ad(h5ad_path)
    key = label_key or next(c for c in LABEL_KEYS if c in ad.obs)
    lab = ad.obs[key].astype(str)
    lab.index = ad.obs_names.astype(str)
    truth = lab.reindex(barcodes).fillna("nan").to_numpy()
    return truth, ~np.isin(truth, list(INVALID))


def match(pred, truth, valid):
    """Hungarian matching of predicted clusters to layers on valid spots (evaluation only)."""
    layers = np.unique(truth[valid])
    clusters = np.unique(pred[valid])
    cont = np.array([[np.sum((pred[valid] == c) & (truth[valid] == l)) for l in layers] for c in clusters])
    r, c = linear_sum_assignment(-cont)
    return {clusters[i]: layers[j] for i, j in zip(r, c)}, layers


def full_metrics(pred, truth, valid, ei, ej):
    """Overall, per-layer and boundary metrics for one prediction."""
    out = dict(ARI=adjusted_rand_score(truth[valid], pred[valid]),
               NMI=normalized_mutual_info_score(truth[valid], pred[valid]),
               K_actual=int(len(np.unique(pred))))
    m, layers = match(pred, truth, valid)
    mapped = np.array([m.get(p, "__unmatched__") for p in pred])
    f1s = []
    for l in layers:
        tp = int(((mapped == l) & (truth == l) & valid).sum())
        fp = int(((mapped == l) & (truth != l) & valid).sum())
        fn = int(((mapped != l) & (truth == l) & valid).sum())
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * tp / max(2 * tp + fp + fn, 1)
        out[f"P[{l}]"], out[f"R[{l}]"], out[f"F1[{l}]"] = prec, rec, f1
        f1s.append(f1)
    out["macroF1"] = float(np.mean(f1s))
    out["minLayerF1"] = float(np.min(f1s))
    out["acc_matched"] = float((mapped[valid] == truth[valid]).mean())
    ok = valid[ei] & valid[ej]
    ref = (truth[ei] != truth[ej]) & ok
    prd = (pred[ei] != pred[ej]) & ok
    tp = int((ref & prd).sum())
    out["bP"] = tp / max(int(prd.sum()), 1)
    out["bR"] = tp / max(int(ref.sum()), 1)
    out["bF1"] = 2 * tp / max(int(ref.sum()) + int(prd.sum()), 1)
    return out


def seed_agreement(preds):
    """Mean pairwise ARI between predictions of different seeds (label-free stability)."""
    if len(preds) < 2:
        return np.nan
    return float(np.mean([adjusted_rand_score(a, b) for a, b in itertools.combinations(preds, 2)]))


def summarise(rows, keys):
    """Average per-seed rows within (keys); adds seed SD of ARI."""
    df = pd.DataFrame(rows)
    num = [c for c in df.columns if c not in keys and c != "seed" and pd.api.types.is_numeric_dtype(df[c])]
    g = df.groupby(keys, sort=False)
    s = g[num].mean()
    s["ARI_sd"] = g.ARI.std()
    s["n_seeds"] = g.size()
    return s.reset_index()
