"""N4 GO-PILOT: cell-type composition as a feature block for CellCharter-style domain identification.

No neural network is trained and no archived model is re-run. The script only READS
  * scVI latent (5-D) cached by the CellCharter study      <feat_root>/*<slice>*/scvi_latent.npy
  * spot order and array coordinates                       <pos_root>/<slice>/spots_aligned.csv
  * CTW-RF spot-level composition predictions (7 types)    <comp_root>/<slice>/<method>_prediction.csv
  * layer annotations (evaluation only)                    <data_dir>/<slice>.h5ad
and writes to a NEW output folder.

Pipeline for every arm (identical except for the L0 feature block):
  L0 block -> CellCharter neighbourhood aggregation (ring-exclusive mean over hops 1..n, re-implemented
  here and checked against the cached cellcharter_aggregated.npy) -> Gaussian mixture, full covariance,
  K = number of annotated layers (oracle K), 5 seeds.
The GMM is scikit-learn's, not CellCharter's torch GMM, so the baseline arm is a re-fit; its ARI is
printed next to the archived E1/E2 value as a sanity check, and all arms share the same clusterer.

  python n4_composition_pilot_v1.py --slices 151507 151508 151669 151673
"""
import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.linalg import helmert
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

LABEL_KEYS = ["cluster", "ground_truth", "layer_guess", "Region", "annotation"]
INVALID = {"nan", "NA", "NaN", "None", "", "unknown", "Unknown"}
SOURCES = ["CTW_SoftOpt", "GlobalStacking", "EqualWeight", "NNLS_all"]   # first one is the primary
PRIMARY_SRC = SOURCES[0]
SEEDS = [0, 1, 2, 3, 4]
SCALES = {"L0-L4": 4, "L0-L2": 2}          # L0-L4 is the primary scale (baseline of the earlier pilots)
ARCHIVED = {"L0-L4": "cum_L0_L1_L2_L3_L4", "L0-L2": "cum_L0_L1_L2"}
PSEUDO = 1e-3

ap = argparse.ArgumentParser()
ap.add_argument("--slices", nargs="+", required=True)
ap.add_argument("--feat_root", default=r"D:\paper\CellCharter_reproduction\results")
ap.add_argument("--pos_root", default=r"D:\paper\ST_Benchmark_Planning\mvp\data")
ap.add_argument("--comp_root", default=r"D:\Research\STdeconv_benchmark\results\CTWRF_DLPFC_multislice_20261123_v1")
ap.add_argument("--data_dir", default=r"D:\paper\data\DLPFC")
ap.add_argument("--archived_csv", default="", help="optional: E1E2 all_1200_tasks.csv for the sanity column")
ap.add_argument("--out", default=r"D:\paper\n4_composition_pilot")
ap.add_argument("--label_key")
ap.add_argument("--locate_only", action="store_true", help="only print which files would be used")
a = ap.parse_args()
pd.set_option("display.width", 250, "display.max_rows", 500, "display.max_columns", 60)


# ----------------------------------------------------------------- locating inputs
def find_feature_dir(sl):
    cands = [p.parent for p in Path(a.feat_root).glob(f"*{sl}*/scvi_latent.npy")]
    if not cands:
        raise SystemExit(f"NO_SCVI_LATENT for {sl} under {a.feat_root} (expected a folder named *{sl}* "
                         f"containing scvi_latent.npy). This is a missing local file, not an experiment failure.")
    cands.sort(key=lambda p: ("features" not in p.name, p.name))
    return cands[0], [c.name for c in cands]


def locate(sl):
    fdir, all_c = find_feature_dir(sl)
    files = {"scvi_latent": fdir / "scvi_latent.npy", "cached_aggregate": fdir / "cellcharter_aggregated.npy",
             "spot_order": fdir / "spot_order.csv", "spots_aligned": Path(a.pos_root) / sl / "spots_aligned.csv",
             "h5ad": Path(a.data_dir) / f"{sl}.h5ad"}
    for s in SOURCES:
        files[f"comp:{s}"] = Path(a.comp_root) / sl / f"{s}_prediction.csv"
    print(f"[{sl}] feature folder: {fdir.name}  (candidates: {all_c})")
    for k_, v in files.items():
        print(f"      {k_:18s} {'OK     ' if v.exists() else 'MISSING'} {v}")
    return files


# ----------------------------------------------------------------- features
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


def aggregate(x, adj, n_layers):
    """CellCharter aggregate_neighbors (mean): hop l uses spots at exactly l steps; isolated rows -> 0."""
    n = adj.shape[0]
    blocks = [x]
    hop = adj.copy()
    visited = (adj + sp.eye(n, dtype=bool, format="csr")).astype(bool)
    for layer in range(1, n_layers + 1):
        if layer > 1:
            nxt = (hop.astype(np.float32) @ adj.astype(np.float32)) > 0
            hop = (nxt.astype(np.int8) - nxt.multiply(visited).astype(np.int8)).astype(bool)
            hop.eliminate_zeros()
            visited = (visited + hop).astype(bool)
        deg = np.asarray(hop.sum(1)).ravel().astype(float)
        inv = np.divide(1.0, deg, out=np.zeros_like(deg), where=deg > 0)
        blocks.append((sp.diags(inv) @ hop.astype(np.float64)) @ x)
    return np.hstack(blocks)


def ilr(p):
    """Isometric log-ratio of compositions (D parts -> D-1 coordinates), after a small pseudocount."""
    p = np.asarray(p, dtype=float) + PSEUDO
    p = p / p.sum(1, keepdims=True)
    lg = np.log(p)
    clr = lg - lg.mean(1, keepdims=True)
    return clr @ helmert(p.shape[1], full=False).T


def zscore(x):
    return (x - x.mean(0)) / (x.std(0) + 1e-8)


def load_composition(path, barcodes):
    df = pd.read_csv(path, index_col=0)
    df.index = df.index.astype(str)
    if not df.index.is_unique:
        raise SystemExit(f"DUPLICATE_BARCODES in {path}")
    m = df.reindex(barcodes)
    missing = int(m.isna().any(axis=1).sum())
    vals = m.to_numpy(dtype=float)
    info = dict(n_types=df.shape[1], types="|".join(map(str, df.columns)), missing_spots=missing,
                min=float(np.nanmin(vals)), row_sum_min=float(np.nansum(vals, 1)[~np.isnan(vals).any(1)].min()),
                row_sum_max=float(np.nansum(vals, 1)[~np.isnan(vals).any(1)].max()),
                zero_share=float((vals == 0).sum() / np.isfinite(vals).sum()))
    if missing:                                   # spot without a prediction: slice-mean composition
        vals[np.isnan(vals).any(1)] = np.nanmean(vals, 0)
    if (vals < 0).any():
        raise SystemExit(f"NEGATIVE_COMPOSITION in {path}")
    return vals, info


# ----------------------------------------------------------------- evaluation
def boundary_f1(pred, truth, valid, ei, ej):
    ok = valid[ei] & valid[ej]
    ref = (truth[ei] != truth[ej]) & ok
    prd = (pred[ei] != pred[ej]) & ok
    return 2 * int((ref & prd).sum()) / max(int(ref.sum()) + int(prd.sum()), 1)


def main():
    files = {sl: locate(sl) for sl in a.slices}
    if a.locate_only:
        print("LOCATE_ONLY: nothing computed, nothing written.")
        return
    need = [v for f in files.values() for k_, v in f.items() if k_ not in ("cached_aggregate", "spot_order") and not v.exists()]
    if need:
        raise SystemExit("MISSING_REQUIRED_FILES (local files, not an experiment failure):\n  " + "\n  ".join(map(str, need)))
    import scanpy as sc
    out = Path(a.out) / f"n4_pilot_v1_{datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True, exist_ok=False)
    arch = None
    if a.archived_csv and Path(a.archived_csv).exists():
        arch = pd.read_csv(a.archived_csv, dtype={"sample": str}).groupby(["sample", "condition"]).ari.mean()

    rows, probe_rows, check_rows, comp_rows = [], [], [], []
    for sl in a.slices:
        f = files[sl]
        pos = pd.read_csv(f["spots_aligned"], dtype={"barcode": str})
        barcodes = pd.Index(pos.barcode)
        z = np.load(f["scvi_latent"]).astype(np.float64)
        if len(z) != len(pos) or not barcodes.is_unique:
            raise SystemExit(f"SHAPE_MISMATCH {sl}: scvi_latent {z.shape} vs spots_aligned {len(pos)}")
        order_ok = "not_checked(no spot_order.csv)"
        if f["spot_order"].exists():
            so = pd.read_csv(f["spot_order"], dtype={"barcode": str})
            order_ok = bool(np.array_equal(so.barcode.to_numpy(), barcodes.to_numpy()))
            if not order_ok:
                raise SystemExit(f"BARCODE_ORDER_MISMATCH {sl}: spot_order.csv vs spots_aligned.csv")
        adj = hex_adjacency(pos.array_row.to_numpy(), pos.array_col.to_numpy())
        up = sp.triu(adj, 1).tocoo()
        ei, ej = up.row, up.col

        agg_diff = np.nan
        if f["cached_aggregate"].exists():
            cached = np.load(f["cached_aggregate"])
            mine = aggregate(z, adj, 4)
            agg_diff = float(np.abs(mine - cached).max()) if cached.shape == mine.shape else np.inf

        ad = sc.read_h5ad(f["h5ad"])
        key = a.label_key or next(c for c in LABEL_KEYS if c in ad.obs)
        lab = ad.obs[key].astype(str)
        lab.index = ad.obs_names.astype(str)
        truth = lab.reindex(barcodes).fillna("nan").to_numpy()
        valid = ~np.isin(truth, list(INVALID))
        k = len(np.unique(truth[valid]))
        check_rows.append(dict(slice=sl, spots=len(pos), labelled=int(valid.sum()), oracle_K=k,
                               h5ad_barcodes_missing=int((~barcodes.isin(lab.index)).sum()),
                               edges=len(ei), spot_order_equal=order_ok, aggregate_max_abs_diff_vs_cache=agg_diff))
        print(f"[{sl}] {check_rows[-1]}", flush=True)

        comp = {}
        for s in SOURCES:
            vals, info = load_composition(f[f"comp:{s}"], barcodes)
            comp[s] = ilr(vals)
            comp_rows.append(dict(slice=sl, source=s, **info))
        perm = np.random.default_rng(0).permutation(len(pos))

        ez = zscore(z)
        l0 = {"E_scVI(raw,baseline)": z, "E_scVI(z)": ez,
              f"C_only:{PRIMARY_SRC}": zscore(comp[PRIMARY_SRC]), "C_only:NNLS_all": zscore(comp["NNLS_all"]),
              f"E+C_shuffled:{PRIMARY_SRC}": np.hstack([ez, zscore(comp[PRIMARY_SRC])[perm]])}
        for s in SOURCES:
            l0[f"E+C:{s}"] = np.hstack([ez, zscore(comp[s])])

        for sname, n_layers in SCALES.items():
            feats = {name: aggregate(x, adj, n_layers) for name, x in l0.items()}
            base_dim = feats["E_scVI(raw,baseline)"].shape[1]
            feats[f"E+C:{PRIMARY_SRC}|pca{base_dim}"] = PCA(base_dim, random_state=0).fit_transform(
                zscore(feats[f"E+C:{PRIMARY_SRC}"]))
            for name, x in feats.items():
                res = []
                for seed in SEEDS:
                    g = GaussianMixture(k, covariance_type="full", init_params="kmeans", tol=1e-3,
                                        reg_covar=1e-6, max_iter=100, random_state=seed).fit(x)
                    p = g.predict(x)
                    res.append(dict(ARI=adjusted_rand_score(truth[valid], p[valid]),
                                    NMI=normalized_mutual_info_score(truth[valid], p[valid]),
                                    bF1=boundary_f1(p, truth, valid, ei, ej), K_actual=len(np.unique(p)),
                                    converged=bool(g.converged_)))
                    np.savetxt(out / f"pred_{sl}_{sname}_{name.replace(':', '-').replace('|', '-').replace('(', '').replace(')', '').replace(',', '')}_s{seed}.txt", p, fmt="%d")
                r = pd.DataFrame(res)
                rows.append(dict(slice=sl, scale=sname, arm=name, dim=x.shape[1], ARI=r.ARI.mean(), ARI_sd=r.ARI.std(),
                                 NMI=r.NMI.mean(), bF1=r.bF1.mean(), K_actual=r.K_actual.mean(),
                                 converged=int(r.converged.sum()),
                                 archived_ARI=(float(arch.get((sl, ARCHIVED[sname]), np.nan)) if arch is not None and name.startswith("E_scVI(raw") else np.nan)))
                # post hoc information probe (uses labels; NOT part of any method)
                cv = StratifiedKFold(5, shuffle=True, random_state=0)
                acc = cross_val_score(make_pipeline(StandardScaler(), LogisticRegression(max_iter=300)),
                                      x[valid], truth[valid], cv=cv).mean()
                probe_rows.append(dict(slice=sl, scale=sname, arm=name, probe_acc=acc))
            print(f"[{sl}] {sname} done", flush=True)

    R, P = pd.DataFrame(rows), pd.DataFrame(probe_rows)
    R.to_csv(out / "scores.csv", index=False)
    P.to_csv(out / "probe.csv", index=False)
    pd.DataFrame(check_rows).to_csv(out / "input_checks.csv", index=False)
    pd.DataFrame(comp_rows).to_csv(out / "composition_checks.csv", index=False)

    print("\n=========== input checks ===========")
    print(pd.DataFrame(check_rows).to_string(index=False))
    print("\n=========== composition files ===========")
    print(pd.DataFrame(comp_rows).round(4).to_string(index=False))
    base = "E_scVI(raw,baseline)"
    for sname in SCALES:
        S = R[R.scale == sname]
        print(f"\n=========== scale {sname}{'  (PRIMARY)' if sname == 'L0-L4' else ''} ===========")
        for m in ("ARI", "NMI", "bF1"):
            t = S.pivot_table(index="arm", columns="slice", values=m, sort=False)
            t = t.assign(mean=t.mean(1))
            print(f"-- {m} (mean of {len(SEEDS)} seeds)")
            print(t.round(4).to_string())
        t = S.pivot_table(index="arm", columns="slice", values="ARI_sd", sort=False)
        print("-- seed SD of ARI")
        print(t.round(4).to_string())
        if arch is not None:
            print("-- baseline re-fit vs archived E1/E2 (different GMM implementation; sanity only)")
            print(S[S.arm == base][["slice", "ARI", "archived_ARI"]].round(4).to_string(index=False))
        ref = S[S.arm == base].set_index("slice")
        print(f"-- paired difference vs {base} (slices with dARI>0 / >=0.02 of {len(ref)})")
        for arm, g in S.groupby("arm", sort=False):
            if arm == base:
                continue
            d = g.set_index("slice")[["ARI", "NMI", "bF1"]] - ref[["ARI", "NMI", "bF1"]]
            print(f"   {arm:34s} dim={int(g.dim.iloc[0]):3d} dARI={d.ARI.mean():+.4f} dNMI={d.NMI.mean():+.4f} "
                  f"dbF1={d.bF1.mean():+.4f}  {int((d.ARI > 0).sum())}/{int((d.ARI >= 0.02).sum())}")
        pp = P[P.scale == sname].pivot_table(index="arm", columns="slice", values="probe_acc", sort=False)
        pp = pp.assign(mean=pp.mean(1))
        print("-- post hoc supervised probe (5-fold logistic regression accuracy; information content only)")
        print(pp.round(4).to_string())
    print(f"\nSaved to {out}")
    print("Decision rule fixed before running (primary arm = E+C:CTW_SoftOpt at L0-L4, vs E_scVI(raw,baseline)):")
    print("  continue if dARI >= +0.02 with >= 3/4 slices positive, NMI not lower, and it beats E+C_shuffled.")
    print("Oracle-K, development slices, exploratory. bF1 = strict edge-level F1 on the hex graph (pilot metric).")
    print("Better domain ARI does not show that a composition estimate is more accurate.")


if __name__ == "__main__":
    main()
