"""N4 round 2 (GO-CONFIRM, zero neural-network training): fair controls for the compact
composition-aware representation found in round 1, plus a stability check, on all 12 DLPFC slices.

Candidate frozen from round 1 (selected after seeing the 4 development slices):
  L0 = [zscore(scVI 5-D), zscore(ILR(CTW_SoftOpt composition))] -> CellCharter ring aggregation
       -> zscore -> PCA to the baseline dimension -> full-covariance GMM (oracle K)
Every arm below shares the same aggregation, GMM settings, seeds and oracle K.

  python n4_confirm_v2.py --slices 151507 151508 151509 151510 151669 151670 151671 151672 \
                                   151673 151674 151675 151676
Label compatibility v1: fixed H5AD for four DEV slices, audited historical CSV for eight other slices.
All model settings and original decision rules are unchanged. Output: a NEW folder.
"""
import argparse
import hashlib
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.linalg import helmert
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture

import n4_metrics as M

DEV = ["151507", "151508", "151669", "151673"]             # seen in round 1
DONOR = {**{s: "D1" for s in ("151507", "151508", "151509", "151510")},
         **{s: "D2" for s in ("151669", "151670", "151671", "151672")},
         **{s: "D3" for s in ("151673", "151674", "151675", "151676")}}
SCALES = {"L0-L2": 2, "L0-L4": 4}                          # L0-L2 is primary
SEEDS = [0, 1, 2, 3, 4]
PSEUDO = 1e-3
PRIMARY = "EC_ctw_zp"
# Frozen before v2 evaluation, from the user's read-only label audit.
EXPECTED = {
    "151507": (4226, 4221, 7), "151508": (4384, 4381, 7),
    "151509": (4789, 4788, 7), "151510": (4634, 4595, 7),
    "151669": (3661, 3636, 5), "151670": (3498, 3484, 5),
    "151671": (4110, 4093, 5), "151672": (4015, 3888, 5),
    "151673": (3639, 3611, 7), "151674": (3673, 3635, 7),
    "151675": (3592, 3566, 7), "151676": (3460, 3431, 7),
}


def label_path(sl):
    # Explicit fixed sources, not fallback selected by results.
    if sl in DEV:
        return Path(a.data_dir) / f"{sl}.h5ad"
    return Path(a.pos_root) / sl / "manual_layer_annotations.csv"


def audited_truth(sl, barcodes):
    path = label_path(sl)
    if sl in DEV:
        # Preserve v1 label spelling and validity rules exactly.
        truth, valid = M.load_truth(path, barcodes, a.label_key)
    else:
        ann = pd.read_csv(path, dtype={"sample_name": str, "spot_name": str, "layer": str})
        if not ann["sample_name"].eq(sl).all() or ann["spot_name"].isna().any() or not ann["spot_name"].is_unique:
            raise SystemExit(f"INVALID_ANNOTATION_ID_OR_DUPLICATE {sl}")
        if not ann["spot_name"].isin(barcodes).all():
            raise SystemExit(f"EXTRA_ANNOTATION_BARCODES {sl}")
        lab = ann.set_index("spot_name")["layer"].str.strip().str.replace(" ", "_", regex=False)
        allowed = {f"Layer_{i}" for i in range(1, 7)} | {"WM"}
        if not lab.isin(allowed).all():
            raise SystemExit(f"UNEXPECTED_REFERENCE_LABEL {sl}")
        truth = lab.reindex(barcodes).fillna("nan").to_numpy()
        valid = ~np.isin(truth, list(M.INVALID))
    got = (len(barcodes), int(valid.sum()), len(np.unique(truth[valid])))
    if got != EXPECTED[sl]:
        raise SystemExit(f"REFERENCE_COUNT_MISMATCH {sl}: {got} vs {EXPECTED[sl]}")
    # Hash the actual aligned reference labels (including invalid spots).
    digest = hashlib.sha256(pd.DataFrame({"barcode": barcodes, "label": truth}).to_csv(index=False).encode("utf-8")).hexdigest()
    return truth, valid, str(path), digest

ap = argparse.ArgumentParser()
ap.add_argument("--slices", nargs="+", required=True)
ap.add_argument("--feat_root", default=r"D:\paper\CellCharter_reproduction\results")
ap.add_argument("--pos_root", default=r"D:\paper\ST_Benchmark_Planning\mvp\data")
ap.add_argument("--comp_root", default=r"D:\Research\STdeconv_benchmark\results\CTWRF_DLPFC_multislice_20261123_v1")
ap.add_argument("--data_dir", default=r"D:\paper\data\DLPFC")
ap.add_argument("--label_key", default="cluster")
ap.add_argument("--ninit_primary_scale", nargs="+", type=int, default=[1, 5],
                help="GMM n_init values at L0-L2 (n_init>1 keeps the best-likelihood init; label-free)")
ap.add_argument("--out", default=r"D:\paper\n4_composition_pilot")
ap.add_argument("--locate_only", action="store_true")
a = ap.parse_args()
pd.set_option("display.width", 260, "display.max_rows", 500, "display.max_columns", 80)


def feature_dir(sl):
    c = [p.parent for p in Path(a.feat_root).glob(f"*{sl}*/scvi_latent.npy")]
    if not c:
        raise SystemExit(f"NO_SCVI_LATENT for {sl} under {a.feat_root} (local file missing, not a failure)")
    c.sort(key=lambda p: ("features" not in p.name, p.name))
    return c[0]


def aggregate(x, adj, n_layers):
    n = adj.shape[0]
    blocks, hop = [x], adj.copy()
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
    p = np.asarray(p, dtype=float) + PSEUDO
    p = p / p.sum(1, keepdims=True)
    lg = np.log(p)
    return (lg - lg.mean(1, keepdims=True)) @ helmert(p.shape[1], full=False).T


def zscore(x):
    return (x - x.mean(0)) / (x.std(0) + 1e-8)


def composition(sl, method, barcodes):
    df = pd.read_csv(Path(a.comp_root) / sl / f"{method}_prediction.csv", index_col=0)
    df.index = df.index.astype(str)
    if not df.index.is_unique or list(df.columns) != ["Astro", "EndoMural", "Excit", "Inhib", "Micro", "OPC", "Oligo"]:
        raise SystemExit(f"INVALID_COMPOSITION_SCHEMA {sl} {method}")
    v = df.reindex(barcodes).to_numpy(dtype=float)
    miss = np.isnan(v).any(1)
    if miss.all() or np.isinf(v).any() or np.any(v[np.isfinite(v)] < 0):
        raise SystemExit(f"INVALID_COMPOSITION {sl} {method}")
    if not np.allclose(v[~miss].sum(1), 1.0, atol=1e-5, rtol=1e-5):
        raise SystemExit(f"COMPOSITION_CLOSURE_MISMATCH {sl} {method}")
    v[miss] = np.nanmean(v, 0)
    if not np.isfinite(v).all() or (v < 0).any():
        raise SystemExit(f"INVALID_COMPOSITION_AFTER_FILL {sl} {method}")
    return v, int(miss.sum()), list(df.columns)


def main():
    if len(set(a.slices)) != len(a.slices) or set(a.slices) - set(EXPECTED):
        raise SystemExit("INVALID_SLICE_LIST")
    missing_inputs = []
    for sl in a.slices:
        fd = feature_dir(sl)
        need = [fd / "scvi_latent.npy", fd / "cellcharter_aggregated.npy", Path(a.pos_root) / sl / "spots_aligned.csv", label_path(sl)] + \
               [Path(a.comp_root) / sl / f"{m}_prediction.csv" for m in ("CTW_SoftOpt", "GlobalStacking", "NNLS_all")]
        if sl != "151507":
            need.append(fd / "spot_order.csv")
        bad = [str(p) for p in need if not p.exists()]
        missing_inputs.extend(bad)
        print(f"[{sl}] {fd.name}: {'OK' if not bad else 'MISSING ' + ' | '.join(bad)} | labels={label_path(sl)}")
    if a.locate_only:
        print("LOCATE_ONLY: nothing computed, nothing written.")
        return
    if missing_inputs:
        raise SystemExit("MISSING_REQUIRED_INPUTS: no fits started")
    rows, agree, checks, domain_comp = [], [], [], []
    prepared = {}
    # Validate all inputs before any fitting; no model or metric is altered.

    for sl in a.slices:
        fd = feature_dir(sl)
        pos = pd.read_csv(Path(a.pos_root) / sl / "spots_aligned.csv", dtype={"barcode": str})
        barcodes = pd.Index(pos.barcode)
        z = np.load(fd / "scvi_latent.npy").astype(np.float64)
        if z.shape != (len(pos), 5) or not np.isfinite(z).all() or not barcodes.is_unique or pos.barcode.isna().any():
            raise SystemExit(f"SHAPE_OR_BARCODE_MISMATCH {sl}")
        order_path = fd / "spot_order.csv"
        order_ok = "not_checked(no spot_order.csv)"
        if order_path.exists():
            order = pd.read_csv(order_path, dtype={"barcode": str})
            if not np.array_equal(order.barcode.to_numpy(), barcodes.to_numpy()):
                raise SystemExit(f"BARCODE_ORDER_MISMATCH {sl}")
            order_ok = True
        elif sl != "151507":
            raise SystemExit(f"MISSING_SPOT_ORDER {sl}")
        adj = M.hex_adjacency(pos.array_row.to_numpy(), pos.array_col.to_numpy())
        ei, ej = M.upper_edges(adj)
        truth, valid, source, label_hash = audited_truth(sl, barcodes)
        k = len(np.unique(truth[valid]))
        diff = np.nan
        if (fd / "cellcharter_aggregated.npy").exists():
            cached = np.load(fd / "cellcharter_aggregated.npy")
            mine = aggregate(z, adj, 4)
            diff = float(np.abs(mine - cached).max()) if cached.shape == mine.shape else np.inf
        if not np.isfinite(diff) or diff >= 1e-5:
            raise SystemExit(f"AGGREGATE_CACHE_MISMATCH {sl}: {diff}")
        comp, miss = {}, {}
        for m in ("CTW_SoftOpt", "GlobalStacking", "NNLS_all"):
            v, miss[m], cols = composition(sl, m, barcodes)
            comp[m] = (v, zscore(ilr(v)), cols)
        checks.append(dict(slice=sl, donor=DONOR.get(sl, "?"), dev=sl in DEV, spots=len(pos), labelled=int(valid.sum()),
                           oracle_K=k, edges=len(ei), aggregate_max_abs_diff_vs_cache=diff,
                           comp_missing_spots=miss["CTW_SoftOpt"], comp_missing_global=miss["GlobalStacking"],
                           comp_missing_nnls=miss["NNLS_all"], spot_order_equal=order_ok,
                           label_source=source, aligned_label_sha256=label_hash))
        print(f"[{sl}] {checks[-1]}", flush=True)
        prepared[sl] = (pos, z, adj, ei, ej, truth, valid, k, comp)

    print("PREFLIGHT_PASSED: all requested inputs validated before fitting", flush=True)
    out = Path(a.out) / f"n4_confirm_v2_labels_v1_{datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(checks).to_csv(out / "input_checks.csv", index=False)

    for sl in a.slices:
        pos, z, adj, ei, ej, truth, valid, k, comp = prepared[sl]
        ez = zscore(z)

        for sname, nl in SCALES.items():
            d_e = 5 * (nl + 1)
            ninits = a.ninit_primary_scale if sname == "L0-L2" else [1]
            agg_e = aggregate(z, adj, nl)
            agg_ez = aggregate(ez, adj, nl)

            def ec(block):
                return aggregate(np.hstack([ez, block]), adj, nl)

            def zp(x):
                return PCA(d_e, random_state=0).fit_transform(zscore(x))

            for seed in SEEDS:
                perm = np.random.default_rng(1000 + seed).permutation(len(pos))
                arms = {
                    "E_raw": agg_e,                                            # round-1 baseline
                    "E_zp": zp(agg_ez),                                        # same zscore+PCA, no composition
                    "EC_ctw_z": zscore(ec(comp["CTW_SoftOpt"][1])),            # fused, no PCA (2x dims)
                    PRIMARY: zp(ec(comp["CTW_SoftOpt"][1])),                   # candidate
                    "EC_shuf_zp": zp(ec(comp["CTW_SoftOpt"][1][perm])),        # composition shuffled over spots
                    "EC_gs_zp": zp(ec(comp["GlobalStacking"][1])),             # other fusion source
                    "EC_nnls_zp": zp(ec(comp["NNLS_all"][1])),                 # single base tool
                }
                for arm, x in arms.items():
                    for ni in ninits:
                        t0 = time.perf_counter()
                        g = GaussianMixture(k, covariance_type="full", init_params="kmeans", tol=1e-3, reg_covar=1e-6,
                                            max_iter=100, n_init=ni, random_state=seed).fit(x)
                        p = g.predict(x)
                        sec = time.perf_counter() - t0
                        rows.append(dict(slice=sl, donor=DONOR.get(sl, "?"), dev=sl in DEV, scale=sname, arm=arm,
                                         n_init=ni, seed=seed, dim=x.shape[1], converged=bool(g.converged_),
                                         loglik=float(g.score(x)), fit_sec=sec, **M.full_metrics(p, truth, valid, ei, ej)))
                        np.savetxt(out / f"pred_{sl}_{sname}_{arm}_ninit{ni}_s{seed}.txt", p, fmt="%d")
                        if arm == PRIMARY and sname == "L0-L2" and ni == ninits[0] and seed == 0:
                            v, _, cols = comp["CTW_SoftOpt"]
                            for c in np.unique(p):
                                domain_comp.append(dict(slice=sl, domain=int(c), n=int((p == c).sum()),
                                                        majority_layer=pd.Series(truth[(p == c) & valid]).mode().iat[0]
                                                        if ((p == c) & valid).any() else "NA",
                                                        **dict(zip(cols, v[p == c].mean(0)))))
            # Frozen v1 replay check, practical tolerance for printed 4-decimal means.
            if sl in DEV and sname == "L0-L2" and 1 in ninits:
                expected_raw = dict(zip(DEV, [0.4580, 0.4488, 0.2920, 0.4836]))
                expected_ctw = dict(zip(DEV, [0.4797, 0.4633, 0.3490, 0.5077]))
                for arm, target in (("E_raw", expected_raw[sl]), (PRIMARY, expected_ctw[sl])):
                    actual = np.mean([r["ARI"] for r in rows if r["slice"] == sl and r["scale"] == sname and r["arm"] == arm and r["n_init"] == 1])
                    print(f"V1_REPLAY {sl} {arm} actual={actual:.6f} expected={target:.4f}", flush=True)
                    if abs(actual - target) > 5e-4:
                        pd.DataFrame(rows).to_csv(out / "partial_metrics_replay_failed.csv", index=False)
                        raise SystemExit(f"V1_REPLAY_MISMATCH {sl} {arm}: {actual:.6f} vs {target:.4f}")
            print(f"[{sl}] {sname} done", flush=True)

    R = pd.DataFrame(rows)
    R.to_csv(out / "per_seed_metrics.csv", index=False)
    pd.DataFrame(checks).to_csv(out / "input_checks.csv", index=False)
    pd.DataFrame(domain_comp).to_csv(out / "primary_domain_mean_composition.csv", index=False)
    keys = ["slice", "donor", "dev", "scale", "arm", "n_init"]
    for key, g in R.groupby(keys, sort=False):
        ps = [np.loadtxt(out / f"pred_{key[0]}_{key[3]}_{key[4]}_ninit{key[5]}_s{s}.txt", dtype=int) for s in g.seed]
        agree.append(dict(zip(keys, key), seed_agreement_ARI=M.seed_agreement(ps)))
    S = M.summarise(rows, keys).merge(pd.DataFrame(agree), on=keys)
    S.to_csv(out / "per_slice_summary.csv", index=False)

    print("\n=========== input checks ===========")
    print(pd.DataFrame(checks).to_string(index=False))
    print(f"GMM converged: {int(R.converged.sum())}/{len(R)}")
    COLS = ["ARI", "NMI", "macroF1", "minLayerF1", "bP", "bR", "bF1", "ARI_sd", "seed_agreement_ARI", "fit_sec"]
    for subset, mask in (("HELD-OUT (8 slices not used in round 1)", ~S.dev), ("DEV (4 round-1 slices)", S.dev)):
        T = S[mask]
        if T.empty:
            continue
        for (sname, ni), U in T.groupby(["scale", "n_init"], sort=False):
            print(f"\n=========== {subset} | {sname} | n_init={ni} | n_slices={U.slice.nunique()} ===========")
            print(U.groupby("arm", sort=False)[COLS].mean().round(4).to_string())
            for ref_arm in ("E_raw", "E_zp", "EC_shuf_zp"):
                ref = U[U.arm == ref_arm].set_index("slice")
                print(f"-- {PRIMARY} minus {ref_arm}: per-slice dARI, then summary")
                g = U[U.arm == PRIMARY].set_index("slice")
                d = (g[["ARI", "NMI", "macroF1", "bF1", "seed_agreement_ARI"]] -
                     ref[["ARI", "NMI", "macroF1", "bF1", "seed_agreement_ARI"]])
                print("   " + "  ".join(f"{s}:{v:+.3f}" for s, v in d.ARI.items()))
                don = d.ARI.groupby(g.donor).mean()
                print(f"   dARI={d.ARI.mean():+.4f} pos={int((d.ARI > 0).sum())}/{len(d)} donors+={int((don > 0).sum())}/{len(don)} "
                      f"({' '.join(f'{k}:{v:+.3f}' for k, v in don.items())}) dNMI={d.NMI.mean():+.4f} "
                      f"dmacroF1={d.macroF1.mean():+.4f} dbF1={d.bF1.mean():+.4f} dAgree={d.seed_agreement_ARI.mean():+.4f}")
    f1c = [c for c in S.columns if c.startswith("F1[")]
    print("\n-- per-layer F1, held-out slices, L0-L2, first n_init (mean over slices with that layer)")
    H = S[(~S.dev) & (S.scale == "L0-L2") & (S.n_init == a.ninit_primary_scale[0])]
    if not H.empty:
        print(H.groupby("arm", sort=False)[f1c].mean().round(3).to_string())
    print(f"\nSaved to {out}")
    print("Decision rules are in N4_CONFIRM_V2_PLAN_20261214.md (fixed before running). Held-out = not used for")
    print("N4 selection; all 12 slices were used in the earlier CellCharter study, so this is NOT an independent test.")


if __name__ == "__main__":
    main()
