"""Zero-compute re-evaluation of the N4 v1 predictions already saved on the experiment machine.

Reads  <v1_dir>/pred_<slice>_<scale>_<arm>_s<seed>.txt  (written by n4_composition_pilot_v1.py)
plus spots_aligned.csv (order/coordinates) and the h5ad labels. No model is fitted.
Adds what v1 did not print: matched per-layer precision/recall/F1, macro-F1, worst-layer F1,
boundary precision/recall, and label-free between-seed agreement.

  python n4_eval_v1_predictions.py --v1_dir D:\\paper\\n4_composition_pilot\\n4_pilot_v1_20261212_233443 \
         --slices 151507 151508 151669 151673
"""
import argparse
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import n4_metrics as M

ap = argparse.ArgumentParser()
ap.add_argument("--v1_dir", required=True)
ap.add_argument("--slices", nargs="+", required=True)
ap.add_argument("--pos_root", default=r"D:\paper\ST_Benchmark_Planning\mvp\data")
ap.add_argument("--data_dir", default=r"D:\paper\data\DLPFC")
ap.add_argument("--label_key", default="cluster")
ap.add_argument("--out", default=r"D:\paper\n4_composition_pilot")
a = ap.parse_args()
pd.set_option("display.width", 250, "display.max_rows", 500, "display.max_columns", 80)
v1 = Path(a.v1_dir)
out = Path(a.out) / f"n4_eval_v1preds_{datetime.now():%Y%m%d_%H%M%S}"
out.mkdir(parents=True, exist_ok=False)
pat = re.compile(r"^pred_(\d+)_(L0-L\d)_(.+)_s(\d+)\.txt$")

rows, agree, missing = [], [], []
for sl in a.slices:
    pos = pd.read_csv(Path(a.pos_root) / sl / "spots_aligned.csv", dtype={"barcode": str})
    barcodes = pd.Index(pos.barcode)
    truth, valid = M.load_truth(Path(a.data_dir) / f"{sl}.h5ad", barcodes, a.label_key)
    ei, ej = M.upper_edges(M.hex_adjacency(pos.array_row.to_numpy(), pos.array_col.to_numpy()))
    files = sorted(v1.glob(f"pred_{sl}_*_s*.txt"))
    if not files:
        missing.append(sl)
        print(f"[{sl}] no prediction files in {v1}")
        continue
    groups = {}
    for f in files:
        mt = pat.match(f.name)
        if not mt:
            continue
        _, scale, arm, seed = mt.groups()
        p = np.loadtxt(f, dtype=int)
        if len(p) != len(barcodes):
            raise SystemExit(f"LENGTH_MISMATCH {f.name}: {len(p)} vs {len(barcodes)}")
        rows.append(dict(slice=sl, scale=scale, arm=arm, seed=int(seed), **M.full_metrics(p, truth, valid, ei, ej)))
        groups.setdefault((scale, arm), []).append(p)
    for (scale, arm), ps in groups.items():
        agree.append(dict(slice=sl, scale=scale, arm=arm, n_seeds=len(ps), seed_agreement_ARI=M.seed_agreement(ps)))
    print(f"[{sl}] {len(files)} prediction files evaluated", flush=True)

if not rows:
    raise SystemExit("No predictions found; check --v1_dir. Missing files are a local-path issue, not a failure.")
R = pd.DataFrame(rows)
R.to_csv(out / "v1_per_seed_full_metrics.csv", index=False)
S = M.summarise(rows, ["slice", "scale", "arm"]).merge(pd.DataFrame(agree), on=["slice", "scale", "arm"])
S.to_csv(out / "v1_per_slice_summary.csv", index=False)

BASE = "E_scVIrawbaseline"
COLS = ["ARI", "NMI", "macroF1", "minLayerF1", "bP", "bR", "bF1", "ARI_sd", "seed_agreement_ARI"]
for scale in sorted(S.scale.unique()):
    T = S[S.scale == scale]
    print(f"\n=========== {scale}: mean over slices ===========")
    print(T.groupby("arm", sort=False)[COLS].mean().round(4).to_string())
    ref = T[T.arm == BASE].set_index("slice")
    if ref.empty:
        continue
    print(f"-- paired difference vs {BASE} (mean; slices >0 of {len(ref)})")
    for arm, g in T.groupby("arm", sort=False):
        if arm == BASE:
            continue
        d = g.set_index("slice")[COLS] - ref[COLS]
        print(f"   {arm:30s} " + "  ".join(f"d{c}={d[c].mean():+.4f}({int((d[c] > 0).sum())})" for c in
                                            ("ARI", "macroF1", "minLayerF1", "bP", "bR", "seed_agreement_ARI")))
    f1c = [c for c in T.columns if c.startswith("F1[")]
    print("-- per-layer F1 (mean over slices; layers absent in a slice are skipped)")
    print(T.groupby("arm", sort=False)[f1c].mean().round(3).to_string())
print(f"\nSaved to {out}")
print("Exploratory re-evaluation of already seen development predictions; labels used only for scoring.")
