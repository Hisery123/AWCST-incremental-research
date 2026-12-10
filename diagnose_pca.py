from pathlib import Path
from datetime import datetime
import subprocess
import numpy as np
import pandas as pd
import scanpy as sc
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

ROOT = Path(r"D:\paper\AWCST_reproduction")
DATA = Path(r"D:\paper\spAttClu_reproduction\external_data\hf_hanshu_151508\DLPFC_151508.h5ad")
RSCRIPT = r"C:\Program Files\R\R-4.5.1\bin\Rscript.exe"

R_FILE = ROOT / "results/baseline_151508_seed42_20261210_191825/evaluation_20261210_192849/cluster.R"

OUT = ROOT / "results" / datetime.now().strftime("diagnostic_pca_%Y%m%d_%H%M%S")
OUT.mkdir(parents=True, exist_ok=False)

data = np.load(ROOT / "prepared_151508.npz")
x = data["X"]
ids = data["spot_ids"].astype(str)

adata = sc.read_h5ad(DATA)
assert pd.Index(ids).isin(adata.obs_names).all()

truth = adata.obs["cluster"].reindex(ids).astype(str).to_numpy()
valid = np.isin(truth, [f"Layer_{i}" for i in range(1, 7)] + ["WM"])

print("Running PCA baseline...", flush=True)

z = PCA(
    n_components=50,
    svd_solver="randomized",
    random_state=42
).fit_transform(x)

np.savetxt(OUT / "features.csv", z, delimiter=",")

subprocess.run([
    RSCRIPT,
    str(R_FILE),
    str(OUT / "features.csv"),
    str(OUT / "clusters.txt")
], check=True)

pred = np.loadtxt(OUT / "clusters.txt", dtype=int)
assert len(pred) == len(ids)

ari = adjusted_rand_score(truth[valid], pred[valid])
nmi = normalized_mutual_info_score(truth[valid], pred[valid])

pd.DataFrame([{
    "method": "PCA50_mclust_EEE",
    "dataset": "151508",
    "seed": 42,
    "oracle_k": 7,
    "ARI": ari,
    "NMI": nmi
}]).to_csv(OUT / "metrics.csv", index=False)

print(f"ARI = {ari:.6f}")
print(f"NMI = {nmi:.6f}")
print("Saved:", OUT)
print("DIAGNOSTIC SUCCESS")
