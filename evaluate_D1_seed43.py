from pathlib import Path
from datetime import datetime
import subprocess
import json
import numpy as np
import pandas as pd
import scanpy as sc

from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score
)

ROOT = Path(r"D:\paper\AWCST_reproduction")

RUN = ROOT / "results" / "diagnostic_D1_meanrec_seed43_20261210_204046"

DATA = Path(r"D:\paper\spAttClu_reproduction\external_data\hf_hanshu_151508\DLPFC_151508.h5ad")

RSCRIPT = r"C:\Program Files\R\R-4.5.1\bin\Rscript.exe"

OUT = RUN / datetime.now().strftime("evaluation_%Y%m%d_%H%M%S")
OUT.mkdir(exist_ok=False)

SEED = 42
K = 7

ids = np.load(RUN / "spot_ids.npy").astype(str)

adata = sc.read_h5ad(DATA)

assert adata.obs_names.is_unique
assert len(np.unique(ids)) == len(ids)
assert pd.Index(ids).isin(adata.obs_names).all()

truth = adata.obs["cluster"].reindex(ids).astype(str).to_numpy()

valid_labels = [f"Layer_{i}" for i in range(1, 7)] + ["WM"]
valid = np.isin(truth, valid_labels)

print("Total spots:", len(ids))
print("Evaluable spots:", valid.sum())
print("Excluded labels:", (~valid).sum())

r_code = """
library(mclust)
args <- commandArgs(trailingOnly=TRUE)
set.seed(42)
x <- as.matrix(read.csv(args[1], header=FALSE))
fit <- Mclust(x, G=7, modelNames="EEE", verbose=FALSE)
if (is.null(fit$classification)) {
    stop("mclust did not return classifications")
}
write.table(fit$classification, file=args[2],
            row.names=FALSE, col.names=FALSE)
"""

r_file = OUT / "cluster.R"
r_file.write_text(r_code, encoding="utf-8")

results = []

for mode in ["reconstruction_pca50", "embedding"]:

    print("\nEvaluating:", mode, flush=True)

    if mode == "reconstruction_pca50":
        x = np.load(RUN / "reconstruction.npy")
        x = PCA(
            n_components=50,
            svd_solver="randomized",
            random_state=SEED
        ).fit_transform(x)
    else:
        x = np.load(RUN / "embedding.npy")

    assert x.shape == (len(ids), 50)
    assert np.isfinite(x).all()

    input_file = OUT / f"{mode}_features.csv"
    output_file = OUT / f"{mode}_clusters.txt"

    np.savetxt(input_file, x, delimiter=",")

    subprocess.run(
        [RSCRIPT, str(r_file), str(input_file), str(output_file)],
        check=True
    )

    pred = np.loadtxt(output_file, dtype=int)

    assert len(pred) == len(ids)

    ari = adjusted_rand_score(truth[valid], pred[valid])

    nmi = normalized_mutual_info_score(
        truth[valid], pred[valid],
        average_method="arithmetic"
    )

    row = {
        "method": "D1_seed43",
        "dataset": "151508",
        "input": mode,
        "cluster_model": "EEE",
        "train_seed": 43, "cluster_seed": SEED,
        "oracle_k": K,
        "n_valid": int(valid.sum()),
        "n_clusters": int(len(np.unique(pred))),
        "ARI": ari,
        "NMI": nmi
    }

    results.append(row)

    pd.DataFrame({
        "spot_id": ids,
        "ground_truth": truth,
        "prediction": pred,
        "evaluated": valid
    }).to_csv(
        OUT / f"{mode}_predictions.csv", index=False
    )

    print(f"ARI = {ari:.6f}")
    print(f"NMI = {nmi:.6f}")

    pd.DataFrame(results).to_csv(
        OUT / "metrics.csv", index=False
    )

print("\nResults:")
print(pd.DataFrame(results).to_string(index=False))
print("Saved:", OUT)
print("EVALUATION SUCCESS")

