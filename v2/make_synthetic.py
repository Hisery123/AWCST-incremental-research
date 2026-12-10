"""Synthetic layered slice for smoke-testing the pipeline only. Not evidence of anything.

  python make_synthetic.py out_dir   ->  out_dir/SYN.h5ad
"""
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import scipy.sparse as sp

rng = np.random.default_rng(0)
rows, cols, genes, layers = 30, 40, 3500, 5
xy = np.array([[c * 137.0 + (r % 2) * 68.5, r * 118.6] for r in range(rows) for c in range(cols)])
layer = (xy[:, 0] / (xy[:, 0].max() + 1) * layers).astype(int)
base = rng.gamma(0.3, 1.0, size=(layers, genes))
for k in range(layers):
    base[k, k * 60:(k + 1) * 60] += 3.0
counts = rng.poisson(base[layer] * rng.uniform(0.5, 1.5, size=(len(xy), 1)))
a = ad.AnnData(sp.csr_matrix(counts.astype(np.float32)))
a.obs["cluster"] = [f"Layer_{k + 1}" for k in layer]
a.obs.iloc[:3, 0] = "nan"
a.obsm["spatial"] = xy
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
a.write_h5ad(out / "SYN.h5ad")
print("wrote", out / "SYN.h5ad", a.shape)
