from pathlib import Path
import numpy as np
import scanpy as sc
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

ROOT = Path(r"D:\paper\AWCST_reproduction")
DATA = Path(r"D:\paper\spAttClu_reproduction\external_data\hf_hanshu_151508\DLPFC_151508.h5ad")

SEED = 42
np.random.seed(SEED)

print("[1/5] Loading data...", flush=True)
adata = sc.read_h5ad(DATA)
adata.var_names_make_unique()
print("Original shape:", adata.shape)

print("[2/5] Preprocessing...", flush=True)
sc.pp.highly_variable_genes(
    adata, n_top_genes=3000, flavor="seurat_v3"
)
adata = adata[:, adata.var["highly_variable"]].copy()
sc.pp.normalize_total(adata, target_sum=10000)
sc.pp.log1p(adata)
sc.pp.scale(adata, max_value=10)

X = np.asarray(adata.X, dtype=np.float32)
coords = np.asarray(adata.obsm["spatial"], dtype=np.float64)
n = X.shape[0]

assert np.isfinite(X).all()
assert np.isfinite(coords).all()

print("Processed shape:", X.shape)

print("[3/5] Building spatial graph...", flush=True)
dist, idx = NearestNeighbors(
    n_neighbors=6, metric="euclidean"
).fit(coords).kneighbors()

target = np.repeat(np.arange(n), 6)
source = idx.ravel()
mask = dist.ravel() <= 150

edge_spatial = np.stack([
    source[mask], target[mask]
]).astype(np.int64)

degree = np.bincount(edge_spatial[1], minlength=n)

print("Spatial edges:", edge_spatial.shape[1])
print("Mean spatial degree:", degree.mean())
print("Isolated spots:", (degree == 0).sum())

print("[4/5] Building feature graph...", flush=True)
pca = PCA(
    n_components=50,
    svd_solver="randomized",
    random_state=SEED
).fit_transform(X)

_, idx = NearestNeighbors(
    n_neighbors=6, metric="cosine"
).fit(pca).kneighbors()

edge_feature = np.stack([
    idx.ravel(), np.repeat(np.arange(n), 6)
]).astype(np.int64)

print("Feature edges:", edge_feature.shape[1])

print("[5/5] Saving preprocessed data...", flush=True)
output = ROOT / "prepared_151508.npz"

np.savez(
    output,
    X=X,
    coords=coords,
    edge_spatial=edge_spatial,
    edge_feature=edge_feature,
    spot_ids=np.asarray(adata.obs_names, dtype=str),
    gene_ids=np.asarray(adata.var_names, dtype=str),
    seed=SEED
)

print("Saved:", output)
print("PREPROCESSING SUCCESS")
