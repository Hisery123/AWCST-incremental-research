"""AWCST v2: one portable runner for protocol checks and candidate-mechanism screening.

Independent reimplementation (not the original authors' code). History in the repo
root (B0-B3) is untouched; every run here writes to a new directory.

Paths come from the command line or environment variables, never hard-coded:
  AWCST_DATA_DIR  directory with <slice>.h5ad files (or pass --h5ad)
  AWCST_OUT_DIR   output root (default: ./results_v2)
  RSCRIPT         path to Rscript.exe (optional; mclust is skipped and recorded if absent)

Example:
  python awcst2.py --slice 151508 --h5ad D:/data/DLPFC_151508.h5ad --tag B1
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, homogeneity_score,
                             normalized_mutual_info_score)
from sklearn.neighbors import NearestNeighbors

LABEL_KEYS = ["cluster", "ground_truth", "layer_guess", "Region", "annotation"]
INVALID = {"nan", "NA", "NaN", "None", "", "unknown", "Unknown"}


# ----------------------------------------------------------------- data
def prepare(h5ad, norm_scope="hvg", zero_center=True, n_hvg=3000,
            k=6, radius=150.0, label_key=None, seed=42):
    """norm_scope: 'hvg' = subset HVG then normalise (legacy B0-B3);
    'all' = normalise on all genes then subset (GraphST source convention)."""
    import scanpy as sc
    adata = sc.read_h5ad(h5ad)
    adata.var_names_make_unique()
    sc.pp.highly_variable_genes(adata, n_top_genes=n_hvg, flavor="seurat_v3")
    if norm_scope == "hvg":
        adata = adata[:, adata.var["highly_variable"]].copy()
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    sc.pp.scale(adata, zero_center=zero_center, max_value=10)
    if norm_scope == "all":
        adata = adata[:, adata.var["highly_variable"]].copy()
    X = adata.X.toarray() if sp.issparse(adata.X) else np.asarray(adata.X)
    X = X.astype(np.float32)
    coords = np.asarray(adata.obsm["spatial"], dtype=np.float64)
    n = X.shape[0]
    assert np.isfinite(X).all() and np.isfinite(coords).all()

    dist, idx = NearestNeighbors(n_neighbors=k).fit(coords).kneighbors()
    mask = dist.ravel() <= radius
    e_s = np.stack([idx.ravel()[mask], np.repeat(np.arange(n), k)[mask]])

    pca = PCA(n_components=50, svd_solver="randomized",
              random_state=seed).fit_transform(X).astype(np.float32)
    _, idf = NearestNeighbors(n_neighbors=k, metric="cosine").fit(pca).kneighbors()
    e_f = np.stack([idf.ravel(), np.repeat(np.arange(n), k)])

    if label_key is None:
        label_key = next((c for c in LABEL_KEYS if c in adata.obs), None)
    if label_key is None:
        truth = np.array(["nan"] * n)
    else:
        truth = adata.obs[label_key].astype(str).to_numpy()
    return dict(X=X, coords=coords, pca=pca, e_s=e_s.astype(np.int64),
                e_f=e_f.astype(np.int64), truth=truth,
                spot_ids=np.asarray(adata.obs_names, dtype=str),
                label_key=str(label_key))


def binary_adj(edges, n, symmetric):
    a = sp.coo_matrix((np.ones(edges.shape[1]), (edges[1], edges[0])),
                      shape=(n, n)).tocsr()
    a.data[:] = 1.0
    if symmetric:
        a = a.maximum(a.T)
    a.setdiag(0)
    a.eliminate_zeros()
    return a


def norm_adj(edges, n, symmetric, device):
    """Row i aggregates its neighbours j plus itself, weight 1/sqrt(d_i d_j)."""
    a = binary_adj(edges, n, symmetric) + sp.eye(n, format="csr")
    d = np.asarray(a.sum(1)).ravel()
    dinv = sp.diags(np.power(np.maximum(d, 1.0), -0.5))
    a = (dinv @ a @ dinv).tocoo()
    return torch.sparse_coo_tensor(
        np.vstack([a.row, a.col]), a.data.astype(np.float32), (n, n),
        device=device).coalesce()


def khop(edges, n, hops):
    """Symmetric k-hop neighbourhood (binary CSR, no self loops)."""
    a = binary_adj(edges, n, True)
    reach, cur = a.copy(), a.copy()
    for _ in range(hops - 1):
        cur = (cur @ a)
        cur.data[:] = 1.0
        reach = reach.maximum(cur)
    reach.setdiag(0)
    reach.eliminate_zeros()
    return reach.tocsr()


def prior_reliability(data, radius_mult=3.0, radius=150.0):
    """A2 structural prior. r_s: mean PCA-cosine between a spot and its spatial
    neighbours (low at domain boundaries). r_f: share of a spot's feature-graph
    neighbours lying within radius_mult*radius (low when expression neighbours
    are spatially scattered)."""
    n = data["X"].shape[0]
    p = data["pca"] / (np.linalg.norm(data["pca"], axis=1, keepdims=True) + 1e-12)
    a_s = binary_adj(data["e_s"], n, True).tocoo()
    cos = (p[a_s.row] * p[a_s.col]).sum(1)
    deg = np.maximum(np.bincount(a_s.row, minlength=n), 1)
    r_s = np.bincount(a_s.row, weights=cos, minlength=n) / deg
    r_s[np.bincount(a_s.row, minlength=n) == 0] = np.median(r_s)
    src, dst = data["e_f"]
    d = np.linalg.norm(data["coords"][src] - data["coords"][dst], axis=1)
    near = (d <= radius_mult * radius).astype(float)
    r_f = np.bincount(dst, weights=near, minlength=n) / np.maximum(
        np.bincount(dst, minlength=n), 1)
    z = lambda v: (v - v.mean()) / (v.std() + 1e-8)
    return np.stack([z(r_s), z(r_f)], 1).astype(np.float32)


# ----------------------------------------------------------------- model
class GraphConv(nn.Module):
    def __init__(self, i, o):
        super().__init__()
        self.linear = nn.Linear(i, o)

    def forward(self, x, adj):
        return self.linear(torch.sparse.mm(adj, x))


class GlobalFusion(nn.Module):
    """Legacy fusion: multi-head self-attention across all spots on [Zs;Zf]."""
    def __init__(self, dim=50, heads=5):
        super().__init__()
        self.heads, self.hd = heads, dim // heads
        self.q, self.k, self.v = (nn.Linear(dim * 2, dim) for _ in range(3))
        self.out = nn.Linear(dim, dim)

    def forward(self, zs, zf):
        z = torch.cat([zs, zf], -1)
        n = z.shape[0]
        sp_ = lambda x: x.reshape(n, self.heads, self.hd).transpose(0, 1).unsqueeze(0)
        h = F.scaled_dot_product_attention(sp_(self.q(z)), sp_(self.k(z)), sp_(self.v(z)))
        return self.out(h.squeeze(0).transpose(0, 1).reshape(n, -1)), None


class GateFusion(nn.Module):
    """Candidate C: per-spot attention over the two views (after MGCN-DCL eq. 4-26)."""
    def __init__(self, dim=50, hidden=32):
        super().__init__()
        self.w = nn.Linear(dim, hidden)
        self.q = nn.Linear(hidden, 1, bias=False)
        self.out = nn.Linear(dim, dim)

    def forward(self, zs, zf):
        z = torch.stack([zs, zf], 1)                       # N,2,d
        a = torch.softmax(self.q(torch.tanh(self.w(z))), 1)  # N,2,1
        return self.out((a * z).sum(1)), a.squeeze(-1)


class AWCST(nn.Module):
    def __init__(self, in_dim, dim=50, heads=5, noise=0.1, fusion="global"):
        super().__init__()
        self.noise = noise
        self.enc_s, self.enc_f = GraphConv(in_dim, dim), GraphConv(in_dim, dim)
        self.fusion = GlobalFusion(dim, heads) if fusion == "global" else GateFusion(dim)
        self.dec = GraphConv(dim, in_dim)

    def forward(self, x, adj_s, adj_f):
        xg = x + torch.randn_like(x) * self.noise if self.training else x
        zs, zf = self.enc_s(x, adj_s), self.enc_f(xg, adj_f)
        h, gate = self.fusion(zs, zf)
        return zs, zf, h, self.dec(h, adj_s), gate


# ----------------------------------------------------------------- loss
def transform(z):
    return F.relu(F.normalize(z, dim=1))


def nce_per_spot(z, h, tau, neg_mask):
    logits = F.normalize(z, dim=1) @ F.normalize(h, dim=1).T / tau
    if neg_mask is not None:
        logits = logits.masked_fill(neg_mask, float("-inf"))
    return F.cross_entropy(logits, torch.arange(len(z), device=z.device),
                           reduction="none")


class Loss:
    def __init__(self, args, n, device, local_avg=None, prior=None, neg_mask=None):
        self.a, self.local_avg, self.prior, self.neg_mask = args, local_avg, prior, neg_mask
        g = torch.Generator().manual_seed(args.seed + 1000)
        self.perm = torch.randperm(n, generator=g).to(device)

    def weights(self, zs_t, zf_t, h_t):
        """Returns (N,2) per-spot weights, rows sum to 1."""
        a, n = self.a, len(h_t)
        if a.weight == "fixed":
            w = h_t.new_full((n, 2), 0.5)
        elif a.weight == "global_mmd":            # original AWCST, gradient kept
            d = torch.stack([(zs_t.mean(0) - h_t.mean(0)).square().sum(),
                             (zf_t.mean(0) - h_t.mean(0)).square().sum()])
            w = torch.softmax(-d, 0).expand(n, 2)
        elif a.weight == "local_mmd":             # candidate A1
            mh = torch.sparse.mm(self.local_avg, h_t)
            d = torch.stack(
                [(torch.sparse.mm(self.local_avg, v) - mh).square().sum(1)
                 for v in (zs_t, zf_t)], 1).detach()
            w = torch.softmax(-d / (d.std() + 1e-8) / a.w_temp, 1)
        elif a.weight == "prior":                 # candidate A2
            w = torch.softmax(self.prior / a.w_temp, 1)
        else:
            raise ValueError(a.weight)
        if a.shuffle_w:                           # control: same distribution, random spots
            w = w[self.perm]
        return w

    def __call__(self, x, x_hat, zs, zf, h):
        a = self.a
        zs_t, zf_t, h_t = transform(zs), transform(zf), transform(h)
        w = self.weights(zs_t, zf_t, h_t)
        ls = nce_per_spot(zs_t, h_t, a.tau, self.neg_mask)
        lf = nce_per_spot(zf_t, h_t, a.tau, self.neg_mask)
        cl = (w[:, 0] * ls + w[:, 1] * lf).mean()
        mse = F.mse_loss(x_hat, x)
        rec = mse if a.rec == "mean" else (x_hat - x).square().sum(1).mean()
        ws = w[:, 0].detach()
        return rec + a.lam * cl, dict(
            mse=mse.item(), cl=cl.item(), cl_s=ls.mean().item(), cl_f=lf.mean().item(),
            w_s_mean=ws.mean().item(), w_s_std=ws.std().item(),
            w_s_min=ws.min().item(), w_s_max=ws.max().item())


# ----------------------------------------------------------------- eval
R_CODE = """library(mclust)
args <- commandArgs(trailingOnly=TRUE)
set.seed(as.integer(args[4]))
x <- as.matrix(read.csv(args[1], header=FALSE))
fit <- Mclust(x, G=as.integer(args[3]), modelNames="EEE", verbose=FALSE)
if (is.null(fit$classification)) stop("mclust did not return classifications")
write.table(fit$classification, file=args[2], row.names=FALSE, col.names=FALSE)
"""


def mclust(x, k, seed, workdir, rscript):
    workdir.mkdir(parents=True, exist_ok=True)
    r, fi, fo = workdir / "cluster.R", workdir / "features.csv", workdir / "clusters.txt"
    r.write_text(R_CODE, encoding="utf-8")
    np.savetxt(fi, x, delimiter=",")
    subprocess.run([rscript, str(r), str(fi), str(fo), str(k), str(seed)],
                   check=True, capture_output=True, timeout=1800)
    pred = np.loadtxt(fo, dtype=int)
    fi.unlink(missing_ok=True)
    return pred


def refine(pred, coords, n_neigh=50):
    """GraphST refine_label: majority vote over the n_neigh nearest other spots."""
    k = min(n_neigh + 1, len(pred))
    _, idx = NearestNeighbors(n_neighbors=k).fit(coords).kneighbors(coords)
    out = np.empty_like(pred)
    for i, nb in enumerate(idx[:, 1:]):
        vals, cnt = np.unique(pred[nb], return_counts=True)
        out[i] = vals[cnt.argmax()]
    return out


def evaluate(rec, emb, data, args, out):
    truth, coords = data["truth"], data["coords"]
    valid = ~np.isin(truth, list(INVALID))
    if valid.sum() == 0:
        return []
    k = args.k or len(np.unique(truth[valid]))
    rscript = os.environ.get("RSCRIPT") or shutil.which("Rscript")
    inputs = {}
    for d in (20, 50):
        inputs[f"rec_pca{d}"] = PCA(n_components=d, svd_solver="randomized",
                                    random_state=args.cluster_seed).fit_transform(rec)
    inputs["emb"] = emb
    rows = []

    def add(inp, method, pred, status="ok"):
        for post, p in (("none", pred), ("refine50", refine(pred, coords) if pred is not None else None)):
            row = dict(input=inp, cluster=method, post=post, k=k, n_valid=int(valid.sum()),
                       status=status, ARI=np.nan, NMI=np.nan, HS=np.nan)
            if p is not None:
                row.update(ARI=adjusted_rand_score(truth[valid], p[valid]),
                           NMI=normalized_mutual_info_score(truth[valid], p[valid]),
                           HS=homogeneity_score(truth[valid], p[valid]))
                np.savetxt(out / f"pred_{inp}_{method}_{post}.txt", p, fmt="%d")
            rows.append(row)

    for inp, x in inputs.items():
        add(inp, "kmeans", KMeans(k, n_init=20, random_state=args.cluster_seed).fit_predict(x))
        if rscript is None:
            add(inp, "mclust_EEE", None, "no_Rscript")
            continue
        try:
            add(inp, "mclust_EEE", mclust(x, k, args.cluster_seed, out / "_mclust", rscript))
        except Exception as e:                    # keep failures on record
            add(inp, "mclust_EEE", None, f"failed:{type(e).__name__}")
    return rows


# ----------------------------------------------------------------- main
def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--slice", required=True)
    p.add_argument("--h5ad")
    p.add_argument("--label_key")
    p.add_argument("--tag", default="run")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--cluster_seed", type=int, default=42)
    p.add_argument("--k", type=int, default=0, help="0 = number of annotated classes (oracle K)")
    p.add_argument("--epochs", type=int, default=600)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lam", type=float, default=0.015)
    p.add_argument("--tau", type=float, default=0.05)
    p.add_argument("--radius", type=float, default=150.0)
    # protocol switches (defaults = legacy B1)
    p.add_argument("--norm_scope", choices=["hvg", "all"], default="hvg")
    p.add_argument("--zero_center", type=int, choices=[0, 1], default=1)
    p.add_argument("--sym", type=int, choices=[0, 1], default=0)
    p.add_argument("--rec", choices=["mean", "sum"], default="mean")
    # mechanism switches (defaults = legacy B1)
    p.add_argument("--weight", choices=["global_mmd", "fixed", "local_mmd", "prior"],
                   default="global_mmd")
    p.add_argument("--w_temp", type=float, default=1.0)
    p.add_argument("--w_hops", type=int, default=2)
    p.add_argument("--shuffle_w", type=int, choices=[0, 1], default=0)
    p.add_argument("--neg_excl_hops", type=int, default=0, help="B: drop <=k-hop spatial neighbours from negatives")
    p.add_argument("--neg_excl_feat", type=int, choices=[0, 1], default=0, help="B: also drop mutual feature-kNN")
    p.add_argument("--fusion", choices=["global", "gate"], default="global")
    p.add_argument("--save_arrays", type=int, choices=[0, 1], default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return p


def run(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if args.device.startswith("cuda"):
        torch.cuda.manual_seed_all(args.seed)
    dev = torch.device(args.device)
    h5ad = args.h5ad or str(Path(os.environ["AWCST_DATA_DIR"]) / f"{args.slice}.h5ad")
    root = Path(os.environ.get("AWCST_OUT_DIR", "results_v2"))
    out = root / f"{args.tag}_{args.slice}_s{args.seed}_{datetime.now():%Y%m%d_%H%M%S_%f}"
    out.mkdir(parents=True, exist_ok=False)

    data = prepare(h5ad, args.norm_scope, bool(args.zero_center),
                   radius=args.radius, label_key=args.label_key)
    n = len(data["X"])
    x = torch.tensor(data["X"], device=dev)
    adj_s = norm_adj(data["e_s"], n, bool(args.sym), dev)
    adj_f = norm_adj(data["e_f"], n, bool(args.sym), dev)

    local_avg = prior = neg_mask = None
    if args.weight == "local_mmd":
        a = (khop(data["e_s"], n, args.w_hops) + sp.eye(n, format="csr")).tocoo()
        deg = np.bincount(a.row, minlength=n)
        local_avg = torch.sparse_coo_tensor(
            np.vstack([a.row, a.col]), (1.0 / deg[a.row]).astype(np.float32),
            (n, n), device=dev).coalesce()
    if args.weight == "prior":
        prior = torch.tensor(prior_reliability(data, radius=args.radius), device=dev)
    if args.neg_excl_hops > 0 or args.neg_excl_feat:
        m = sp.csr_matrix((n, n))
        if args.neg_excl_hops > 0:
            m = m + khop(data["e_s"], n, args.neg_excl_hops)
        if args.neg_excl_feat:
            f = binary_adj(data["e_f"], n, False)
            m = m + f.multiply(f.T)
        m = m.tocoo()
        neg_mask = torch.zeros((n, n), dtype=torch.bool, device=dev)
        neg_mask[torch.as_tensor(m.row, device=dev), torch.as_tensor(m.col, device=dev)] = True
        neg_mask.fill_diagonal_(False)

    cfg = dict(vars(args), h5ad=h5ad, n_spots=n, n_genes=int(x.shape[1]),
               label_key_used=data["label_key"],
               spatial_edges=int(data["e_s"].shape[1]),
               neg_excluded_per_spot=float(neg_mask.sum().item() / n) if neg_mask is not None else 0.0,
               torch=torch.__version__,
               code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               h5ad_bytes=os.path.getsize(h5ad))
    (out / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    model = AWCST(x.shape[1], fusion=args.fusion).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = Loss(args, n, dev, local_avg, prior, neg_mask)
    t0, writer = time.time(), None
    model.train()
    with open(out / "training_log.csv", "w", newline="") as f:
        for ep in range(1, args.epochs + 1):
            opt.zero_grad()
            zs, zf, h, x_hat, gate = model(x, adj_s, adj_f)
            loss, st = loss_fn(x, x_hat, zs, zf, h)
            assert torch.isfinite(loss), f"non-finite loss at epoch {ep}"
            loss.backward()
            opt.step()
            row = dict(epoch=ep, total=loss.item(), **st)
            if gate is not None:
                row.update(gate_s_mean=gate[:, 0].mean().item(), gate_s_std=gate[:, 0].std().item())
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=row.keys())
                writer.writeheader()
            writer.writerow(row)
    train_sec = time.time() - t0

    model.eval()
    with torch.no_grad():
        zs, zf, h, x_hat, gate = model(x, adj_s, adj_f)
        w = loss_fn.weights(transform(zs), transform(zf), transform(h))
    np.savetxt(out / "spot_weight_s.txt", w[:, 0].cpu().numpy(), fmt="%.6f")
    if gate is not None:
        np.savetxt(out / "spot_gate_s.txt", gate[:, 0].cpu().numpy(), fmt="%.6f")
    rec, emb = x_hat.cpu().numpy(), h.cpu().numpy()
    if args.save_arrays:
        np.save(out / "embedding.npy", emb)
        np.save(out / "reconstruction.npy", rec)

    rows = evaluate(rec, emb, data, args, out)
    keys = ["tag", "slice", "seed", "cluster_seed", "norm_scope", "zero_center", "sym", "rec",
            "weight", "w_temp", "w_hops", "shuffle_w", "neg_excl_hops", "neg_excl_feat",
            "fusion", "lam", "tau", "epochs"]
    meta = {k_: getattr(args, k_) for k_ in keys}
    full = [dict(meta, **r, final_mse=st["mse"], final_cl=st["cl"], w_s_std=st["w_s_std"],
                 train_sec=round(train_sec, 1), run_dir=out.name) for r in rows]
    if full:
        pd.DataFrame(full).to_csv(out / "metrics.csv", index=False)
        allf = root / "all_metrics.csv"
        pd.DataFrame(full).to_csv(allf, mode="a", header=not allf.exists(), index=False)
    print(f"[{args.tag} {args.slice} s{args.seed}] {train_sec:.0f}s  "
          + "  ".join(f"{r['input']}/{r['cluster']}/{r['post']}={r['ARI']:.3f}"
                      for r in rows if r["post"] == "none"), flush=True)
    return full


if __name__ == "__main__":
    run(parser().parse_args())
