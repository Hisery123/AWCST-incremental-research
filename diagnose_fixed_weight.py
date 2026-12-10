from pathlib import Path
from datetime import datetime
import numpy as np
import pandas as pd
import torch
import json
import time

from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from model import AWCST, normalized_adj
from losses_fixed import awcst_loss

ROOT = Path(r"D:\paper\AWCST_reproduction")

OUT = ROOT / "results" / datetime.now().strftime(
    "diagnostic_D3_fixedweight_%Y%m%d_%H%M%S"
)
OUT.mkdir(parents=True, exist_ok=False)

SEED = 42
EPOCHS = 600

np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda")
torch.cuda.reset_peak_memory_stats()

data = np.load(ROOT / "prepared_151508.npz")
x = torch.tensor(data["X"], dtype=torch.float32, device=device)

adj_s = normalized_adj(data["edge_spatial"], len(x), device)
adj_f = normalized_adj(data["edge_feature"], len(x), device)

model = AWCST().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

config = {
    "experiment": "D3_fixed_weight",
    "stage": "development",
    "seed": SEED,
    "epochs": EPOCHS,
    "lr": 0.001,
    "lambda": 0.015,
    "temperature": 0.05,
    "rec_divisor": int(x.shape[1]),
    "oracle_k": 7,
    "baseline": "baseline_151508_seed42_20261210_191825"
}

(OUT / "config.json").write_text(
    json.dumps(config, indent=2), encoding="utf-8"
)

logs = []
start = time.time()

model.train()

print("D3 FIXED WEIGHT DIAGNOSTIC", flush=True)
print("Output:", OUT, flush=True)

for epoch in range(1, EPOCHS + 1):

    optimizer.zero_grad()

    zs, zf, h, x_hat = model(x, adj_s, adj_f)

    # Algebraically equivalent to:
    # mean reconstruction MSE + 0.015 * CL
    raw_loss, stats = awcst_loss(
        x, x_hat, zs, zf, h,
        temperature=0.05,
        lam=0.015 * x.shape[1]
    )

    loss = raw_loss / x.shape[1]

    assert torch.isfinite(loss), epoch

    loss.backward()
    optimizer.step()

    logs.append({
        "epoch": epoch,
        "total": loss.item(),
        **stats
    })

    if epoch == 1 or epoch % 50 == 0:
        print(
            f"Epoch {epoch:03d} | "
            f"Loss={loss.item():.6f} | "
            f"MSE={stats['mse']:.6f} | "
            f"CL={stats['cl']:.6f} | "
            f"W_s={stats['w_s']:.4f} | "
            f"W_f={stats['w_f']:.4f}",
            flush=True
        )
        pd.DataFrame(logs).to_csv(
            OUT / "training_log.csv", index=False
        )

model.eval()

with torch.no_grad():
    zs, zf, h, x_hat = model(x, adj_s, adj_f)

    embedding = h.cpu().numpy()
    reconstruction = x_hat.cpu().numpy()

np.save(OUT / "embedding.npy", embedding)
np.save(OUT / "reconstruction.npy", reconstruction)
np.save(OUT / "spot_ids.npy", data["spot_ids"])

torch.save(
    {k: v.cpu() for k, v in model.state_dict().items()},
    OUT / "model.pt"
)

torch.cuda.synchronize()

print("Training seconds:", time.time() - start)
print("Peak GPU MiB:",
      torch.cuda.max_memory_allocated() / 1024**2)

label_file = ROOT / (
    "results/baseline_151508_seed42_20261210_191825/"
    "evaluation_20261210_192849/"
    "reconstruction_pca50_predictions.csv"
)

labels = pd.read_csv(label_file)
ids = data["spot_ids"].astype(str)

assert np.array_equal(
    labels["spot_id"].astype(str).to_numpy(), ids
)

truth = labels["ground_truth"].astype(str).to_numpy()
valid = np.isin(
    truth, [f"Layer_{i}" for i in range(1, 7)] + ["WM"]
)

rec_pca = PCA(
    n_components=50,
    svd_solver="randomized",
    random_state=SEED
).fit_transform(reconstruction)

rows = []

for name, z in [
    ("reconstruction_pca50", rec_pca),
    ("embedding", embedding)
]:

    assert np.isfinite(z).all()

    pred = KMeans(
        n_clusters=7,
        random_state=SEED,
        n_init=20
    ).fit_predict(z.astype(np.float64))

    ari = adjusted_rand_score(truth[valid], pred[valid])
    nmi = normalized_mutual_info_score(truth[valid], pred[valid])

    rows.append({
        "method": "D3_fixedweight",
        "input": name,
        "seed": SEED,
        "oracle_k": 7,
        "ARI": ari,
        "NMI": nmi
    })

    print(f"{name}: ARI={ari:.6f}, NMI={nmi:.6f}")

pd.DataFrame(rows).to_csv(
    OUT / "metrics.csv", index=False
)

print("Saved:", OUT)
print("D3 DIAGNOSTIC SUCCESS")

