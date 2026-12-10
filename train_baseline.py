from pathlib import Path
from datetime import datetime
import csv
import json
import time
import hashlib
import numpy as np
import torch

from model import AWCST, normalized_adj
from losses import awcst_loss

ROOT = Path(r"D:\paper\AWCST_reproduction")
SEED = 42
EPOCHS = 600

np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda")
torch.cuda.reset_peak_memory_stats()

run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
out = ROOT / "results" / f"baseline_151508_seed42_{run_id}"
out.mkdir(parents=True, exist_ok=False)

config = {
    "method": "AWCST_independent_reimplementation",
    "dataset": "DLPFC_151508",
    "stage": "development",
    "seed": SEED,
    "epochs": EPOCHS,
    "lr": 0.001,
    "latent_dim": 50,
    "heads": 5,
    "noise_std": 0.1,
    "lambda": 0.015,
    "temperature": 0.05,
    "optimizer": "Adam",
    "torch": torch.__version__,
    "gpu": torch.cuda.get_device_name(0),
    "code_sha256": {
        name: hashlib.sha256(
            (ROOT / name).read_bytes()
        ).hexdigest()
        for name in ["prepare_data.py", "model.py", "losses.py"]
    }
}

(out / "config.json").write_text(
    json.dumps(config, indent=2), encoding="utf-8"
)

data = np.load(ROOT / "prepared_151508.npz")

x = torch.tensor(
    data["X"], dtype=torch.float32, device=device
)

adj_s = normalized_adj(
    data["edge_spatial"], len(x), device
)

adj_f = normalized_adj(
    data["edge_feature"], len(x), device
)

model = AWCST().to(device)
optimizer = torch.optim.Adam(
    model.parameters(), lr=0.001
)

start = time.time()
model.train()

print("AWCST BASELINE TRAINING", flush=True)
print("Output:", out, flush=True)

with open(out / "training_log.csv", "w", newline="") as f:

    writer = None

    for epoch in range(1, EPOCHS + 1):

        optimizer.zero_grad()

        zs, zf, h, x_hat = model(x, adj_s, adj_f)

        loss, stats = awcst_loss(
            x, x_hat, zs, zf, h
        )

        assert torch.isfinite(loss), f"Invalid loss at {epoch}"

        loss.backward()
        optimizer.step()

        row = {
            "epoch": epoch,
            "total": loss.item(),
            **stats,
            "elapsed_sec": time.time() - start
        }

        if writer is None:
            writer = csv.DictWriter(f, fieldnames=row.keys())
            writer.writeheader()

        writer.writerow(row)
        f.flush()

        if epoch == 1 or epoch % 25 == 0:
            print(
                f"Epoch {epoch:03d}/{EPOCHS} | "
                f"Loss={loss.item():.6f} | "
                f"MSE={stats['mse']:.6f} | "
                f"CL={stats['cl']:.6f} | "
                f"W_s={stats['w_s']:.4f} | "
                f"W_f={stats['w_f']:.4f} | "
                f"Elapsed={time.time()-start:.1f}s",
                flush=True
            )

model.eval()

with torch.no_grad():
    zs, zf, h, x_hat = model(x, adj_s, adj_f)

    assert torch.isfinite(h).all()
    assert torch.isfinite(x_hat).all()

    np.save(out / "embedding.npy", h.cpu().numpy())
    np.save(out / "reconstruction.npy", x_hat.cpu().numpy())
    np.save(out / "spot_ids.npy", data["spot_ids"])

torch.save(
    {k: v.cpu() for k, v in model.state_dict().items()},
    out / "model.pt"
)

torch.cuda.synchronize()

print("Training seconds:", time.time() - start)
print("Peak GPU MiB:",
      torch.cuda.max_memory_allocated() / 1024**2)
print("Results saved:", out)
print("BASELINE TRAINING SUCCESS")
