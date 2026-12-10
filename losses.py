from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from model import AWCST, normalized_adj

ROOT = Path(r"D:\paper\AWCST_reproduction")


def transform(z):
    return F.relu(F.normalize(z, p=2, dim=1))


def linear_mmd(z, h):
    return (z.mean(dim=0) - h.mean(dim=0)).square().sum()


def info_nce(z, h, temperature=0.05):
    z = F.normalize(z, p=2, dim=1)
    h = F.normalize(h, p=2, dim=1)

    logits = z @ h.T / temperature
    labels = torch.arange(z.shape[0], device=z.device)

    return F.cross_entropy(logits, labels)


def awcst_loss(x, x_hat, zs, zf, h,
               temperature=0.05, lam=0.015):

    zs_t = transform(zs)
    zf_t = transform(zf)
    h_t = transform(h)

    mmd_s = linear_mmd(zs_t, h_t)
    mmd_f = linear_mmd(zf_t, h_t)

    weights = torch.softmax(
        -torch.stack([mmd_s, mmd_f]), dim=0
    )

    cl_s = info_nce(zs_t, h_t, temperature)
    cl_f = info_nce(zf_t, h_t, temperature)

    cl = weights[0] * cl_s + weights[1] * cl_f

    # Equation 4-8: average squared L2 error per spot.
    rec = (x_hat - x).square().sum(dim=1).mean()

    total = rec + lam * cl

    stats = {
        "rec": rec.item(),
        "mse": F.mse_loss(x_hat, x).item(),
        "cl": cl.item(),
        "mmd_s": mmd_s.item(),
        "mmd_f": mmd_f.item(),
        "w_s": weights[0].item(),
        "w_f": weights[1].item()
    }

    return total, stats


if __name__ == "__main__":
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()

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

    model.train()

    for epoch in range(1, 6):
        optimizer.zero_grad()

        zs, zf, h, x_hat = model(x, adj_s, adj_f)

        loss, stats = awcst_loss(
            x, x_hat, zs, zf, h
        )

        assert torch.isfinite(loss)

        loss.backward()

        for name, p in model.named_parameters():
            assert p.grad is not None, name
            assert torch.isfinite(p.grad).all(), name

        optimizer.step()

        print(
            f"Epoch {epoch:02d} | "
            f"Total={loss.item():.6f} | "
            f"Rec={stats['rec']:.6f} | "
            f"MSE={stats['mse']:.6f} | "
            f"CL={stats['cl']:.6f} | "
            f"MMD_s={stats['mmd_s']:.6f} | "
            f"MMD_f={stats['mmd_f']:.6f} | "
            f"W_s={stats['w_s']:.6f} | "
            f"W_f={stats['w_f']:.6f}",
            flush=True
        )

    torch.cuda.synchronize()

    print("Peak GPU allocated MiB:",
          torch.cuda.max_memory_allocated() / 1024**2)

    print("JOINT LOSS TRAINING SUCCESS")
