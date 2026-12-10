from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(r"D:\paper\AWCST_reproduction")


def normalized_adj(edges, n, device):
    edge = torch.as_tensor(edges, dtype=torch.long, device=device)
    nodes = torch.arange(n, device=device)

    # Add self-loops as an explicit reproduction assumption.
    edge = torch.cat([edge, torch.stack([nodes, nodes])], dim=1)
    src, dst = edge

    degree = torch.bincount(dst, minlength=n).float()
    inv = degree.clamp(min=1).pow(-0.5)
    weights = inv[src] * inv[dst]

    return torch.sparse_coo_tensor(
        torch.stack([dst, src]),
        weights,
        (n, n),
        device=device
    ).coalesce()


class GraphConv(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, x, adj):
        return self.linear(torch.sparse.mm(adj, x))


class MultiHeadFusion(nn.Module):
    def __init__(self, dim=50, heads=5):
        super().__init__()
        assert dim % heads == 0

        self.heads = heads
        self.head_dim = dim // heads

        self.q = nn.Linear(dim * 2, dim)
        self.k = nn.Linear(dim * 2, dim)
        self.v = nn.Linear(dim * 2, dim)
        self.out = nn.Linear(dim, dim)

    def forward(self, zs, zf):
        z = torch.cat([zs, zf], dim=-1)
        n = z.shape[0]

        def split(x):
            return x.reshape(
                n, self.heads, self.head_dim
            ).transpose(0, 1).unsqueeze(0)

        q = split(self.q(z))
        k = split(self.k(z))
        v = split(self.v(z))

        h = F.scaled_dot_product_attention(
            q, k, v, dropout_p=0.0
        )

        h = h.squeeze(0).transpose(0, 1).reshape(n, -1)
        return self.out(h)


class AWCST(nn.Module):
    def __init__(self, input_dim=3000, latent_dim=50,
                 heads=5, noise_std=0.1):
        super().__init__()

        self.noise_std = noise_std
        self.encoder_s = GraphConv(input_dim, latent_dim)
        self.encoder_f = GraphConv(input_dim, latent_dim)
        self.fusion = MultiHeadFusion(latent_dim, heads)
        self.decoder = GraphConv(latent_dim, input_dim)

    def forward(self, x, adj_s, adj_f):
        xg = x
        if self.training:
            xg = x + torch.randn_like(x) * self.noise_std

        zs = self.encoder_s(x, adj_s)
        zf = self.encoder_f(xg, adj_f)
        h = self.fusion(zs, zf)
        x_hat = self.decoder(h, adj_s)

        return zs, zf, h, x_hat


if __name__ == "__main__":
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats()

    print("GPU:", torch.cuda.get_device_name(0), flush=True)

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
    model.train()

    print("Running forward pass...", flush=True)

    zs, zf, h, x_hat = model(x, adj_s, adj_f)

    for name, value in [
        ("Zs", zs), ("Zf", zf),
        ("H", h), ("X_hat", x_hat)
    ]:
        assert torch.isfinite(value).all(), name
        print(name, tuple(value.shape))

    loss = F.mse_loss(x_hat, x)

    print("Smoke-test MSE:", loss.item())
    print("Running backward pass...", flush=True)

    loss.backward()

    for name, p in model.named_parameters():
        assert p.grad is not None, name
        assert torch.isfinite(p.grad).all(), name

    torch.cuda.synchronize()

    print("Parameters:", sum(
        p.numel() for p in model.parameters()
    ))

    print("Peak GPU allocated MiB:",
          torch.cuda.max_memory_allocated() / 1024**2)

    print("FORWARD AND BACKWARD SUCCESS")
