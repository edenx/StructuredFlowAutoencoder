"""Conventional MNIST VAE following https://github.com/pytorch/examples/tree/main/vae."""
import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import MNIST
from torchvision.transforms import ToTensor


class VAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(784, 400)
        self.mean = nn.Linear(400, 32)
        self.logvar = nn.Linear(400, 32)
        self.decoder = nn.Sequential(nn.Linear(32, 400), nn.ReLU(), nn.Linear(400, 784))

    def encode(self, images):
        hidden = self.hidden(images.flatten(1)).relu()
        return self.mean(hidden), self.logvar(hidden)

    def forward(self, images, generator=None):
        mean, logvar = self.encode(images)
        noise = torch.randn(mean.shape, device=mean.device, generator=generator)
        logits = self.decoder(mean + noise * (0.5 * logvar).exp())
        reconstruction = F.binary_cross_entropy_with_logits(logits, images.flatten(1), reduction="sum")
        kl = 0.5 * (mean.square() + logvar.exp() - 1 - logvar).sum()
        return (reconstruction + kl) / len(images)


def atomic_save(value, path):
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp = Path(tmp.name)
    try:
        torch.save(value, temp)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def train(dataset, project, epochs, seed, device):
    if len(dataset) != 60000:
        raise ValueError("Expected the official 60,000-image MNIST training set")
    exp = project / "exp"
    exp.mkdir(exist_ok=True)
    split_file = exp / "mnist_split_seed123.pt"
    order = torch.randperm(60000, generator=torch.Generator().manual_seed(123))
    split = {"train": order[:55000], "validation": order[55000:]}
    if split_file.exists():
        saved = torch.load(split_file, weights_only=True)
        if any(not torch.equal(saved[k], v) for k, v in split.items()):
            raise ValueError(f"Split differs from the expected indices: {split_file}")
    else:
        atomic_save(split, split_file)
    from tempfile import mkdtemp
    logs = exp / "logs"
    logs.mkdir(exist_ok=True)
    run = Path(mkdtemp(prefix=f"mnist_vae_seed{seed}_", dir=logs))
    print(f"Saving to {run}", flush=True)
    torch.manual_seed(seed)
    model = VAE().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    best = float("inf")
    for epoch in range(1, epochs + 1):
        for phase, indices in split.items():
            training = phase == "train"
            model.train(training)
            loader = DataLoader(Subset(dataset, indices.tolist()), batch_size=128, shuffle=training)
            rng = None if training else torch.Generator(device=device).manual_seed(1001)
            total = torch.zeros((), device=device)
            with torch.set_grad_enabled(training):
                for images, _ in loader:
                    loss = model(images.to(device), rng)
                    if training:
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()
                    total += loss.detach() * len(images)
            score = total.item() / len(indices)
            if not torch.isfinite(total):
                raise ValueError(f"Nonfinite {phase} objective at epoch {epoch}")
            print(f"Epoch {epoch} {phase} negative ELBO per image {score:.4f}", flush=True)
        if score < best:
            best = score
            atomic_save(dict(model=model.state_dict(), epoch=epoch, validation_loss=best,
                             seed=seed, split_file=split_file.name, latent_dim=32,
                             parameters=sum(p.numel() for p in model.parameters())), run / "best.pt")
    return run


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=201)
    parser.add_argument("--seed", type=int, default=123)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on {device}", flush=True)
    dataset = MNIST(args.project / "data", train=True, transform=ToTensor(), download=True)
    train(dataset, args.project, args.epochs, args.seed, device)
