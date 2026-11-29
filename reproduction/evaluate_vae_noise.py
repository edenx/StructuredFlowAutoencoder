"""Evaluate a fixed MNIST VAE and linear probe on paired Gaussian corruptions."""
import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision.datasets import MNIST
from torchvision.transforms import ToTensor
from train_mnist_vae import VAE


@torch.inference_mode()
def evaluate(model, probe, loader, seed):
    device = next(model.parameters()).device
    rng = torch.Generator().manual_seed(seed)
    levels = [0., 0.1, 0.2, 0.3, 0.5]
    correct = dict.fromkeys(levels, 0)
    distance = dict.fromkeys(levels, 0.)
    n = 0
    for images, labels in loader:
        noise = torch.randn(images.shape, generator=rng)
        labels = labels.to(device)
        clean = model.encode(images.to(device))[0].double()
        for sigma in levels:
            latent = clean if sigma == 0 else model.encode((images + sigma * noise).clamp(0, 1).to(device))[0].double()
            standardized = (latent - probe["mean"]) / probe["scale"]
            logits = standardized @ probe["coef"].T + probe["intercept"]
            correct[sigma] += (probe["classes"][logits.argmax(1)] == labels).sum().item()
            delta = (latent - clean) / probe["scale"]
            distance[sigma] += delta.square().mean(1).sqrt().sum().item()
        n += len(labels)
    return [dict(sigma=s, n=n, accuracy=correct[s]/n,
                 drop_percentage_points=100*(correct[0]-correct[s])/n,
                 mean_standardized_rms_shift=distance[s]/n) for s in levels]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1001)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    saved = torch.load(args.run/"best.pt", map_location="cpu", weights_only=True)
    model = VAE().to(device).eval()
    model.load_state_dict(saved["model"])
    probe = torch.load(args.run/"linear_probe.pt", map_location=device, weights_only=True)
    data = MNIST(args.project/"data_test", train=False, transform=ToTensor(), download=True)
    rows = evaluate(model, probe, DataLoader(data, batch_size=512), args.seed)
    reference = json.loads((args.run/"linear_probe_clean.json").read_text())
    if rows[0]["accuracy"] != reference["clean_test_accuracy"] or rows[0]["n"] != reference["n_test"]:
        raise ValueError("Clean accuracy or test size differs from the saved linear probe result")
    result = dict(epoch=saved["epoch"], noise_seed=args.seed, selected_C=reference["selected_C"], results=rows)
    output = json.dumps(result, indent=2, allow_nan=False)
    (args.run/f"vae_gaussian_noise_seed{args.seed}.json").write_text(output + "\n")
    print(output)


if __name__ == "__main__":
    main()
