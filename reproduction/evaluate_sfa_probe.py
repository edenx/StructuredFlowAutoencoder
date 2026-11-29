"""Evaluate matched-split Gaussian SFA with the VAE linear and corruption protocols."""
import argparse
import json
import sys
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader
from torchvision.datasets import MNIST
from torchvision.transforms import ToTensor
from evaluate_vae_probe import fit_probe
from evaluate_vae_noise import evaluate


class PosteriorEncoder(torch.nn.Module):
    def __init__(self, posterior, transform):
        super().__init__()
        self.posterior = posterior
        self.transform = transform

    def encode(self, images):
        distribution = self.posterior(self.transform(images.double()), images.new_zeros(()))
        return distribution.mean, distribution.scale


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.project.resolve()))
    from dataloader.dataloader_mnist import LogitTrans
    from src_sfa.sfa import GaussianPrior

    # The repository imports set float64 globally. Generate pixels and noise
    # in float32 as in the VAE experiment, then encode in the trained SFA dtype.
    torch.set_default_dtype(torch.float32)
    flow = yaml.safe_load((args.run/"config.yml").read_text())["flow"]
    path, = args.run.glob("best-checkpoint-*.ckpt")
    saved = torch.load(path, weights_only=True, map_location="cpu")
    posterior = GaussianPrior(784, flow["z_dim"], freqs=flow["freqs"], hidden_features=[]).double()
    posterior.load_state_dict({k[3:]: v for k, v in saved["state_dict"].items() if k.startswith("rt.")})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PosteriorEncoder(posterior, LogitTrans()).eval().to(device)
    split = (args.run/"split.txt").read_text().splitlines()[0]
    print("Evaluating", path.name, flush=True)
    clean = fit_probe(model, device, args.project, args.run, split, saved["epoch"])
    probe = torch.load(args.run/"linear_probe.pt", map_location=device, weights_only=True)
    dataset = MNIST(args.project/"data_test", train=False, transform=ToTensor(), download=True)
    rows = evaluate(model, probe, DataLoader(dataset, batch_size=512), 1001)
    if rows[0]["accuracy"] != clean["clean_test_accuracy"]:
        raise ValueError("Zero-noise accuracy differs from clean probe")
    report = dict(checkpoint=path.name, epoch=saved["epoch"], noise_seed=1001, results=rows)
    output = json.dumps(report, indent=2, allow_nan=False)
    (args.run/"sfa_gaussian_noise_seed1001.json").write_text(output + "\n")
    print(output)


if __name__ == "__main__":
    main()
