"""Train the released Gaussian MNIST SFA using the VAE's saved holdout split."""
import argparse
from pathlib import Path
import sys
from tempfile import mkdtemp

import torch
import yaml
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import MNIST

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", required=True, type=Path)
    args = parser.parse_args()
    root = args.project.resolve()
    sys.path[:0] = [str(root/"src_sfa"), str(root)]
    from dataloader.dataloader_mnist import transform
    from runner_continuous import MNISTRunner, LightningModule
    from utils import dict2namespace
    from pytorch_lightning import seed_everything

    seed_everything(123)
    torch.set_default_dtype(torch.float64)
    split_file = root/"exp/mnist_split_seed123.pt"
    split = torch.load(split_file, weights_only=True)
    train, valid = split["train"], split["validation"]
    if (len(train), len(valid)) != (55000, 5000) or not torch.equal(
            torch.cat([train, valid]).sort().values, torch.arange(60000)):
        raise ValueError("Expected disjoint MNIST train and validation splits")
    data = MNIST(root/"data", train=True, transform=transform, download=True)
    config = yaml.safe_load((root/"configs/mnist.yml").read_text())
    config["model"]["cnn"] = True
    assert config["flow"]["fix_z"] and config["flow"]["z_dim"] == 32
    run = Path(mkdtemp(prefix="mnist_sfa_matched_seed123_", dir=root/"exp/logs"))
    (run/"config.yml").write_text(yaml.safe_dump(config))
    (run/"split.txt").write_text(f"{split_file.name}\ntraining_seed=123\n")
    cfg = dict2namespace(config)
    cfg.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    options = argparse.Namespace(config="mnist.yml", log_path=str(run), resume_training=False)
    runner = MNISTRunner(options, cfg)
    model = LightningModule(runner.vt, runner.rt, runner.priorz, cfg, options)
    print(f"Training on {cfg.device}, saving to {run}", flush=True)
    runner.trainer.fit(model,
        DataLoader(Subset(data, train.tolist()), batch_size=cfg.training.batch_size, shuffle=True),
        DataLoader(Subset(data, valid.tolist()), batch_size=cfg.training.batch_size))

if __name__ == "__main__":
    main()
